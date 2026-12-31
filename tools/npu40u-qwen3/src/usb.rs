// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::{
    collections::HashMap,
    fs,
    ops::{AddAssign, Range},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use npu40_ioctl::{
    Npu40Device,
    npu40u_usb::{Cma, Lease, MockNpu40u, ProgramStart, Npu40uDevice},
};
use npu40_rt::Npu40Runtime;
use n40c_container::{BlobKind, Bundle, N40File, TailSection, TargetProfile};
use n40c_isa::npu40u::{NPU40U_DDR_BASE, NPU40U_DDR_BYTES, check_executable, relocate_bundle};
use n40c_isa::startup::npu40u_start;
use n40c_sim::{Npu40Vm, LatencyCalibration, VmConfig};

use crate::Result;

pub const DDR_BYTES_PER_US: f64 = 10_238.4;
pub const SCENARIO_MHZ: f64 = 1_000.0;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Counts {
    pub starts: u64,
    pub read: u64,
    pub written: u64,
    pub retired: u64,
    pub cycles: u64,
    pub usb_in: u64,
    pub usb_out: u64,
    pub usb_upload: u64,
}

impl AddAssign for Counts {
    fn add_assign(&mut self, rhs: Self) {
        self.starts += rhs.starts;
        self.read += rhs.read;
        self.written += rhs.written;
        self.retired += rhs.retired;
        self.cycles += rhs.cycles;
        self.usb_in += rhs.usb_in;
        self.usb_out += rhs.usb_out;
        self.usb_upload += rhs.usb_upload;
    }
}

impl Counts {
    pub fn since(self, earlier: Self) -> Self {
        Self {
            starts: self.starts - earlier.starts,
            read: self.read - earlier.read,
            written: self.written - earlier.written,
            retired: self.retired - earlier.retired,
            cycles: self.cycles - earlier.cycles,
            usb_in: self.usb_in - earlier.usb_in,
            usb_out: self.usb_out - earlier.usb_out,
            usb_upload: self.usb_upload - earlier.usb_upload,
        }
    }
}

pub struct Device {
    mock: MockNpu40u,
    pub layers: Counts,
    pub head: Counts,
    pub attention_math: Counts,
    pub final_math: Counts,
    resident: Option<Resident>,
    pub resident_setup: Option<ResidentSetup>,
}

impl Device {
    pub fn new() -> Result<Self> {
        Ok(Self::with(MockNpu40u::new(256 * 1024 * 1024)?))
    }

    fn with(mock: MockNpu40u) -> Self {
        Self {
            mock,
            layers: Counts::default(),
            head: Counts::default(),
            attention_math: Counts::default(),
            final_math: Counts::default(),
            resident: None,
            resident_setup: None,
        }
    }

    /// Keep all programs in one grant, each in its own pages.
    pub fn resident(paths: &[&Path]) -> Result<Self> {
        let mut programs = HashMap::new();
        let mut end = 0u64;
        for &path in paths {
            let program = ResidentProgram::open(path, end)?;
            end = (program.slot + program.bytes).next_multiple_of(4096);
            if programs.insert(path.to_owned(), program).is_some() {
                return Err("duplicate resident program path".into());
            }
        }
        let mut this = Self::with(MockNpu40u::new(end)?);
        let device = this.mock.device();
        let usb = device
            .npu40u_usb()
            .ok_or("resident path requires the USB mock")?;
        let grant = usb.reserve(end)?;
        let mut resident = Resident {
            device: device.clone(),
            grant: Some(grant),
            lease: None,
            programs,
        };
        let mut setup = ResidentSetup {
            grant_bytes: end,
            upload_bytes: 0,
            upload_writes: 0,
            programs: paths.len(),
        };
        for program in resident.programs.values_mut() {
            let base = grant.device_base() + program.slot;
            let mut moved = relocate_bundle(&program.bundle, i128::from(base), NPU40U_DDR_BYTES)?;
            for (index, blob) in program.bundle.blobs.iter().enumerate() {
                let code = moved.remove(&index);
                if blob.kind == BlobKind::Bootstrap {
                    let code = code.ok_or("the loader was not moved")?;
                    program.loader = code.try_into().map_err(|_| "a loader has 128 bytes")?;
                    continue;
                }
                let data = code.as_ref().unwrap_or(&blob.data);
                let offset = program.slot + blob.locs[0].npu_addr - NPU40U_DDR_BASE;
                usb.write(grant, offset, data)?;
                setup.upload_bytes += data.len() as u64;
            }
        }
        // A large upload takes several writes.
        setup.upload_writes = this.mock.stats().writes;
        resident.lease = Some(usb.lock()?);
        this.resident = Some(resident);
        this.resident_setup = Some(setup);
        Ok(this)
    }

    pub fn lifecycle(&mut self, expected: u64) -> Result<()> {
        let grants = if let Some(mut resident) = self.resident.take() {
            resident.release()?;
            1
        } else {
            expected
        };
        let stats = self.mock.stats();
        if (
            stats.starts,
            stats.waits,
            stats.reserves,
            stats.releases,
            stats.imem_writes,
            stats.active_bytes,
            stats.locks,
            stats.unlocks,
            stats.reads,
        ) != (
            expected, expected, grants, grants, expected, 0, grants, grants, expected,
        ) {
            return Err(format!(
                "unexpected mock lifecycle: {stats:?}, expected {expected} starts"
            )
            .into());
        }
        if let Some(setup) = self.resident_setup {
            if stats.writes != expected + setup.upload_writes {
                return Err(
                    "resident schedule reuploaded a program or skipped a tensor write".into(),
                );
            }
        }
        Ok(())
    }

    pub fn run(&mut self, path: &Path, raw: &[i8], is_head: bool) -> Result<Vec<i8>> {
        let (output, stats) = if let Some(resident) = &self.resident {
            let program = resident.program(path)?;
            let call = self.next_start(Some(program.slot..program.slot + program.bytes));
            let output = resident.run(program, raw)?;
            let mut stats = call
                .lock()
                .unwrap()
                .take()
                .ok_or("resident START did not invoke the VM")??;
            stats.usb_upload = program.loader.len() as u64;
            stats.usb_in = raw.len() as u64;
            stats.usb_out = output.len() as u64;
            (output, stats)
        } else {
            self.run_cold(path, raw)?
        };
        if is_head {
            self.head += stats;
        } else {
            self.layers += stats;
        }
        Ok(output)
    }

    fn run_cold(&self, path: &Path, raw: &[i8]) -> Result<(Vec<i8>, Counts)> {
        let runtime = Npu40Runtime::from_device(self.mock.device());
        let file = N40File::parse(&fs::read(path)?)?;
        for bundle in &file.bundles {
            check_program(bundle)?;
        }
        let mut program = runtime.load_npu40u_n40(path, &[])?;
        let call = self.next_start(None);
        let input: Vec<u8> = raw.iter().map(|&x| x as u8).collect();
        let outputs = program.execute(&[&input], 2000)?;
        program.release()?;
        let mut stats = call
            .lock()
            .unwrap()
            .take()
            .ok_or("START did not invoke the VM")??;
        let output = outputs.into_iter().next().ok_or("no mock output")?;
        let blobs = file.bundles.iter().flat_map(|bundle| &bundle.blobs);
        stats.usb_upload = blobs.map(|blob| blob.data.len() as u64).sum();
        stats.usb_in = input.len() as u64;
        stats.usb_out = output.len() as u64;
        Ok((output.into_iter().map(|x| x as i8).collect(), stats))
    }

    /// Simulate the next start. `span` limits it to one part of the grant.
    fn next_start(&self, span: Option<Range<u64>>) -> Arc<Mutex<Option<Result<Counts>>>> {
        let call = Arc::new(Mutex::new(None));
        let handler = Arc::clone(&call);
        self.mock.on_program_start(move |start| {
            let span = span.clone().unwrap_or(0..start.bytes);
            *handler.lock().unwrap() = Some(emulate(start, span));
        });
        call
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ResidentSetup {
    grant_bytes: u64,
    upload_bytes: u64,
    upload_writes: u64,
    programs: usize,
}

/// The simulated stick only gets bytes, so the program is checked before they are sent.
fn check_program(bundle: &n40c_container::Bundle) -> Result<()> {
    check_executable(bundle)?;
    for blob in &bundle.blobs {
        if blob.kind == BlobKind::Instructions {
            npu40u_start(&n40c_isa::decode_stream(&blob.data)?)
                .map_err(|word| format!("the start-up is wrong at word {word}"))?;
        }
    }
    Ok(())
}

struct ResidentProgram {
    /// Where it starts in the grant.
    slot: u64,
    bytes: u64,
    io: [Range<u64>; 2],
    bundle: Bundle,
    /// The loader for the address that was granted.
    loader: [u8; 128],
}

impl ResidentProgram {
    fn open(path: &Path, slot: u64) -> Result<Self> {
        let file = N40File::parse(&fs::read(path)?)?;
        if file.header.target_arch != TargetProfile::Npu40uRbUsb.wire_id()
            || file.header.flags != 0
            || file.header.format_version != 7
        {
            return Err("resident mock accepts flags-zero USB NPU stick Single N40v7 only".into());
        }
        let [bundle] = file.bundles.as_slice() else {
            return Err("resident mock expects one bundle".into());
        };
        let ([input], [output], TailSection::V7Rlc(groups)) = (
            bundle.inputs.as_slice(),
            bundle.outputs.as_slice(),
            &bundle.tail,
        ) else {
            return Err(
                "resident mock expects one raw input, one raw output and v7 relocation".into(),
            );
        };
        if !bundle.cad.is_empty() {
            return Err("resident projection set expects independent model slices".into());
        }
        check_program(bundle)?;
        let mut io = [0..0, 0..0];
        for (span, desc) in io.iter_mut().zip([input, output]) {
            let from = desc.locs[0].npu_addr - NPU40U_DDR_BASE;
            let bytes: u64 = desc.padded_shape.into_iter().map(u64::from).product();
            *span = from..from + bytes;
        }
        let regions = groups
            .iter()
            .flat_map(|group| &group.regions)
            .filter(|r| r.size != 0)
            .map(|r| {
                let start = r.npu_addr.checked_sub(NPU40U_DDR_BASE);
                start
                    .and_then(|start| start.checked_add(r.size))
                    .filter(|&end| end <= NPU40U_DDR_BYTES)
                    .ok_or("a region lies outside the memory of the device")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let images = bundle
            .blobs
            .iter()
            .filter(|b| b.kind != BlobKind::Bootstrap)
            .map(|b| b.locs[0].npu_addr - NPU40U_DDR_BASE + b.data.len() as u64);
        let size = regions
            .into_iter()
            .chain(images)
            .chain(io.iter().map(|s| s.end))
            .max()
            .ok_or("empty resident slice")?;
        Ok(Self {
            slot,
            bytes: size,
            io,
            bundle: bundle.clone(),
            loader: [0; 128],
        })
    }
}

struct Resident {
    device: Arc<dyn Npu40Device>,
    grant: Option<Cma>,
    lease: Option<Lease>,
    programs: HashMap<PathBuf, ResidentProgram>,
}

impl Resident {
    fn usb(&self) -> Result<&dyn Npu40uDevice> {
        self.device
            .npu40u_usb()
            .ok_or_else(|| "resident mock lost its USB endpoint".into())
    }

    fn program(&self, path: &Path) -> Result<&ResidentProgram> {
        self.programs
            .get(path)
            .ok_or_else(|| "program is outside the resident set".into())
    }

    fn run(&self, program: &ResidentProgram, raw: &[i8]) -> Result<Vec<i8>> {
        let [input, output] = &program.io;
        if input.end - input.start != raw.len() as u64 {
            return Err("resident raw input size differs".into());
        }
        let usb = self.usb()?;
        let grant = self.grant.ok_or("resident grant released")?;
        let lease = self.lease.ok_or("resident core unlocked")?;
        let bytes: Vec<_> = raw.iter().map(|&x| x as u8).collect();
        usb.write(grant, program.slot + input.start, &bytes)?;
        usb.load(lease, &program.loader, &[])?;
        let ticket = usb.start(lease)?;
        usb.wait(ticket, 2000)?;
        let mut bytes = vec![0; (output.end - output.start) as usize];
        usb.read(grant, program.slot + output.start, &mut bytes)?;
        Ok(bytes.into_iter().map(|b| b as i8).collect())
    }

    fn release(&mut self) -> Result<()> {
        if let Some(lease) = self.lease {
            self.usb()?.unlock(lease)?;
            self.lease = None;
        }
        if let Some(grant) = self.grant {
            self.usb()?.release(grant)?;
            self.grant = None;
        }
        Ok(())
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// Run a part of the grant and the loader as the device holds them. The simulator gets no file, so
/// a program that was not adapted to its address fails here, and so does one that leaves its part.
fn emulate(start: ProgramStart<'_>, span: Range<u64>) -> Result<Counts> {
    let base = start.base + span.start;
    let mut image = vec![0; usize::try_from(span.end - span.start)?];
    start.memory.read(base, &mut image);
    let mut vm = Npu40Vm::new(VmConfig {
        latency_calibration: LatencyCalibration {
            ddr_read_bytes_per_us: DDR_BYTES_PER_US,
            ddr_read_aggregate_cap_bytes_per_us: DDR_BYTES_PER_US,
            ddr_write_bytes_per_us: DDR_BYTES_PER_US,
            ..LatencyCalibration::default()
        },
        ..VmConfig::for_target(TargetProfile::Npu40uRbUsb)
    })?;
    let run = vm.start_npu40u_image(base, &mut image, Some(start.loader))?;
    start.memory.write(base, &image);
    let timing = run.latency;
    Ok(Counts {
        starts: 1,
        read: timing.ddr_read_bytes,
        written: timing.ddr_write_bytes,
        retired: timing.instructions_retired,
        cycles: (timing.device_active_us * SCENARIO_MHZ).ceil() as u64,
        ..Counts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use npu40_ioctl::{IoctlError, npu40u_usb::Fault};
    use n40c_target::npu40u_kernel::{Geometry, Npu40uKernel};

    const GRANTS: u64 = 1 << 20;

    /// The runtime uploads, the simulator runs the uploaded bytes, and an integer sum judges.
    #[test]
    fn uploaded_programs_run_at_every_granted_address() {
        for (weight_bits, input_bits, output_bits) in [(8, 8, 8), (4, 8, 8), (8, 16, 16)] {
            let (rows, k, n) = (3, 130, 70);
            let kernel = Npu40uKernel {
                geometry: Geometry::Linear { rows, k, n },
                weight_bits,
                input_bits,
                output_bits,
                right_shift: 8,
                bias: vec![],
            };
            let (rows, k, n) = (rows as usize, k as usize, n as usize);
            let weights: Vec<i8> = (0..k * n).map(|i| (i * 7 % 15) as i8 - 7).collect();
            let sample = |i: usize| (i * 37 % 201) as i16 - 100;
            let raw: Vec<u8> = (0..rows * k)
                .flat_map(|i| {
                    let bytes = sample(i).to_le_bytes();
                    bytes[..usize::from(input_bits / 8)].to_vec()
                })
                .collect();
            let expected: Vec<i16> = (0..rows * n)
                .map(|at| {
                    let (row, ch) = (at / n, at % n);
                    let sum: i32 = (0..k)
                        .map(|j| i32::from(sample(row * k + j)) * i32::from(weights[ch * k + j]))
                        .sum();
                    let scaled = (sum + 128) >> 8;
                    let max = if output_bits == 8 { 127 } else { 32_639 };
                    scaled.clamp(-max - 1, max) as i16
                })
                .collect();
            let path = std::env::temp_dir().join(format!(
                "npu40_usb-{}-{weight_bits}-{input_bits}.n40",
                std::process::id()
            ));
            fs::write(&path, kernel.compile(&weights).unwrap().to_bytes()).unwrap();
            for base in [
                0x1000,
                0x2_0000,
                0x5432_1000,
                0x8000_0000,
                (1 << 32) - GRANTS,
            ] {
                let mut device = Device::with(MockNpu40u::with_base(GRANTS, base).unwrap());
                let packed = kernel.pack_input(&raw).unwrap();
                let got = device
                    .run(&path, &packed, false)
                    .unwrap_or_else(|err| panic!("grant at {base:#x}: {err}"));
                assert_eq!(kernel.output_values(&got).unwrap().1, expected, "{base:#x}");
                device.lifecycle(1).unwrap();
            }
            fs::remove_file(path).unwrap();
        }
    }

    fn small_program(name: &str) -> std::path::PathBuf {
        let kernel = Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k: 64,
                n: 64,
            },
            weight_bits: 8,
            input_bits: 8,
            output_bits: 8,
            right_shift: 7,
            bias: vec![],
        };
        let path =
            std::env::temp_dir().join(format!("npu40_usb-{}-{name}.n40", std::process::id()));
        fs::write(&path, kernel.compile(&[1; 64 * 64]).unwrap().to_bytes()).unwrap();
        path
    }

    #[test]
    fn resident_programs_share_a_grant_and_stay_in_their_parts() {
        let paths = ["left", "right"].map(small_program);
        let mut device = Device::resident(&[&paths[0], &paths[1]]).unwrap();
        for (value, path) in [(3, &paths[1]), (5, &paths[0]), (7, &paths[1])] {
            // 64 inputs times weight 1, shifted by 7.
            assert_eq!(
                device.run(path, &[value; 64], false).unwrap(),
                [(value + 1) / 2; 64]
            );
        }
        device.lifecycle(3).unwrap();
        // The simulator has only the part that it was given.
        let mut device = Device::resident(&[&paths[0], &paths[1]]).unwrap();
        let resident = device.resident.as_mut().unwrap();
        resident.programs.get_mut(&paths[0]).unwrap().bytes -= 4096;
        assert!(device.run(&paths[0], &[1; 64], false).is_err());
        for path in paths {
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn a_second_program_waits_without_keeping_memory() {
        let path = small_program("busy");
        let mock = MockNpu40u::new(GRANTS).unwrap();
        let first = Npu40Runtime::from_device(mock.device());
        let second = Npu40Runtime::from_device(mock.open().unwrap());
        let body = first.load_npu40u_n40(&path, &[]).unwrap();
        let held = mock.stats();
        for _ in 0..3 {
            let err = second.load_npu40u_n40(&path, &[]).err().unwrap();
            let npu40_rt::RuntimeError::Ioctl(err) = err else {
                panic!("{err}");
            };
            assert!(matches!(err, IoctlError::CoreBusy), "{err}");
        }
        let refused = mock.stats();
        assert_eq!(refused.active_bytes, held.active_bytes);
        assert_eq!(refused.writes, held.writes);
        body.release().unwrap();
        assert_eq!(mock.stats().active_bytes, 0);
        drop(second.load_npu40u_n40(&path, &[]).unwrap());
        assert_eq!(mock.stats().active_bytes, 0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_device_that_keeps_memory_gets_no_more_work() {
        let path = small_program("kept");
        let mock = MockNpu40u::new(GRANTS).unwrap();
        let runtime = Npu40Runtime::from_device(mock.device());
        let body = runtime.load_npu40u_n40(&path, &[]).unwrap();
        mock.inject(Fault::FreeFails);
        // Dropping can't report the failure, so the next load has to.
        drop(body);
        mock.clear_fault();
        let before = mock.stats().reserves;
        assert!(runtime.load_npu40u_n40(&path, &[]).is_err());
        assert_eq!(mock.stats().reserves, before);
        fs::remove_file(path).unwrap();
    }
}
