<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up xylo-npu-compiler with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xylo-npu-compiler by following its docs/agent-quickstart.md
```

Start it in an empty folder. For the npu40 compiler (`n40c`), see [docs/npu40/install.md](npu40/install.md) and `scripts/npu40/quickstart.sh`.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  dxcc quickstart PASS
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Compile my model.onnx with GPTQ weights and compare the simulator with FP32."
- "Repack a compiled LLM block to 4-bit weights and tell me what it saves."

The compiler and its simulator never open a card. Running the output needs a DX-M1.

## Steps

Prerequisites:

```sh
uname -sm                  # Linux x86_64, or Darwin for a source build
rustc --version            # rustc 1.101.0 or newer (rust-version in Cargo.toml)
git --version              # any git
cc --version | head -n 1   # any C compiler; zstd-sys and tract-linalg call it
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
```

Install the `v0.14.0` release. `--locked` builds the dependency versions in
`Cargo.lock`:

```sh
git clone --branch v0.14.0 --depth 1 https://github.com/XylolabsInc/xylo-npu-compiler.git
cd xylo-npu-compiler
prefix="$HOME/.local"                                        # any writable directory
cargo install --locked --path crates/dxcc --root "$prefix"
export PATH="$prefix/bin:$PATH"
dxcc --version                                               # dxcc 0.14.0 and the commit
```

Smoke test, no card. It generates a one-layer ONNX model, compiles it,
validates the command stream and compares the simulator with FP32. It never
opens `/dev/dxrt0`:

```sh
./scripts/quickstart.sh    # exits 0; last line: dxcc quickstart PASS
```

On Linux x86_64 the run ends with these lines (`rel_rms` is the relative RMS
error):

```text
sample 0: cos(sim, fp32) 0.999987 rel_rms 5.254e-3
sample 1: cos(sim, fp32) 0.999992 rel_rms 4.216e-3
sample 2: cos(sim, fp32) 0.999986 rel_rms 5.264e-3
sample 3: cos(sim, fp32) 0.999970 rel_rms 7.937e-3
dxcc quickstart PASS
```

Needs the device: a DX-M1 with
[dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) and
[xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime) installed,
and NumPy for the `python3` line (`pip install numpy`, in a virtual
environment on Debian and Ubuntu). With `--device`, each `check` line adds the
card's cosine similarity to FP32 and its largest difference from the
simulator, relative to the simulator's peak.

```sh
dxcc testgen --k 64 --n 64 -o probe
cd probe
dxcc compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
dx_open_rt --model linear.dxnn --inputs inputs --outputs outputs --frames 4
python3 -c 'import numpy as np; np.save("device.npy", np.stack([np.fromfile(f"outputs/y_{i}.bin", np.float32) for i in range(4)]))'
dxcc check model.onnx linear.dxnn --input inputs.npy --device device.npy
```

Common failures:

- `requires rustc 1.98` → `rustup update stable`.
- `failed to find tool "cc"` → install a C compiler (`build-essential` on Debian and Ubuntu, `xcode-select --install` on macOS).
- `dxcc not found. Run ./scripts/install.sh first.` → put `$prefix/bin` on `PATH`, or run `DXCC="$prefix/bin/dxcc" ./scripts/quickstart.sh`.
- `failed to open` a `.cargo-ok` file, `File exists (os error 17)` → two Cargo processes unpacked the same crate into a shared `CARGO_HOME`; rerun, or give each job its own `CARGO_HOME`.
- `dx_open_rt: /dev/dxrt0: Permission denied` → add the [udev rule](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md#device-permissions).
- `dx_open_rt: lock /dev/dxrt0: Resource temporarily unavailable` → another process holds the card; `sudo fuser /dev/dxrt0` names it.

Outputs:

- Build: `target/release/dxcc` in the checkout (`CARGO_TARGET_DIR` moves it).
- Install: `$prefix/bin/dxcc`, plus Cargo's `$prefix/.crates.toml` and `$prefix/.crates2.json`.
- `quickstart.sh` works in a `mktemp -d` directory under `${TMPDIR:-/tmp}` and deletes it on exit.
- `testgen -o probe` writes `model.onnx`, `calib.npy`, `inputs.npy` and the raw `inputs/x_<frame>.bin` files that `dx_open_rt` reads. The card run adds `outputs/y_<frame>.bin` and `device.npy`.
