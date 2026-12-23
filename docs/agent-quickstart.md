<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up dx-open-compiler with a coding agent

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-open-compiler for me.
1. Read its README.md, AGENTS.md and docs/agent-quickstart.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow the steps in docs/agent-quickstart.md with the release they name.
4. Run the smoke test. It should end with:
   dxcc quickstart PASS
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Compile my model.onnx with GPTQ weights and compare the simulator with FP32."
- "Repack a compiled LLM block to 4-bit weights and tell me what it saves."

The compiler and its simulator never open a card. Running the output needs a DX-M1, and the agent asks before it does that. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](../AGENTS.md) has the rules for working on the code.

## Steps

Prerequisites. Only the last line needs a card:

```sh
uname -sm                  # Linux x86_64, or Darwin for a source build
rustc --version            # rustc 1.98.0 or newer (rust-version in Cargo.toml)
cc --version | head -n 1   # any C compiler; zstd-sys and tract-linalg call it
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
dx_open_rt --info          # needs the device: prints the firmware version and device memory
```

Install the `v0.3.1` release. `--locked` builds the dependency versions in
`Cargo.lock`:

```sh
git clone --branch v0.3.1 --depth 1 https://github.com/XylolabsInc/dx-open-compiler.git
cd dx-open-compiler
prefix="$HOME/.local"                                        # any writable directory
cargo install --locked --path crates/dxcc --root "$prefix"
export PATH="$prefix/bin:$PATH"
dxcc --version                                               # dxcc 0.3.1 and the commit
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
[dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) installed,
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
- `dx_open_rt: /dev/dxrt0: Permission denied` → add the [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions).
- `dx_open_rt: lock /dev/dxrt0: Resource temporarily unavailable` → another process holds the card; `sudo fuser /dev/dxrt0` names it.

Outputs:

- Build: `target/release/dxcc` in the checkout (`CARGO_TARGET_DIR` moves it).
- Install: `$prefix/bin/dxcc`, plus Cargo's `$prefix/.crates.toml` and `$prefix/.crates2.json`.
- `quickstart.sh` works in a `mktemp -d` directory under `${TMPDIR:-/tmp}` and deletes it on exit.
- `testgen -o probe` writes `model.onnx`, `calib.npy`, `inputs.npy` and the raw `inputs/x_<frame>.bin` files that `dx_open_rt` reads. The card run adds `outputs/y_<frame>.bin` and `device.npy`.
