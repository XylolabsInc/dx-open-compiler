# Validation

Run host checks before scheduling a silicon run. Keep the input bytes, the expected outputs, the graph hash and the tool revisions together. These checks cover different failure modes.

| Check | What it checks |
| --- | --- |
| `dxcc roundtrip model.dxnn` | Read and serialize an existing container byte for byte. Useful for finding changes to the header, descriptor order or payload layout. |
| `dxcc reemit model.dxnn` / `dxcc refcheck refs` | Rebuild supported linear graphs from decoded tensors, including the command stream. `refcheck` also reports end-to-end quantization matches separately. |
| `dxcc validate model.dxnn` | Decode each command stream and check class, checksum, SRAM bank words, enabled PE blocks and recognized transfers against the declared ranges. Packed fetches also get width, tile size and alignment checks. |
| `dxcc check model.onnx model.dxnn --input inputs.npy` | Compare the linear host model with float ONNX. Add `--device outputs.npy` to compare captured device outputs in the same row order. |
| `dxcc cnn --check` and `--probe` | Compare the CNN host model with float ONNX and inspect intermediate codes, respectively. |
| `ffn2.py score` and `sconv.py score` | Compare fused graph outputs or a selected stage with the corresponding host model on the same activation rows. |

The commands and metrics are defined in [the CLI](../crates/dxcc/src/main.rs), [the validator](../crates/dxcc-target/src/m1a_check.rs), [the FFN scorer](../tools/llm/ffn2.py) and [the ShortConv scorer](../tools/llm/sconv.py). For execution parity, compare the same encoded input and check finite values, each output's shape and either exact bytes or the error bound measured for that graph path. For accuracy, compare against float with task metrics or use held-out logit traces. A parser or validator pass provides structural evidence. Numeric agreement and command execution still need their own checks.

## Run tests on the host

```sh
cargo test --locked --workspace
cargo test --locked -p dxcc --test two_pixel_tiles
cargo test --locked -p dxcc --test pack
```

These run the included command fixtures, synthetic graphs, packer cases and recorded arithmetic checks. The optional integration test uses `DX_REF_DIR`, a reference directory produced by [the oracle script](../tools/oracle/dxcom_refs.py). To regenerate it, use a separately installed DX-COM 2.5.1 and follow the script's options. Run the check with that directory to exercise the reference path. [DEEPX compiler setup](https://github.com/DEEPX-AI/dx-all-suite#full-workflow-compile-and-run-the-samples)

```sh
python3 tools/oracle/dxcom_refs.py refs
dxcc refcheck refs
DX_REF_DIR="$PWD/refs" cargo test --locked -p dxcc --test reference
```

Use `DXCC_PACK_REF` and `DXCC_ROWS_REF` when you have the graph and command pairs described by [the pack test](../crates/dxcc/tests/pack.rs) and [the many-row test](../crates/dxcc-target/src/m1a_rows.rs). Both tests are marked ignored by default. Compare released artifacts with their exact reference revisions and retain any exclusions. In the original validation corpus, 1008 files passed. The validator targets the forms we emit. Some fused DX-COM graphs use other operand and PE forms and are rejected. See [the validation scope in FORMAT.md](../FORMAT.md#4b-graphs-of-several-layers).

## First run on a DX-M1

The lab used a device hold, an exclusive reservation of the board for one graph run. The lab ran the host checks, compared the digest of the staged candidate, ran it by itself and then ran a known-good graph. This isolated both bad outputs and device stalls. See [runs S18, S19 and S24](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

1. Freeze the candidate DXNN and the input tensors. Run `dxcc validate` and save the host model's expected output. If the shape is new, compare the emitted command forms with a reference when available. Verify the file digest after staging it on the device host.
2. Take the shared device lock and run the candidate alone, with a bounded timeout, on a board clear of other clients. Capture the runtime status and outputs. Check output parity before moving to another candidate.
3. Run the known-good graph in a separate hold with its fixed inputs and compare to its established outputs. If the candidate times out or leaves the device busy, stop the series and close the device clients. Use `dx_open_rt --recover` according to [the runtime recovery procedure](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#device), then rerun the known-good graph before resuming device work.

[The device runner](../tools/silicon/run_on_device.sh) implements the lock, optional site gate and per-graph timeout. It checks that `/dev/dxrt0` is free of clients and stops on the first failed run. The directory contains `candidate.dxnn` and `known_good.dxnn` with their own `candidate.inputs/` and `known_good.inputs/` directories. Use each graph's input tensor name in `<tensor>_<frame>.bin`. For the generated linear graph in [Architecture](architecture.md), the raw input files use `x`. The arguments below assume four frames in both input sets and an absolute path to the runtime executable. The runner creates each graph's `.out` directory afresh.

```sh
dxcc validate device-run/candidate.dxnn device-run/known_good.dxnn
bash tools/silicon/run_on_device.sh "$DX_RUNTIME" device-run 4 candidate known_good
```

If a graph completes with wrong outputs, inspect the first divergent stage with `--until` or a CNN probe map. A disagreement with float alongside host/device agreement points to quantization or approximation. A disagreement with the device model points to the layout, the command sequence or an arithmetic rule that needs investigation.
