<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Validation

A wrong command can hang the card, so check every new graph on the host first:

| Command | What it checks |
| --- | --- |
| `dxcc validate model.dxnn` | command classes, checksums, SRAM banks, memory ranges, operand sizes, weight widths and fetch lengths, scale loads. Exit status 1 on an error; a warning leaves it at 0 |
| `dxcc check model.onnx model.dxnn --input inputs.npy` | host model of a linear graph against the float ONNX model; `--device outputs.npy` adds the card's outputs |
| `dxcc cnn --check`, `--probe DIR` | host model of a CNN against the float model; `--probe` also writes a graph that returns every intermediate image |
| `ffn2.py score`, `sconv.py score` | outputs of a fused graph or of one stage against the host model |
| `dxcc-sim check` | recorded outputs of the card against the [simulator](simulator.md) |
| `dxcc roundtrip model.dxnn` | reading and writing gives the same bytes |
| `dxcc reemit model.dxnn`, `dxcc refcheck refs` | rebuilds a linear graph from its tensors and compares it with the original or with a set of reference files |

CNN graphs from `dxcc` before v0.3.1 can hang the card or return wrong values without an error. Build them again with the current version. `dxcc validate` doesn't find every such graph.

A graph that passes `validate` can still hang the card. The warning means that a scale or bias load doesn't start at the beginning of its memory, which we have not run on a card. `validate` refuses some fused DX-COM graphs because they use other command forms.

## Tests

```sh
cargo test --locked --workspace
cargo test --locked -p dxcc --test two_pixel_tiles
cargo test --locked -p dxcc --test pack
```

With DX-COM 2.5.1 installed ([DEEPX's setup](https://github.com/DEEPX-AI/dx-all-suite#full-workflow-compile-and-run-the-samples)), [`dxcom_refs.py`](../tools/oracle/dxcom_refs.py) compiles 450 linear layers to compare with. `vision_refs.py`, `fusion_refs.py` and `cnn_refs.py` in the same folder do this for convolutions, fused layers and CNNs:

```sh
python3 tools/oracle/dxcom_refs.py refs
dxcc refcheck refs
DX_REF_DIR="$PWD/refs" cargo test --locked -p dxcc --test reference
```

Two ignored tests take directories of your own graphs: `DXCC_PACK_REF` for [`pack.rs`](../crates/dxcc/tests/pack.rs) and `DXCC_ROWS_REF` for [`m1a_rows.rs`](../crates/dxcc-target/src/m1a_rows.rs).

## First run on a DX-M1

1. Validate the graph, save the host model's outputs, and check the file's digest on the machine with the card.
2. Make sure nobody else uses the card. Run the new graph alone with a time limit and compare its outputs.
3. Run a graph that is known to work and compare its bytes. After a hang, stop all clients, run `dx_open_rt --recover` ([recovery](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/troubleshooting.md#recover-a-fenced-device)) and repeat this step.

[`run_on_device.sh`](../tools/silicon/run_on_device.sh) takes a lock, checks that the card is idle and sets the time limit. It reads `NAME.dxnn` and `NAME.inputs/<tensor>_<frame>.bin` and writes `NAME.out/`, which it deletes first:

```sh
dxcc validate device-run/candidate.dxnn device-run/known_good.dxnn
bash tools/silicon/run_on_device.sh "$DX_RUNTIME" device-run 4 candidate known_good
```

If the outputs are wrong, use `--until` or `--probe` to find the first stage that differs. When host model and card agree but the float model doesn't, look at the quantization. When host model and card differ, look at layout, commands or arithmetic.
