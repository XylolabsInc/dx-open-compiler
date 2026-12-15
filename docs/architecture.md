# Compiler architecture

`dxcc` builds executable NPU graphs and wraps them in DXNN. The CLI has separate entry points for a projection, a convolutional network and an LLM block. The distinction is visible in [the entry points in main.rs](../crates/dxcc/src/main.rs) and determines what you need to supply.

| Command | Input and lowering | Output |
| --- | --- | --- |
| `compile` | ONNX and FP32 calibration samples. Lowers a constant-weight MatMul, Gemm or Conv, folds compatible constant arithmetic and quantizes the weights and input. | One DXNN. `--plus` also writes host scales and can shard the output channels with `--split`. |
| `cnn` | ONNX and normalized image samples. Plans supported convolution, activation, residual, pooling and routing patterns using ranges measured in the float graph. | A DXNN or a directory of graph parts and a tensor map when exporting intermediate values or cutting around host code. |
| `ffn2` / `sconv` | Prepared quantized rows, scales and graph-specific tensors. The graph builder emits the projection and elementwise stages directly. | One fused DXNN per invocation. |
| `pack` | DXNN whose integer weights already fit the requested widths. | DXNN with packed weight tiles and updated fetch descriptors. |
| `bundle` / `convert-dir` | Existing graphs and host tensors, plus a model description or an existing model pack. | A `.dxpack` bundle with shared weights. |

## Passes and crate boundaries

`dxcc-onnx` loads ONNX into the `dxcc-ir` graph. In the projection path, `dxcc-emit::prepare` applies the IR rewrites for power, constant division, softmax, RMSNorm and rotary patterns, then lowers linear and convolution operators. Constant bias and scale folding repeats to a fixed point. The emitter expects one resulting operator, one input and one output. `dxcc rewrite` exposes the ONNX rewrites separately. See [the preparation and compile functions](../crates/dxcc-emit/src/lib.rs) and [the rewrite tests](../crates/dxcc/tests/rewrite_golden.rs).

`dxcc-calib` supplies sample collection and a tract-backed float model with named activation taps. The projection path collects input rows for `dxcc-quant`. The [CNN front end](../crates/dxcc/src/cnn.rs) uses the float model's intermediate values to collect ranges for the graph it lowers. `dxcc cnn` has its own operator and fusion rules, described in [CNN lowering](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md).

`dxcc-target` owns the M1A layouts and plans. `m1a` handles linear tiling, `m1a_rows` handles many-pixel linear tiling, `m1a_conv` and `m1a_cnn` handle convolutions and image graphs, and `m1a_graph` composes fused LLM stages. The target produces commands, packed layout information, weights and memory-region sizes. `dxcc-command` encodes and decodes the words, `dxcc-emit` assembles the metadata, and `dxcc-container` serializes the sections. `m1a_pack` rewrites tile storage in a graph. `dxcc-pack` operates at the file and shared-weight-bundle level. The modules and crate boundaries are defined in the [target module](../crates/dxcc-target/src/lib.rs) and the [workspace manifest](../Cargo.toml).

## Build and inspect a generated graph

The workspace manifest declares Rust 1.98 as the minimum. From the compiler checkout, build the CLI and use `testgen` to make an ONNX projection, calibration samples and raw device inputs. The commands use a temporary build directory and the repository's Cargo lockfile.

```sh
DX_WORK=$(mktemp -d /tmp/dxcc-example.XXXXXXXX)
export CARGO_TARGET_DIR="$DX_WORK/target"
cargo build --locked --release -p dxcc
DXCC="$CARGO_TARGET_DIR/release/dxcc"

"$DXCC" testgen --k 64 --n 64 -o "$DX_WORK/probe"
cd "$DX_WORK/probe"
"$DXCC" compile model.onnx --calib calib.npy --weights gptq --report quant.json -o linear.dxnn
"$DXCC" inspect linear.dxnn --commands
"$DXCC" validate linear.dxnn
"$DXCC" check model.onnx linear.dxnn --input inputs.npy
```

`inspect` shows sections and named command fields. `check` runs the float ONNX model and the linear host model on the same inputs. The raw frames from `testgen` can be run separately on hardware using the procedure in [Validation](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/validation.md). [The CLI](../crates/dxcc/src/main.rs) defines the file names and argument shapes.

## Extending a lowering path

Start with a small input graph that isolates the new shape or operator. Put shape checks and graph rewrites in the front end. Put layout, tile placement and emission rules in the target. Update the host model when the arithmetic changes. Assert the emitted fields for the new plan and compare outputs with float inference or recorded device outputs. The [two-pixel fixture test](../crates/dxcc/tests/two_pixel_tiles.rs) and [CNN lowering tests](../crates/dxcc/src/cnn.rs) show how to add cases. Use the [format notes](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/dxnn-format.md) to check that the logical and encoded tensor descriptions agree with the new device layout.
