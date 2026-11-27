# LayerNormalization input gradient

Generated graph `layer-03`, input 0. The differentiated objective sums the product of LayerNormalization and the saved probe. ONNX Runtime CPU evaluates the analytic derivative with its own float32 LayerNormalization statistics. The independent float64 calculation uses the same stored input and epsilon.

| Backend | Flat index | Runtime | Expected PyTorch float32 | ORT analytic float32 | Analytic float64 |
|---|---:|---:|---:|---:|---:|
| cpu | 16 | -0.15190115571022034 | -0.1519775390625 | -0.15521425008773804 | -0.15189929628125104 |
| webgpu | 16 | -0.15190115571022034 | -0.1519775390625 | -0.15521425008773804 | -0.15189929628125104 |

The original comparison uses absolute tolerance 3e-05 and relative tolerance 0.0001. The backward expression subtracts nearly equal terms. Both runtime results are closer to the double-precision derivative than the saved PyTorch float32 target. This is a generated PyTorch comparison and gives no evidence of an error in an official ONNX fixture.

[All gradient values](layer-precision.json) · [Reproduce](../oracle/layer_precision.py)
