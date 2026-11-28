# QLinearMatMul int8 fixtures wrap instead of saturating

The ONNX operator documentation defines the QLinearMatMul output as
`saturate(round(x / y_scale) + y_zero_point)`. Both backends saturate, so a result below
-128 becomes -128.

Four pinned v1.18.0 fixtures contain results outside the int8 range. Their stored outputs
equal the exact results reduced modulo 256, not the saturated ones. The reference
generator converts with NumPy's `astype(int8)`, which wraps.
[`oracle/qlinearmatmul_wrap.py`](../oracle/qlinearmatmul_wrap.py) recomputes each fixture
from its inputs and records the comparison in
[`qlinearmatmul-wrap.json`](qlinearmatmul-wrap.json):

| Case | Elements outside int8 | First one: requantized, saturated, fixture |
|---|---:|---|
| `test_qlinearmatmul_2D_int8_float16` | 1 | -236, -128, 20 |
| `test_qlinearmatmul_2D_int8_float32` | 1 | -236, -128, 20 |
| `test_qlinearmatmul_3D_int8_float16` | 4 | -140, -128, 116 |
| `test_qlinearmatmul_3D_int8_float32` | 4 | -139, -128, 117 |

In every case the fixture equals the wrapped result and differs from the saturated one.
The runtime keeps the documented saturation, so these four cases count as failed on the
CPU backend. The uint8 variants stay in range and pass.

Upstream has since made the same correction. ONNX pull request 7868, merged on 14 May
2026, clips the reference output to the target range before the cast and replaces the
stored outputs of these same four cases; the question was first raised in ONNX issue
6169. The pinned v1.18.0 suite predates that change, so there is nothing to report.
