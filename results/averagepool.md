# AveragePool expected values

`test_averagepool_2d_ceil_last_window_starts_on_pad` from ONNX v1.18.0. Each channel has one output window.

| Channel | Stored float32 | Runtime CPU | Runtime WebGPU | ONNX Runtime CPU | Mean in float64 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.15109999477863312 | 0.15105554461479187 | 0.15105554461479187 | 0.15105554461479187 | 0.15105555206537247 |
| 1 | 0.2840999960899353 | 0.28404444456100464 | 0.28404441475868225 | 0.28404441475868225 | 0.28404444456100464 |
| 2 | 0.3571999967098236 | 0.35722222924232483 | 0.35722222924232483 | 0.35722222924232483 | 0.35722222593095565 |

The absolute tolerance is 1e-06 and the relative tolerance is 1e-05. ONNX Runtime agrees with the padded-window means within this tolerance. The stored expectations look rounded to four decimal places. The second channel also differs from ordinary four-place rounding of the supplied input. An upstream report can reproduce the discrepancy from the pinned input and expected output. Both backend runs retain the failure.

[Input window and attributes](pool-precision.json) · [Reproduce](../oracle/pool_precision.py)
