# The bicubic GridSample fixture stores rounded values

`test_gridsample_bicubic` keeps its expected output as literals rounded to four
decimals, such as -0.1406 for -0.140625. The comparison tolerance (absolute 1e-6 plus
relative 1e-5) is far tighter than that rounding, so the case fails on the CPU backend
although the computed values agree with the ONNX reference evaluator.

[`oracle/gridsample_precision.py`](../oracle/gridsample_precision.py) runs the reference
evaluator on the fixture inputs and records both outputs in
[`gridsample-bicubic.json`](gridsample-bicubic.json). The fixture equals the reference
output rounded to four decimals; the largest difference between them is 5.0e-5. The
tolerance stays as it is, so the case is counted as failed.

ONNX's own node tests compare at a relative tolerance of 0.001 and an absolute tolerance
of 1e-7. The stored values pass at that setting (the largest relative difference is
1.8e-4), so this is a consequence of the tighter tolerance used here and not an upstream
defect.
