"""Run the remaining milestone checks on Windows after the base build and node suite."""

from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
cargo = sys.argv[1]
python = Path(
    os.environ.get("TENSOR_ORACLE_PYTHON", ROOT / "data/oracle-env/Scripts/python.exe")
)
cuda = Path(
    os.environ.get("TENSOR_CUDA_PYTHON", ROOT / "data/cuda-env/Scripts/python.exe")
)
failed = []


def run(*args):
    print(" ".join(str(v) for v in args), flush=True)
    if subprocess.run(args, cwd=ROOT).returncode:
        failed.append(" ".join(map(str, args)))
        return False
    return True


if not python.exists() or not cuda.exists():
    raise SystemExit(
        "Point TENSOR_ORACLE_PYTHON and TENSOR_CUDA_PYTHON at the existing oracle interpreters described in README.md"
    )
if not run(sys.executable, "scripts/fetch_models.py") or not run(
    cargo, "build", "--release", "--locked", "-j", "6"
):
    raise SystemExit("Could not prepare native models or executable")

run(python, "oracle/pool_precision.py")
for name in ("resnet50", "gpt2", "whisper-tiny", "monodiffuse"):
    for backend in ("cpu", "webgpu"):
        run(python, "oracle/models.py", name, backend)
run(ROOT / "target/release/passes.exe")
if run(python, "oracle/gradients.py"):
    run(ROOT / "target/release/gradients.exe")
    run(python, "oracle/layer_precision.py")
training = run(python, "oracle/tinylm.py")
if training:
    run(ROOT / "target/release/train.exe")
    run(cuda, "oracle/training_speed.py")
web = run("powershell", "-NoProfile", "-File", "scripts/build_web.ps1")
if web:
    run(python, "oracle/browser.py")
    for name in ("gpt2", "whisper-tiny", "tinylm"):
        if name != "tinylm" or training:
            run(python, "oracle/demo.py", name)
if web and training:
    run(python, "oracle/plot_training.py")
for backend in ("runtime-native", "pytorch-cuda", "runtime", "ort-webgpu"):
    if web or backend in ("runtime-native", "pytorch-cuda"):
        run(
            cuda if backend == "pytorch-cuda" else python,
            "oracle/benchmark.py",
            backend,
        )
run(python, "oracle/pass_effects.py")
run(python, "oracle/native_profile.py", "results/native-profile-final.json")
run(python, "oracle/repeat_native.py", "gpt2/model.onnx")
run(sys.executable, "scripts/report.py")
if failed:
    raise SystemExit("Failed checks\n" + "\n".join(failed))
