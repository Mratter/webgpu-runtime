"""Plot the recorded losses and their deviations from the shared PyTorch run."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(root / "data/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def record(name):
    return json.loads((root / "results" / name).read_text())

cfg = record("tinylm-pytorch.json")
reference = np.array(cfg["losses"])
x = np.arange(1, len(reference) + 1)
fig, (curve, error) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
curve.plot(x, reference, color="#30353a", linewidth=2.5, label="PyTorch CPU")
for label, filename, color, style in (
    ("Native WebGPU", "tinylm-native.json", "#087e76", "--"),
    ("Edge WebGPU", "browser-tinylm.json", "#b65620", ":"),
):
    values = np.array(record(filename)["losses"])
    if len(values) != len(x):
        raise ValueError(f"{label} has an incomplete loss curve")
    curve.plot(x, values, style, color=color, linewidth=1.2, label=label)
    error.plot(x, abs(values-reference), color=color, alpha=.8, linewidth=1, label=label)
error.plot(x, cfg["atol"] + cfg["rtol"]*abs(reference), color="#30353a", linestyle="--", label="Allowed error")
error.set_yscale("symlog", linthresh=1e-6)
error.set(xlabel="AdamW step", ylabel="Absolute loss difference")
curve.set(ylabel="Cross-entropy loss", title="TinyLM on the same story batches")
for ax in (curve,error):
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="best", ncol=3, frameon=False)
fig.savefig(root / "results/tinylm-curves.png", dpi=150)
