"""Time the original TinyLM on CUDA from the exported weights and saved batches."""

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import onnx
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
source = Path("E:/TinyLM")
sys.dont_write_bytecode = True
sys.path.insert(0, str(source))
from tinylm.model import Transformer  # noqa: E402 (loaded from the owner's checkout)

root = ROOT / "data/tinylm"
run = json.loads((root / "train.json").read_text())
config = json.loads((source / "configs/story.json").read_text())
config["vocab"] = json.loads((source / "data/story/manifest.json").read_text())["vocab"]
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = Transformer(config)
with (root / "model.onnx").open("rb") as file:
    if hashlib.file_digest(file, "sha256").hexdigest() != run["model_sha256"]:
        raise ValueError("TinyLM export differs from the CPU training reference")
weights = {
    t.name: torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
    for t in onnx.load(root / "model.onnx").graph.initializer
    if t.name in run["parameters"]
}


class SharedDropout(torch.nn.Module):
    def forward(self, x):
        return x * next(self.masks)


with torch.no_grad():
    model.embed.weight.copy_(weights.pop("embedding"))
    model.norm.weight.copy_(weights.pop("norm"))
    for i, b in enumerate(model.blocks):

        def weight(name):
            return weights.pop(f"block{i}.{name}")

        for n in ("norm1", "norm2"):
            getattr(b, n).weight.copy_(weight(n))
        b.qkv.weight.copy_(torch.cat([weight(n).T for n in ("q", "k", "v")]))
        b.up.weight.copy_(torch.cat([weight(n).T for n in ("gate", "up")]))
        for n in ("out", "down"):
            getattr(b, n).weight.copy_(weight(n).T)
        b.drop = SharedDropout()
if weights:
    raise ValueError(f"Unmapped trainable weights: {list(weights)}")
model.cuda().train()
opt = torch.optim.AdamW(
    model.parameters(), lr=run["lr"], foreach=False, weight_decay=0.01
)
losses, seconds = [], []
for step in range(run["steps"]):

    def load(name):
        index = run["input_names"].index(name)
        return torch.from_numpy(
            onnx.numpy_helper.to_array(
                onnx.load_tensor(root / f"batch{step}/input_{index}.pb")
            ).copy()
        )

    ids, targets = [load(n).argmax(-1) for n in ("tokens", "targets")]
    masks = [
        [load(f"block{i}.drop{j}") for j in (1, 2)] for i in range(len(model.blocks))
    ]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for b, pair in zip(model.blocks, masks, strict=True):
        b.drop.masks = iter([v.cuda() for v in pair])
    opt.zero_grad(set_to_none=True)
    logits = model(ids.cuda())[0]
    loss = F.cross_entropy(logits.flatten(0, 1), targets.cuda().flatten())
    loss.backward()
    opt.step()
    losses.append(loss.item())
    torch.cuda.synchronize()
    seconds.append(time.perf_counter() - start)
passed = bool(np.allclose(losses, run["losses"], atol=run["atol"], rtol=run["rtol"]))
record = dict(
    torch=torch.__version__,
    adapter=torch.cuda.get_device_name(),
    seconds=seconds,
    tokens_per_second=run["steps"] * run["context"] * run["batch_size"] / sum(seconds),
    model_sha256=run["model_sha256"],
    losses=losses,
    passed=passed,
    atol=run["atol"],
    rtol=run["rtol"],
)
(ROOT / "results/tinylm-cuda.json").write_text(json.dumps(record, indent=2) + "\n")
print("CUDA TinyLM", record["tokens_per_second"], "tokens/s", passed)
raise SystemExit(int(not passed))
