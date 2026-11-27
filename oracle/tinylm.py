"""Export the owner's TinyLM weights and shared batches, then train the PyTorch reference."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
SOURCE = Path("E:/TinyLM")
sys.path.insert(0, str(SOURCE))
from tinylm.model import Transformer

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/tinylm"
STEPS = 240
LR = 0.0001
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(407)
cfg = json.loads((SOURCE / "configs/story.json").read_text())
cfg["vocab"] = json.loads((SOURCE / "data/story/manifest.json").read_text())["vocab"]
model = Transformer(cfg).train()
t = cfg["context"]
d = cfg["width"]
heads = cfg["heads"]
f = cfg["hidden"]
v = cfg["vocab"]
head = d // heads
params = []
nodes = []
constants = []
inputs = {}
shapes = {}


def inp(name, shape):
    inputs[name] = h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
    return name


def constant(name, x):
    constants.append(
        nh.from_array(np.ascontiguousarray(x) if np.ndim(x) else np.asarray(x), name)
    )
    return name


def param(name, tensor):
    params.append(name)
    return constant(name, tensor.detach().numpy())


def node(op, *args, **attrs):
    out = f"node{len(nodes)}"
    nodes.append(h.make_node(op, list(args), [out], **attrs))
    return out


def reshape(x, dims):
    key = tuple(dims)
    if key not in shapes:
        shapes[key] = constant("shape" + str(len(shapes)), np.array(dims, np.int64))
    return node("Reshape", x, shapes[key])


def transpose(x, order):
    return node("Transpose", x, perm=order)


def linear(x, name, w):
    return node("MatMul", x, param(name, w.T))


def rms(x, name, w):
    sq = node("Mul", x, x)
    var = node("ReduceMean", sq, axes=[-1], keepdims=1)
    return node(
        "Mul", node("Div", x, node("Sqrt", node("Add", var, eps))), param(name, w)
    )


def split_heads(x):
    return transpose(reshape(x, [1, t, heads, head]), [0, 2, 1, 3])


def rotary(x):
    pairs = reshape(x, [1, heads, t, head // 2, 1, 2])
    return reshape(node("MatMul", pairs, rot), [1, heads, t, head])


eps = constant("epsilon", np.float32(1e-5))
scale = constant("scale", np.float32(1 / np.sqrt(head)))
angles = torch.arange(t)[:, None] * model.frequencies
cs = angles.cos().numpy()
sn = angles.sin().numpy()
rot = constant(
    "rotation", np.stack([cs, sn, -sn, cs], axis=-1).reshape(1, 1, t, head // 2, 2, 2)
)
embed = param("embedding", model.embed.weight)
x = node("MatMul", inp("tokens", [1, t, v]), embed)
target = inp("targets", [1, t, v])
mask = inp("mask", [1, 1, t, t])
for i, b in enumerate(model.blocks):
    pre = f"block{i}."
    z = rms(x, pre + "norm1", b.norm1.weight)
    q, k, value = [
        split_heads(linear(z, pre + part, w))
        for part, w in zip(("q", "k", "v"), b.qkv.weight.chunk(3), strict=True)
    ]
    scores = node(
        "Mul", node("MatMul", rotary(q), transpose(rotary(k), [0, 1, 3, 2])), scale
    )
    prob = node("Softmax", node("Add", scores, mask), axis=-1)
    attended = reshape(transpose(node("MatMul", prob, value), [0, 2, 1, 3]), [1, t, d])
    residual = linear(attended, pre + "out", b.out.weight)
    x = node("Add", x, node("Mul", residual, inp(pre + "drop1", [1, t, d])))
    z = rms(x, pre + "norm2", b.norm2.weight)
    gate, up = [
        linear(z, pre + name, w)
        for name, w in zip(("gate", "up"), b.up.weight.chunk(2), strict=True)
    ]
    feed = linear(
        node("Mul", node("Mul", gate, node("Sigmoid", gate)), up),
        pre + "down",
        b.down.weight,
    )
    x = node("Add", x, node("Mul", feed, inp(pre + "drop2", [1, t, d])))
x = rms(x, "norm", model.norm.weight)
logits = node("MatMul", x, transpose(embed, [1, 0]))
logp = node("LogSoftmax", logits, axis=-1)
total = node("ReduceSum", node("Mul", logp, target), keepdims=0)
nodes.append(
    h.make_node("Mul", [total, constant("loss_scale", np.float32(-1 / t))], ["loss"])
)
graph = h.make_graph(
    nodes,
    "TinyLM",
    list(inputs.values()),
    [h.make_tensor_value_info("loss", onnx.TensorProto.FLOAT, [])],
    constants,
)
m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
onnx.checker.check_model(m)
DEST.mkdir(parents=True, exist_ok=True)
onnx.save(m, DEST / "model.onnx")
source = np.memmap(SOURCE / "data/story/train.bin", np.uint16, "r")
rng = np.random.default_rng(407)


class SharedDropout(torch.nn.Module):
    def forward(self, x):
        return x * next(self.masks)


for b in model.blocks:
    b.drop = SharedDropout()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    foreach=False,
)
batches = []
losses = []
for step in range(STEPS):
    start = int(rng.integers(0, len(source) - t - 1))
    batch = np.array(source[start : start + t + 1], dtype=np.int64)
    ids = torch.from_numpy(batch[:-1].copy())[None]
    targets = torch.from_numpy(batch[1:].copy())[None]
    data = {
        "tokens": F.one_hot(ids, v).to(torch.float32).numpy(),
        "targets": F.one_hot(targets, v).to(torch.float32).numpy(),
    }
    segment = (ids == v - 1).cumsum(dim=-1)
    allowed = torch.ones(t, t, dtype=torch.bool).tril() & (
        segment[:, :, None] == segment[:, None, :]
    )
    data["mask"] = torch.where(allowed[:, None], 0.0, float("-inf")).numpy()
    for i, b in enumerate(model.blocks):
        masks = []
        for j in [1, 2]:
            a = (rng.random((1, t, d)) >= cfg["dropout"]).astype(np.float32) / (
                1 - cfg["dropout"]
            )
            data[f"block{i}.drop{j}"] = a
            masks.append(torch.from_numpy(a))
        b.drop.masks = iter(masks)
    directory = DEST / f"batch{step}"
    directory.mkdir(exist_ok=True)
    for j, name in enumerate(inputs):
        (directory / f"input_{j}.pb").write_bytes(
            nh.from_array(data[name]).SerializeToString()
        )
    optimizer.zero_grad(set_to_none=True)
    out = model(ids)[0]
    loss = F.cross_entropy(out.reshape(-1, v), targets.reshape(-1))
    losses.append(loss.item())
    loss.backward()
    optimizer.step()
    batches.append(
        dict(start=start, tokens_sha256=hashlib.sha256(batch.tobytes()).hexdigest())
    )
record = dict(
    input_names=list(inputs),
    parameters=params,
    parameter_count=sum(w.numel() for w in model.parameters()),
    steps=STEPS,
    lr=LR,
    batch_size=1,
    context=t,
    dropout=cfg["dropout"],
    seed=407,
    optimizer="AdamW",
    source_model_sha256=hashlib.sha256(
        (SOURCE / "tinylm/model.py").read_bytes()
    ).hexdigest(),
    model_sha256=hashlib.sha256((DEST / "model.onnx").read_bytes()).hexdigest(),
    batches=batches,
    torch=torch.__version__,
    losses=losses,
    atol=0.0005,
    rtol=0.0001,
)
(DEST / "train.json").write_text(json.dumps(record, indent=2) + "\n")
(ROOT / "results/tinylm-pytorch.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"{STEPS} AdamW steps, {record['parameter_count']:,} parameters")
