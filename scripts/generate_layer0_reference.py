
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qwen2.5-0.5b/layer0"
OUT = DATA / "reference"
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

H = 896
QH = 14
KVH = 2
D = 64
BASE = 1_000_000.0
EPS = 1e-6

manifest = json.loads(
    (DATA / "manifest.json").read_text()
)

def load_weight(name):
    info = manifest[name]
    shape = info["shape"]
    data = np.fromfile(
        DATA / info["file"], dtype="<f4"
    )
    assert data.size == int(np.prod(shape))
    return torch.from_numpy(
        data.reshape(shape).copy()
    )

w = {
    name: load_weight(name)
    for name in [
        "input_norm", "post_norm",
        "wq", "wk", "wv", "wo",
        "bq", "bk", "bv",
        "w_gate", "w_up", "w_down"
    ]
}

def rmsnorm(x, gamma):
    mean_square = torch.mean(x * x)
    return x * torch.rsqrt(mean_square + EPS) * gamma

def rope(x, position):
    # x: [heads, head_dim]
    half = D // 2
    j = torch.arange(half, dtype=torch.float32)

    inv_freq = BASE ** (-2.0 * j / D)
    angles = position * inv_freq

    c = torch.cos(angles)
    s = torch.sin(angles)

    a = x[:, :half]
    b = x[:, half:]

    return torch.cat([
        a * c - b * s,
        b * c + a * s
    ], dim=-1)

cache_k = []
cache_v = []
groups = torch.arange(QH) // (QH // KVH)

@torch.no_grad()
def forward_one(x, position):
    # Input RMSNorm
    n = rmsnorm(x, w["input_norm"])

    # Linear + Bias
    q = torch.mv(w["wq"], n) + w["bq"]
    k = torch.mv(w["wk"], n) + w["bk"]
    v = torch.mv(w["wv"], n) + w["bv"]

    q = rope(q.reshape(QH, D), position)
    k = rope(k.reshape(KVH, D), position)
    v = v.reshape(KVH, D)

    cache_k.append(k)
    cache_v.append(v)

    # [length, kv_heads, dim]
    keys = torch.stack(cache_k)
    values = torch.stack(cache_v)

    # GQA head mapping
    # [length, q_heads, dim]
    grouped_k = keys[:, groups, :]
    grouped_v = values[:, groups, :]

    # scores: [q_heads, length]
    scores = torch.einsum(
        "hd,lhd->hl", q, grouped_k
    ) / (D ** 0.5)

    probs = torch.softmax(scores, dim=-1)

    context = torch.einsum(
        "hl,lhd->hd", probs, grouped_v
    ).reshape(H)

    attention_output = torch.mv(
        w["wo"], context
    )

    # First residual
    hidden = x + attention_output

    # Post-attention RMSNorm
    n2 = rmsnorm(hidden, w["post_norm"])

    gate = torch.mv(w["w_gate"], n2)
    up = torch.mv(w["w_up"], n2)

    activated = F.silu(gate) * up
    mlp_output = torch.mv(w["w_down"], activated)

    # Second residual
    return hidden + mlp_output

for pos in range(5):
    path = DATA / f"input_{pos}.bin"

    x_np = np.fromfile(path, dtype="<f4")
    assert x_np.size == H

    x = torch.from_numpy(x_np.copy())

    with torch.no_grad():
        output = forward_one(x, pos)

    assert output.shape == (H,)
    assert torch.isfinite(output).all()

    output_np = (
        output.contiguous()
        .numpy()
        .astype("<f4", copy=False)
    )

    output_np.tofile(OUT / f"output_{pos}.bin")

    print(
        f"Position {pos}: "
        f"shape={tuple(output.shape)} "
        f"min={output.min().item():.6f} "
        f"max={output.max().item():.6f} "
        f"PASS"
    )

print("\nReference generation: ALL PASS")
print("Output directory:", OUT)
