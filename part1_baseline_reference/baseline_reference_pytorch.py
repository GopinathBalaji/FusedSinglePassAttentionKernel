#!/usr/bin/env python3

import math
from pathlib import Path

import torch


BATCH = 16
HEADS = 8
DTYPE = torch.bfloat16


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

OUT_DIR = Path.cwd()


SHAPES = [
    # Decode
    (1, 512, 64),
    (1, 512, 128),
    (1, 2048, 64),
    (1, 2048, 128),
    (1, 4096, 128),

    # Chunked prefill
    (64, 1024, 64),
    (64, 2048, 128),
    (128, 2048, 64),
    (128, 4096, 128),
    (256, 4096, 128),
]


@torch.no_grad()
def reference_attention(q, k, v):
    """
    q is [B, H, S_q, d], bf16
    k is [B, H, S_kv, d], bf16
    v is [B, H, S_kv, d], bf16

    returns:
        out_bf16: [B, H, S_q, d], bf16
        out_fp32: [B, H, S_q, d], fp32
    """

    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    # I have implemented the standard two-pass attention algorithm as reference:
    # 1) materialize scores
    # 2) softmax
    # 3) multiply by V
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    probs = torch.softmax(scores, dim=-1)
    out_fp32 = torch.matmul(probs, v.float())

    return out_fp32.to(torch.bfloat16), out_fp32


def make_inputs(s_q, s_kv, d, seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)

    q = torch.randn(
        BATCH, HEADS, s_q, d,
        device="cuda",
        dtype=torch.float32,
        generator=g,
    ).to(DTYPE)

    k = torch.randn(
        BATCH, HEADS, s_kv, d,
        device="cuda",
        dtype=torch.float32,
        generator=g,
    ).to(DTYPE)

    v = torch.randn(
        BATCH, HEADS, s_kv, d,
        device="cuda",
        dtype=torch.float32,
        generator=g,
    ).to(DTYPE)

    return q, k, v


def main():
    torch.manual_seed(0)


    for idx, (s_q, s_kv, d) in enumerate(SHAPES):
        seed = 1234 + idx

        print(f"Generating baseline reference for S_q={s_q}, S_kv={s_kv}, d={d}")

        q, k, v = make_inputs(s_q, s_kv, d, seed)
        out_bf16, out_fp32 = reference_attention(q, k, v)

        name = f"B{BATCH}_H{HEADS}_Sq{s_q}_Skv{s_kv}_D{d}"
        pt_path = OUT_DIR / f"{name}.pt"

        torch.save(
            {
                "B": BATCH,
                "H": HEADS,
                "S_q": s_q,
                "S_kv": s_kv,
                "d": d,
                "seed": seed,
                "dtype": "bf16",
                "q": q.cpu(),
                "k": k.cpu(),
                "v": v.cpu(),
                "out_bf16": out_bf16.cpu(),
                "out_fp32": out_fp32.cpu(),
            },
            pt_path,
        )


        print(f"Saved: {pt_path}")


if __name__ == "__main__":
    main()
