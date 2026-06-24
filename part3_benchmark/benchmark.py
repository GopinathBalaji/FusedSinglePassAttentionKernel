#!/usr/bin/env python3

import csv
import re
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


CASE_RE = re.compile(r"B(\d+)_H(\d+)_Sq(\d+)_Skv(\d+)_D(\d+)\.pt$")
BF16_BYTES = 2

CSV_FIELDS = [
    "regime",
    "B",
    "H",
    "S_q",
    "S_kv",
    "d",
    "seconds",
    "ms",
    "throughput_mrows_s",
    "bandwidth_gb_s",
    "estimated_tflops",
]


def case_sort_key(path):
    match = CASE_RE.match(path.name)
    if match is None:
        return (2, 0, 0, 0)

    _, _, s_q, s_kv, d = (int(x) for x in match.groups())
    regime = 0 if s_q == 1 else 1
    return (regime, s_q, s_kv, d)


def build_extension(repo_root):
    cu_path = repo_root / "part2_improved" / "improved_fused_attention.cu"

    return load(
        name="phase3_benchmarking",
        sources=[str(cu_path)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
        ],
    )


def load_case(path):
    data = torch.load(path, map_location="cpu", weights_only=False)

    q = data["q"].contiguous().cuda()
    k = data["k"].contiguous().cuda()
    v = data["v"].contiguous().cuda()

    meta = {
        "B": int(data["B"]),
        "H": int(data["H"]),
        "S_q": int(data["S_q"]),
        "S_kv": int(data["S_kv"]),
        "d": int(data["d"]),
    }

    return q, k, v, meta


def estimate_flops(meta):
    return ( 4 * meta["B"] * meta["H"] * meta["S_q"] * meta["S_kv"] * meta["d"] )


def estimate_bytes(meta):
    b = meta["B"]
    h = meta["H"]
    s_q = meta["S_q"]
    s_kv = meta["S_kv"]
    d = meta["d"]

    q_read = BF16_BYTES * b * h * s_q * d
    k_read = BF16_BYTES * b * h * s_q * s_kv * d
    v_read = BF16_BYTES * b * h * s_q * s_kv * d
    out_write = BF16_BYTES * b * h * s_q * d

    return q_read + k_read + v_read + out_write


@torch.no_grad()
def time_case(ext, q, k, v, warmup, iters):
    for _ in range(warmup):
        out = ext.improved_attention(q, k, v)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        out = ext.improved_attention(q, k, v)
    end.record()
    end.synchronize()

    elapsed_ms = start.elapsed_time(end)

    del out
    return (elapsed_ms / iters) / 1000.0


def make_result(meta, seconds):
    rows = meta["B"] * meta["H"] * meta["S_q"]
    flops = estimate_flops(meta)
    bytes_moved = estimate_bytes(meta)

    return {
        **meta,
        "regime": "decode" if meta["S_q"] == 1 else "prefill",
        "seconds": seconds,
        "ms": seconds * 1000.0,
        "throughput_mrows_s": rows / seconds / 1e6,
        "bandwidth_gb_s": bytes_moved / seconds / 1e9,
        "estimated_tflops": flops / seconds / 1e12,
    }


def write_csv(path, results):
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    case_dir = repo_root / "part1_baseline_reference"
    case_paths = sorted(case_dir.glob("B16_H8_Sq*_Skv*_D*.pt"), key=case_sort_key)

    ext = build_extension(repo_root)

    warmup = 10
    iters = 100

    results = []
    for path in case_paths:
        q, k, v, meta = load_case(path)

        seconds = time_case(ext, q, k, v, warmup, iters)
        results.append(make_result(meta, seconds))

        del q, k, v
        torch.cuda.empty_cache()

    write_csv(Path(__file__).resolve().parent / "benchmark_results.csv", results)


if __name__ == "__main__":
    main()
