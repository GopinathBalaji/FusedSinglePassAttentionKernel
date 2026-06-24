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
    "part2_ms",
    "part4_ms",
    "speedup",
    "part2_mrows_s",
    "part4_mrows_s",
    "part2_gb_s",
    "part4_gb_s",
    "part2_tflops",
    "part4_tflops",
    "part2_max_abs_err",
    "part4_max_abs_err",
]


def case_sort_key(path):
    match = CASE_RE.match(path.name)
    if match is None:
        return (2, 0, 0, 0)

    _, _, s_q, s_kv, d = (int(x) for x in match.groups())
    regime = 0 if s_q == 1 else 1
    return (regime, s_q, s_kv, d)


def build_extension(name, cu_path):
    return load(
        name=name,
        sources=[str(cu_path)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-gencode=arch=compute_86,code=sm_86",
        ],
    )


def load_case(path):
    data = torch.load(path, map_location="cpu", weights_only=False)

    q = data["q"].contiguous().cuda()
    k = data["k"].contiguous().cuda()
    v = data["v"].contiguous().cuda()
    ref = data["out_bf16"].contiguous().cuda()

    meta = {
        "B": int(data["B"]),
        "H": int(data["H"]),
        "S_q": int(data["S_q"]),
        "S_kv": int(data["S_kv"]),
        "d": int(data["d"]),
    }

    return q, k, v, ref, meta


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
def max_abs_error(out, ref):
    return (out.float() - ref.float()).abs().max().item()


@torch.no_grad()
def time_kernel(fn, q, k, v, warmup, iters):
    for _ in range(warmup):
        out = fn(q, k, v)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        out = fn(q, k, v)
    end.record()
    end.synchronize()

    elapsed_ms = start.elapsed_time(end)

    del out
    return elapsed_ms / iters


def run_case(part2_ext, part4_ext, path, warmup, iters):
    q, k, v, ref, meta = load_case(path)

    part2_out = part2_ext.improved_attention(q, k, v)
    part4_out = part4_ext.optimized_attention(q, k, v)
    torch.cuda.synchronize()

    part2_error = max_abs_error(part2_out, ref)
    part4_error = max_abs_error(part4_out, ref)

    del part2_out, part4_out
    torch.cuda.empty_cache()

    part2_ms = time_kernel(part2_ext.improved_attention, q, k, v, warmup, iters)
    part4_ms = time_kernel(part4_ext.optimized_attention, q, k, v, warmup, iters)

    rows = meta["B"] * meta["H"] * meta["S_q"]
    bytes_moved = estimate_bytes(meta)
    flops = estimate_flops(meta)

    result = {
        **meta,
        "regime": "decode" if meta["S_q"] == 1 else "prefill",
        "part2_ms": part2_ms,
        "part4_ms": part4_ms,
        "speedup": part2_ms / part4_ms,
        "part2_mrows_s": rows / (part2_ms / 1000.0) / 1e6,
        "part4_mrows_s": rows / (part4_ms / 1000.0) / 1e6,
        "part2_gb_s": bytes_moved / (part2_ms / 1000.0) / 1e9,
        "part4_gb_s": bytes_moved / (part4_ms / 1000.0) / 1e9,
        "part2_tflops": flops / (part2_ms / 1000.0) / 1e12,
        "part4_tflops": flops / (part4_ms / 1000.0) / 1e12,
        "part2_max_abs_err": part2_error,
        "part4_max_abs_err": part4_error,
    }

    del q, k, v, ref
    torch.cuda.empty_cache()

    return result


def write_csv(path, results):
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main():

    warmup = 5
    iters = 20

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    repo_root = Path(__file__).resolve().parents[1]
    case_dir = repo_root / "part1_baseline_reference"
    case_paths = sorted(case_dir.glob("B16_H8_Sq*_Skv*_D*.pt"), key=case_sort_key)

    part2_ext = build_extension("part4_compare_part2_improved", repo_root / "part2_improved" / "improved_fused_attention.cu")
    part4_ext = build_extension( "part4_compare_optimized", repo_root / "part4_optimization" / "optimized_fused_attention.cu")

    results = []
    for path in case_paths:
        result = run_case(part2_ext, part4_ext, path, warmup, iters)
        results.append(result)

    write_csv(Path(__file__).resolve().parent / "compare_part2_part4_results.csv", results)


if __name__ == "__main__":
    main()
