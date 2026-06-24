#!/usr/bin/env python3

import csv
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


CSV_FIELDS = [
    "case",
    "passed",
    "B",
    "H",
    "S_q",
    "S_kv",
    "d",
    "atol",
    "max_abs_err",
    "mean_abs_err",
]


def build_extension():
    this_dir = Path(__file__).resolve().parent
    cu_path = this_dir / "optimized_fused_attention.cu"

    return load(
        name="optimized_attention_ext",
        sources=[str(cu_path)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-gencode=arch=compute_86,code=sm_86",
        ],
        verbose=False,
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


@torch.no_grad()
def check_one_case(ext, path, atol):
    q, k, v, ref, meta = load_case(path)

    torch.cuda.synchronize()

    out = ext.optimized_attention(q, k, v)

    torch.cuda.synchronize()

    # Comparing the two BF16 outputs, but doing the subtraction in FP32 so the absolute error is not rounded back down to BF16 precision.
    out_f32 = out.float()
    ref_f32 = ref.float()
    diff = (out_f32 - ref_f32).abs()

    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    passed = max_abs <= atol

    result = {
        "case": path.name,
        "passed": passed,
        **meta,
        "atol": atol,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
    }

    del q, k, v, ref, out, out_f32, ref_f32, diff
    torch.cuda.empty_cache()

    return result


def write_csv(path, results):
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main():

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    atol = 1e-2
    repo_root = Path(__file__).resolve().parents[1]
    baseline_reference_dir = repo_root / "part1_baseline_reference"
    
    case_paths = sorted(baseline_reference_dir.glob("B16_H8_Sq*_Skv*_D*.pt"))

    ext = build_extension()

    results = []

    for path in case_paths:
        results.append(check_one_case(ext, path, atol))

    write_csv(Path(__file__).resolve().parent / "validate_optimized_fused_attention_results.csv", results)

    all_passed = all(row["passed"] for row in results)
    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
