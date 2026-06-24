# Fused Single-pass Online Attention CUDA Kernel

## Environment

- GPU model: NVIDIA RTX A2000 Mobile (GA107GLM)
- Driver version: 580.159.03
- CUDA version: 12.0 (nvcc V12.0.140)

## Build
- Create a conda environment with Python 3.12:
```bash
conda create -n pytorch_env python=3.12 -y
conda activate pytorch_env
```

- Next install PyTorch and Ninja:
```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
python -m pip install ninja
```

- The CUDA extensions are built automatically by PyTorch on first execution using `torch.utils.cpp_extension.load`.


## Validate and Run

- First, run:
```bash
python part1_baseline_reference/baseline_reference_pytorch.py
```
This is the reference baseline implementation. It also generates the tensor files for every required shape to validate Part 2 and Part 4.
<br>
<br>
<br>


- `/part2_improved/improved_fused_attention.cu` is the "Part 2: Fused Single pass GPU Kernel" implementation. To run and check its correctness, run:
```bash
python part2_improved/validate_improved_fused_attention.py
```
<br>
<br>


- `/part4_optimization/optimized_fused_attention.cu` is the "Part 4: One Required Optimization" implementation. To run and check its correctness, run:
```bash
python part4_optimization/validate_optimized_fused_attention.py
```
<br>



## Benchmark

- To run the benchmark harness mentioned in "Part 3- Benchmarking & Analysis", run:
```bash
python part3_benchmark/benchmark.py
```
<br>


- To get a performance analysis of the kernel written for "Part 4 - One Required Optimization" comparing it to the unoptimized kernel written for "Part 2 - Fused Single-Pass GPU Kernel", run:
```bash
python part4_optimization/compare_part2_part4.py
```
