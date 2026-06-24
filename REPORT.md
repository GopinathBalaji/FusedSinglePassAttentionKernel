# Report

## A) AI Usage Disclosure

I used ChatGPT to support me throughout this project. I mainly used it to help explain the root causes of errors and provide progressive hints that guided me toward solving them. It was especially helpful for identifying and understanding indexing errors, missed synchronizations, validation issues, and benchmarking. I also relied on it heavily to clean up and refactor the optimized code in Part 4 into separate functions, as well as to help me understand and implement warp-level reductions.

## B) Development Log

I started with a PyTorch reference implementation that materializes the score matrix and saves BF16 test cases for all of the required shape. For the fused kernel in Part 2, I used one CUDA block per output row `(b, h, q)`. Since `B=16` and `H=8`, decode launches 128 CTAs, while chunked prefill launches many more CTAs, for example `16*8*256 = 32768` CTAs for `S_q=256`. I specialized the kernel for `d=64` and `d=128`, using 64 or 128 threads per block so each thread owns one output dimension.

The main design choice was to tile only over `S_kv` with `BLOCK_K=128` and keep a small shared-memory score tile. Each CTA streams the K/V cache, computes one tile of scores, merges that tile into an FP32 online-softmax state, and writes a BF16 output vector. This helps me avoid writing the full `S_q x S_kv` score matrix to global memory and keeps the implementation numerically stable.

I considered a few alternatives. A full score-matrix CUDA implementation would have been simpler to debug, but it misses the fused single-pass requirement and uses far more memory. I also considered a single-thread-per-row decode kernel since it would have been easy but would not expose enough parallelism. A prefill-specialized multi-query tile would reuse K/V better, but I left that for future work because of time constraints and I wanted the first kernel to be correct and easy to validate across all shapes.

Most debugging was around indexing, BF16/FP32 conversion, and online-softmax rescaling. I validated against the saved PyTorch BF16 reference with TF32 disabled and an absolute tolerance of `1e-2`. Once the Part 2 kernel was correct, I benchmarked it and saw that the repeated shared-memory dot-product reductions were expensive. For Part 4, I replaced that hot path with warp-level reductions using `__shfl_down_sync`. In the optimized kernel, each warp computes one key score at a time; `d=64` computes two scores concurrently and `d=128` computes four. I also compute each stable softmax exponential once per tile and reuse it during V accumulation.

## C) Validation & Performance Results

Both Part 2 and Part 4 passed every required shape at `atol=1e-2`. Here are the results:

Validation for "Part 2 - Fused Single-Pass GPU Kernel": 
<br>
![alt text](part2_improved/validate_improved_fused_attention_results.png)
<br>


Validation for "Part 4 - One Required Kernel Optimization":
<br>
![alt text](part4_optimization/validate_optimized_fused_attention_results.png)
<br>


Performance results for "Part 2 - Fused Single-Pass GPU Kernel":
<br>
![alt text](part3_benchmark/benchmark_results.png)
<br>


Performance results for "Part 4 - One Required Kernel Optimization":
<br>
![alt text](part4_optimization/compare_part2_part4_results.png)
<br>



The Part 4 optimization gave a clear speedup. For decode `S_q=1, S_kv=4096, d=128`, latency improved from `3.924 ms` to `1.446 ms`, bandwidth rose from `68.43` to `185.63 GB/s`, and estimated throughput rose from `0.068` to `0.186 TFLOP/s` (though still much lower than the max theoretical throughput for my GPU). For prefill `S_q=256, S_kv=4096, d=128`, latency improved from `846.333 ms` to `148.214 ms`, bandwidth rose from `81.22` to `463.76 GB/s`, and estimated throughput rose from `0.081` to `0.464 TFLOP/s`. Across all measured shapes, decode speedups were about `2.00x` to `3.10x`, and prefill speedups were about `3.18x` to `5.71x`.

## D) Analysis

Using the benchmark model, estimated FLOPs are `4*B*H*S_q*S_kv*d`, counting QK and PV work. Estimated bytes include BF16 Q reads, K reads, V reads, and output writes. For decode with `S_q=1, S_kv=4096, d=128`, this is `268.4M` FLOPs and `268.5MB`, or about `1.0` FLOP/byte. For chunked prefill with `S_q=256, S_kv=4096, d=128`, my current row-wise kernel does `68.72B` FLOPs and moves about `68.74GB`, again about `1.0` FLOP/byte because it rereads K/V for each query row.

That places both regimes near the memory-bandwidth slope of the roofline rather than near the compute ceiling. Decode is especially bandwidth-sensitive because each output vector requires streaming the whole K/V cache. In Part 2, the measured bandwidth was only about `50-87 GB/s`, showing that synchronization and shared-memory reductions were also holding the kernel back. After the warp-reduction optimization, bandwidth reached up to about `464 GB/s`, so my optimized kernel is much closer to being limited by K/V traffic.

The tiling strategy I used is simple, both decode and prefill use `BLOCK_K=128` over the KV dimension and one CTA per output row. The strategy adapts to prefill mostly through more independent CTAs, not through better K/V reuse. 
With more time to implement, debug and profile, I would build a regime-specific version: split long decode rows across more warp groups or CTAs, use vectorized BF16 loads where alignment permits, and make a prefill kernel that tiles multiple query rows together so each K/V tile is loaded once and reused across several Q rows. That should raise arithmetic intensity for prefill and reduce the remaining memory-traffic bottleneck.
