# Part 4 Optimization Writeup

## Explanation
For Part 4, I optimized the Part 2 fused online-softmax attention kernel by moving the expensive dot-product reductions from repeated shared-memory block reductions to warp-level reductions. 
The Part 2 kernel used one thread per output dimension and, for every key in a tile, wrote partial products to shared memory and reduced them with multiple `__syncthreads()` calls. 
In my optimized kernel, each warp computes one score at a time, each lane owns a small fragment of the head dimension, and the dot product is reduced with `__shfl_down_sync`. For `d=64`, two warps compute two scores concurrently. For `d=128`, four warps compute four scores concurrently.

## Hardware Mechanism
The hardware mechanism behind this is CUDA's warp-synchronous execution. Threads in a warp execute in lockstep, so shuffle instructions can exchange register values directly between lanes without going through shared memory. That removes most of the shared-memory traffic and barriers from score generation. I still use shared memory for the score tile and for combining the small number of warp partials during tile max/sum reductions, but the hot dot-product path is now mostly register math plus warp shuffles.

I also changed the score tile flow so each stable softmax exponential is computed once per tile and stored back into `score_tile` as the unnormalized weight. The V accumulation then reuses those weights. This does not change the online softmax algorithm, but it avoids recomputing the same exponential during the denominator and numerator work.


## Performance Impact
I compared before and after optimization performance using the script `part4_optimization/compare_part2_part4.py`. I ran it on my RTX A2000 Laptop GPU, using 5 warmup iterations and 20 timed iterations:

![alt text](compare_part2_part4_results.png)

In my view, the decode result is the most important one for inference. On `S_q=1, S_kv=4096, d=128`, the optimized kernel reduced latency from `4.4991 ms` to `1.4471 ms`, a `3.109x` speedup. The estimated bandwidth rose from `59.679 GB/s` to `185.542 GB/s`, which tells me the original kernel was spending a lot of time on synchronization and shared-memory reduction overhead instead of streaming K/V efficiently.

I also noticed that the chunked-prefill case improved even more. On `S_q=128, S_kv=4096, d=128`, latency dropped from `416.4641 ms` to `73.9105 ms`, a `5.635x` speedup. This shape launches many more independent rows, but each row still benefits from faster per-key score generation. 
I understand that the optimized kernel is still not a true prefill-specialized design because it rereads K/V for each query row. With more time, I would tile multiple query rows together so one K/V tile can feed several Q rows.
