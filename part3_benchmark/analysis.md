# Part 3 Analysis

In the benchmark.py script, I used a simple analytic roofline model where estimated FLOPs are `4 * B * H * S_q * S_kv * d`. I count the QK dot product and the weighted sum with V. I'm not counting exponentials, max comparisons, scale multiplies, or online-softmax bookkeeping.

### Arithmetic Intensity for Decode
In the Decode case, the arithmetic intensity of my kernle is very low because each output row streams the entire K and V cache to produce one vector. For `B=16, H=8, S_q=1, S_kv=4096, d=128`, my estimate is `4*16*8*1*4096*128 = 268,435,456` FLOPs.
The byte model for the current kernel is Q read plus K read plus V read plus output write:
`2*16*8*1*128 + 2*16*8*1*4096*128 + 2*16*8*1*4096*128 + 2*16*8*1*128 = 268,500,992` bytes. That gives an arithmetic intensity of about `1.00` FLOP/byte.

### Arithmetic Intensity for Chunked Prefill
Chunked prefill has more total work, but my implementation launches one block per `(B, H, S_q)` row and rereads K/V for every query row. For `S_q=256, S_kv=4096, d=128`, my estimate is `68,719,476,736` FLOPs and `68,736,253,952` bytes, so again about `1.00` FLOP/byte. 
But an ideal prefill kernel would tile multiple query rows together and reuse each K/V tile across those rows. Under that lower-bound byte model, the same shape should read K/V roughly once per batch/head instead of once per query row, raising arithmetic intensity.


### Roofline model analysis
On a roofline plot both measured regimes should sit near the memory-bandwidth slope and not near the compute ceiling. This is especially clear in the Decode case: `S_q=1` has little inter-query reuse, high K/V traffic, and limited parallel work per output row. 


### Dominant bottlneck for S_q=1
The dominant bottleneck in my current implementation is moving the K/V cache, with additional overhead from reductions and exponentials in the online softmax loop.


### Tiliing Strategy
I have currently implemented the same tiling strategy for decode and prefill: `BLOCK_K=128` over `S_kv`, with each block responsible for one output row. Prefill only gets more parallelism by launching more independent rows. 


### Impactful optimization not implemented
I believe the most impactful missing optimization would be a regime-specific kernel design. The Decode case would benefit from warp-group parallelism since it exposes more parallelism across the long cache. Prefill would benefit from multi-query tiling so a shared K/V tile feeds many query rows. 
I aim to improve the decode performance in the Part 4 optimized kernel.
<br>


The following validation results are reported by `part3_benchmark/benchmark.py`:


![alt text](benchmark_results.png)