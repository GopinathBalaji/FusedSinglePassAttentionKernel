## Documentation for Part 2: Fused Single-Pass Online Softmax Attention Kernel


### Tile and Block Configuration
My Part 2 kernel launches one CUDA thread block (CTA) per output attention row `(b, h, q)`. Since the output layout is `[B, H, S_q, d]`, the grid contains `B × H × S_q` CTAs.

Each CTA computes one output vector of length `d`. I use separate template specializations for the two required head sizes:

* `d = 64`: 64 threads per CTA
* `d = 128`: 128 threads per CTA

Each thread owns one output dimension and accumulates its weighted value component in FP32. This keeps the mapping simple and avoids unnecessary idle threads for `d = 64`.

The KV cache is processed in tiles of `BLOCK_K = 128` keys. For each tile, the kernel computes scores for up to 128 KV entries, stores only the temporary score tile in shared memory, computes local softmax statistics, and merges them into the running online-softmax state. The tile uses only 512 bytes of shared memory for 128 FP32 scores, while reducing loop and synchronization overhead for longer KV caches.

So I made sure the kernel never writes the full `S_q × S_kv` score matrix to global memory.


### Decode Strategy (`S_q = 1`)
For decode, there is one query row per batch-head pair. With `B = 16` and `H = 8`, this produces 128 CTAs.

Each CTA uses 64 or 128 threads depending on `d`. The threads work together to stream through the KV cache, reduce dot products, and accumulate the output vector. So my kernel implementation avoids a degenerate single-thread decode implementation and provides block-level parallelism even when there is only one query token.

The kernel processes the KV cache in 128-key tiles and maintains a numerically stable online-softmax state throughout the scan. My Part 2 design focuses on correctness, numerical stability, and a reasonable parallel mapping for decode.


### Chunked Prefill Strategy (`S_q = 256`)
For chunked prefill, I use the same one-CTA-per-output-row mapping. At `S_q = 256`, the launch contains `16 × 8 × 256 = 32,768` CTAs.
This exposes much more independent work than decode because each query row can be processed independently. Each CTA still streams through the KV cache in tiles and maintains its own online-softmax state.


### Correctness Validation
I compared the CUDA output against the saved PyTorch reference using the same BF16 `Q`, `K`, and `V` tensors for every required shape. The kernel accumulates in FP32 and writes BF16 outputs. 
The following validation results are reported by `part2_improved/validate_improved_fused_attention.py`:



![alt text](validate_improved_fused_attention_results.png)
