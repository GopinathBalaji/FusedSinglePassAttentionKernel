#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>



constexpr int THREADS = 128;
constexpr int BLOCK_K = 128;

template <int D>
__global__ void simple_online_attention_kernel_bf16 ( const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int B,
    int H,
    int S_q,
    int S_kv,
    float scale
) {
    __shared__ float smem[THREADS];

    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    const int q_idx = row % S_q;
    const int h_idx = (row / S_q) % H;
    const int b_idx = row / (S_q * H);

    const int q_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);

    const int kv_base = ((b_idx * H + h_idx) * S_kv * D);

    const int out_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);

    float q_elem = 0.0f;
    if (tid < D) {
        q_elem = __bfloat162float(q[q_base + tid]);
    }


    float max = -FLT_MAX;
    float softmax_denom = 0.0f;  
    float weighted_nume = 0.0f;

    for (int tile_start = 0; tile_start < S_kv; tile_start += BLOCK_K) {
        const int tile_end = min(tile_start + BLOCK_K, S_kv);

        for (int kv_idx = tile_start; kv_idx < tile_end; ++kv_idx) {
            float partial = 0.0f;

            if (tid < D) {
                const float k_elem =
                    __bfloat162float(k[kv_base + kv_idx * D + tid]);
                partial = q_elem * k_elem;
            }

            smem[tid] = partial;
            __syncthreads();

            // ////////////////////////////////////////////////////////////
            for (int stride = THREADS / 2; stride > 0; stride /= 2) {
                if (tid < stride) {
                    smem[tid] += smem[tid + stride];
                }
                __syncthreads();
            }
            // ////////////////////////////////////////////////////////

            const float score = smem[0] * scale;
            __syncthreads();

            const float max_new = fmaxf(max, score);
            const float rescaling_factor = expf(max - max_new);
            const float new_item_contribution = expf(score - max_new);

            if (tid < D) {
                const float v_elem =
                    __bfloat162float(v[kv_base + kv_idx * D + tid]);

                weighted_nume = weighted_nume * rescaling_factor + new_item_contribution * v_elem;
            }

            softmax_denom = softmax_denom * rescaling_factor + new_item_contribution;
            max = max_new;
        }
    }

    if (tid < D) {
        const float result = weighted_nume / softmax_denom;
        out[out_base + tid] = __float2bfloat16(result);
    }
}

torch::Tensor simple_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    
    const int B = q.size(0);
    const int H = q.size(1);
    const int S_q = q.size(2);
    const int D = q.size(3);


    const int S_kv = k.size(2);

    c10::cuda::CUDAGuard device_guard(q.device());

    auto out = torch::empty_like(q);

    const int rows = B * H * S_q;
    const dim3 grid(rows);
    const dim3 block(THREADS);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<c10::BFloat16>());
    const auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<c10::BFloat16>());
    const auto v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<c10::BFloat16>());
    auto out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<c10::BFloat16>());

    if (D == 64) {
        simple_online_attention_kernel_bf16<64><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, B, H, S_q, S_kv, scale);
    } else {
        simple_online_attention_kernel_bf16<128><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, B, H, S_q, S_kv, scale);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("simple_attention", &simple_attention, "Simple fused online softmax attention BF16");
}
