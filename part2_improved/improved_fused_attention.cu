#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>



constexpr int BLOCK_K = 128;



template <int D>
__global__ void improved_online_attention_kernel_bf16( const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int H,
    int S_q,
    int S_kv,
    float scale
) {

    __shared__ float reduction_smem[D];
    __shared__ float score_tile[BLOCK_K];

    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    const int q_idx = row % S_q;
    const int h_idx = (row / S_q) % H;
    const int b_idx = row / (S_q * H);

    const int q_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);

    const int kv_base = ((b_idx * H + h_idx) * S_kv * D);

    const int out_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);

    const float q_elem = __bfloat162float(q[q_base + tid]);

    
    float running_max = -FLT_MAX;
    float running_nume = 0.0f;
    float running_denom = 0.0f;
    

    for (int tile_start = 0; tile_start < S_kv; tile_start += BLOCK_K) {
        int tile_len = S_kv - tile_start;
        if (tile_len > BLOCK_K) {
            tile_len = BLOCK_K;
        }

        // ////////////////////////////////////////////////////////////////
        for (int local_k = 0; local_k < tile_len; ++local_k) {
            const int kv_idx = tile_start + local_k;

            const float k_elem = __bfloat162float(k[kv_base + kv_idx * D + tid]);

            const float partial_dot = q_elem * k_elem;


            reduction_smem[tid] = partial_dot;
            __syncthreads();

            for (int stride = D / 2; stride > 0; stride /= 2) {
                if (tid < stride) {
                    reduction_smem[tid] += reduction_smem[tid + stride];
                }
                __syncthreads();
            }

            const float dot = reduction_smem[0];

            if (tid == 0) {
                score_tile[local_k] = dot * scale;
            }
        }

        __syncthreads();
        // /////////////////////////////////////////////////////////

        

        // ///////////////////////////////////////////////////////
        float local_max = -FLT_MAX;

        for (int local_k = tid; local_k < tile_len; local_k += D) {
            local_max = fmaxf(local_max, score_tile[local_k]);
        }


        reduction_smem[tid] = local_max;
        __syncthreads();

        for (int stride = D / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                reduction_smem[tid] = fmaxf(reduction_smem[tid], reduction_smem[tid + stride]);
            }
            __syncthreads();
        }

        const float tile_max =  reduction_smem[0];
        // I missed this syncthreads() call. All threads use tile_max before reduction_smem is reused below.
        __syncthreads();
        // ////////////////////////////////////////////////////////

        


        // //////////////////////////////////////////////////////////
        float local_sum = 0.0f;

        for (int local_k = tid; local_k < tile_len; local_k += D) {
            local_sum += expf(score_tile[local_k] - tile_max);
        }

        
        reduction_smem[tid] = local_sum;
        __syncthreads();

        for (int stride = D / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                reduction_smem[tid] += reduction_smem[tid + stride];
            }
            __syncthreads();
        }

        const float tile_sum =  reduction_smem[0];
        // ////////////////////////////////////////////////////////////////



        // ///////////////////////////////////////////////////////////
        float tile_acc = 0.0f;

        for (int local_k = 0; local_k < tile_len; ++local_k) {
            const int kv_idx = tile_start + local_k;

            const float weight = expf(score_tile[local_k] - tile_max);

            const float v_elem = __bfloat162float(v[kv_base + kv_idx * D + tid]);

            tile_acc += weight * v_elem;
        }
        // ////////////////////////////////////////////////////

        
        const float merged_max = fmaxf(running_max, tile_max);
        const float rescaling_factor = expf(running_max - merged_max);
        const float tile_scale = expf(tile_max - merged_max);

        running_nume = running_nume * rescaling_factor + tile_acc * tile_scale;
        running_denom = running_denom * rescaling_factor + tile_sum * tile_scale;
        running_max = merged_max;


        __syncthreads();
    }

    const float result = running_nume / running_denom;
    out[out_base + tid] = __float2bfloat16(result);
}


torch::Tensor improved_attention (torch::Tensor q, torch::Tensor k, torch::Tensor v) {

    const int B = q.size(0);
    const int H = q.size(1);
    const int S_q = q.size(2);
    const int D = q.size(3);

    const int S_kv = k.size(2);


    c10::cuda::CUDAGuard device_guard(q.device());

    auto out = torch::empty_like(q);

    const int rows = B * H * S_q;

    const dim3 grid(rows);


    const dim3 block(D);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<c10::BFloat16>());
    const auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<c10::BFloat16>());
    const auto v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<c10::BFloat16>());
    auto out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<c10::BFloat16>());

    if (D == 64) {
        improved_online_attention_kernel_bf16<64><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, H, S_q, S_kv, scale);
    } else {
        improved_online_attention_kernel_bf16<128><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, H, S_q, S_kv, scale);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("improved_attention", &improved_attention, "Improved fused online softmax attention BF16");
}
