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
constexpr int WARP_SIZE = 32;


__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}


__device__ __forceinline__ float warp_reduce_max(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}



template <int D>
__device__ __forceinline__ float block_reduce_sum_from_warps(float value, float* warp_smem) {
    constexpr int NUM_WARPS = D / WARP_SIZE;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    value = warp_reduce_sum(value);

    if (lane == 0) {
        warp_smem[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {
        float warp_value = (lane < NUM_WARPS) ? warp_smem[lane] : 0.0f;
        warp_value = warp_reduce_sum(warp_value);

        if (lane == 0) {
            warp_smem[0] = warp_value;
        }
    }

    __syncthreads();

    return warp_smem[0];
}


template <int D>
__device__ __forceinline__
float block_reduce_max_from_warps(float value, float* warp_smem) {
    constexpr int NUM_WARPS = D / WARP_SIZE;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    value = warp_reduce_max(value);

    if (lane == 0) {
        warp_smem[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {
        float warp_value =
            (lane < NUM_WARPS) ? warp_smem[lane] : -FLT_MAX;

        warp_value = warp_reduce_max(warp_value);

        if (lane == 0) {
            warp_smem[0] = warp_value;
        }
    }

    __syncthreads();

    return warp_smem[0];
}



template <int D>
__global__ void optimized_online_attention_kernel_bf16 ( const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int H,
    int S_q,
    int S_kv,
    float scale
) {

    constexpr int NUM_WARPS = D / WARP_SIZE;     // this should be 2 for D=64, 4 for D=128
    constexpr int FRAG_PER_LANE = D / WARP_SIZE;   // this should be 2 for D=64, 4 for D=128

    __shared__ float warp_smem[NUM_WARPS]; // Eg) Lane 0 of Warp idx {0}, writes its reduced sum/max to index {0}, similarly for other warps according to D. Then everthing in warp_smem is reduced to idx 0
    __shared__ float score_tile[BLOCK_K];  

    const int tid = threadIdx.x;   // should be 0 to 63 for D=64, 0 to 127 for D=128
    const int lane = tid % WARP_SIZE;  // 0 to 31 for each warp
    const int warp = tid / WARP_SIZE;  // 0 to 1 for D=64, 0 to 3 for D=128

    const int row = blockIdx.x;   // should be 0 to 63 for D=64, 0 to 127 for D=128

    const int q_idx = row % S_q;
    const int h_idx = (row / S_q) % H;
    const int b_idx = row / (S_q * H);

    const int q_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);

    const int kv_base = ((b_idx * H + h_idx) * S_kv * D);

    const int out_base = (((b_idx * H + h_idx) * S_q + q_idx) * D);


    // ///////////////////////////////////////////////////////////////
    float q_frag[FRAG_PER_LANE];

    for (int fragment = 0; fragment < FRAG_PER_LANE; ++fragment) {
        const int d_idx = lane + fragment * WARP_SIZE;
        q_frag[fragment] = __bfloat162float(q[q_base + d_idx]);
    }
    // //////////////////////////////////////////////////////////////////


    float running_max = -FLT_MAX;
    float running_nume = 0.0f;
    float running_denom = 0.0f;

    for (int tile_start = 0; tile_start < S_kv; tile_start += BLOCK_K) {
        int tile_len = S_kv - tile_start;
        if (tile_len > BLOCK_K) {
            tile_len = BLOCK_K;
        }

        // ///////////////////////////////////////////////////////////////////////////////////
        
        for (int wave_start = 0; wave_start < tile_len; wave_start += NUM_WARPS) {

            const int local_k = wave_start + warp;

            if (local_k < tile_len) {
                const int kv_idx = tile_start + local_k;
                const int k_base = kv_base + kv_idx * D;

                float partial_dot = 0.0f;

                for (int fragment = 0; fragment < FRAG_PER_LANE; ++fragment) {

                    const int d_idx = lane + fragment * WARP_SIZE;

                    const float k_elem = __bfloat162float(k[k_base + d_idx]);

                    partial_dot += q_frag[fragment] * k_elem;
                }

                const float dot = warp_reduce_sum(partial_dot);

                if (lane == 0) {
                    score_tile[local_k] = dot * scale;
                }
            }
        }

        
        __syncthreads();
        // ///////////////////////////////////////////////////////////////////////////////




        // /////////////////////////////////////////////////////////////////////////////////////
                
        float local_max = -FLT_MAX;

        for (int local_k = tid; local_k < tile_len; local_k += D) {
            local_max = fmaxf(local_max, score_tile[local_k]);
        }

        const float tile_max = block_reduce_max_from_warps<D>(local_max, warp_smem);


        
        
        for (int local_k = tid; local_k < tile_len; local_k += D) {
            score_tile[local_k] = expf(score_tile[local_k] - tile_max);
        }

        __syncthreads();
        // ////////////////////////////////////////////////////////////////////////////////////////




        // ///////////////////////////////////////////////////////////////////////////////////////
        
        
        float local_sum = 0.0f;

        for (int local_k = tid; local_k < tile_len; local_k += D) {
            local_sum += score_tile[local_k];
        }

        const float tile_sum = block_reduce_sum_from_warps<D>(local_sum, warp_smem);
        // ///////////////////////////////////////////////////////////////////////////////////////




        // /////////////////////////////////////////////////////////////////////////////////////////
                
        float tile_acc = 0.0f;

        for (int local_k = 0; local_k < tile_len; ++local_k) {

            const int kv_idx = tile_start + local_k;

            const float weight = score_tile[local_k];

            const float v_elem = __bfloat162float(v[kv_base + kv_idx * D + tid]);

            tile_acc += weight * v_elem;
        }
        // //////////////////////////////////////////////////////////////////////////////////////////


        
        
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




torch::Tensor optimized_attention (torch::Tensor q, torch::Tensor k, torch::Tensor v) {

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
        optimized_online_attention_kernel_bf16<64><<<grid, dim3(64), 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, H, S_q, S_kv, scale);
    } else {
        optimized_online_attention_kernel_bf16<128><<<grid, dim3(128), 0, at::cuda::getCurrentCUDAStream()>>>(q_ptr, k_ptr, v_ptr, out_ptr, H, S_q, S_kv, scale);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("optimized_attention", &optimized_attention, "Optimized fused online softmax attention BF16");
}
