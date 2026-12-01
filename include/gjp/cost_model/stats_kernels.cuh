#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/block/block_reduce.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/cost_model/params.hpp>
#include <gjp/cost_model/feasibility.cuh>

namespace gjp::cost_model {

// Logarithmic degree groups of the DenseWIT model: group 0 holds degree 0, group b >= 1 holds degrees in [2^(b-1), 2^b).
constexpr int NBINS = 33;

__device__ __forceinline__ int log2_bin_u32(uint32_t deg) {
    if (deg == 0) return 0;
    int lg = 31 - __clz(deg);
    int b  = 1 + lg;
    if (b >= NBINS) b = NBINS - 1;
    return b;
}

static __global__ void hist_rowdeg_bins_from_rowptr(
    const int* __restrict__ rowptr, int nx,
    uint32_t* __restrict__ bin_cnt,
    uint64_t* __restrict__ bin_sum
) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= nx) return;
    uint32_t deg = (uint32_t)(rowptr[x+1] - rowptr[x]);
    int b = log2_bin_u32(deg);
    atomicAdd(&bin_cnt[b], 1u);
    atomicAdd((unsigned long long*)&bin_sum[b], (unsigned long long)deg);
}

static __global__ void build_zdeg(const int* __restrict__ S_col, int nnzS, int nz, int* __restrict__ zdeg) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nnzS) return;
    int z = S_col[i];
    if ((unsigned)z < (unsigned)nz) atomicAdd(&zdeg[z], 1);
}

static __global__ void hist_deg_bins_from_array(
    const int* __restrict__ deg_arr, int n,
    uint32_t* __restrict__ bin_cnt,
    uint64_t* __restrict__ bin_sum
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    uint32_t deg = (uint32_t)deg_arr[i];
    int b = log2_bin_u32(deg);
    atomicAdd(&bin_cnt[b], 1u);
    atomicAdd((unsigned long long*)&bin_sum[b], (unsigned long long)deg);
}

static __global__ void hist_ydeg_from_Rcol(const int* __restrict__ R_col, int nnzR, int ny, int* __restrict__ ydeg) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nnzR) return;
    int y = R_col[i];
    if ((unsigned)y < (unsigned)ny) atomicAdd(&ydeg[y], 1);
}

static __global__ void degS_from_rowptr(const int* __restrict__ S_rowptr, int ny, int* __restrict__ degS) {
    int y = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (y >= ny) return;
    degS[y] = S_rowptr[y+1] - S_rowptr[y];
}

// wsumRS[w] = sum of degR(y) * degS(y) over the 32 y values of word w.
static __global__ void word_sums_rs_only_from_ydeg_degS(
    const int* __restrict__ ydeg, const int* __restrict__ degS,
    int ny,
    uint64_t* __restrict__ wsumRS
) {
    int y = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (y >= ny) return;

    const int w = y >> 5;
    const uint64_t r = (uint64_t)(uint32_t)ydeg[y];
    const uint64_t s = (uint64_t)(uint32_t)degS[y];
    atomicAdd((unsigned long long*)&wsumRS[w], (unsigned long long)(r * s));
}

// rho_word[w] = wsumRS[w] / (nnzR * nnzS), and rho_total = OUT_J / (nnzR * nnzS).
static __global__ void make_word_probs(
    const uint64_t* __restrict__ wsumRS, int words,
    double inv_nnzRnnzS,
    float* __restrict__ rho_word,
    uint64_t* __restrict__ outJ,
    float* __restrict__ d_rho_total
) {
    int w = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (w >= words) return;
    rho_word[w] = (float)((double)wsumRS[w] * inv_nnzRnnzS);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_rho_total = (double)(*outJ) * inv_nnzRnnzS;
    }
}

// Expected words probed for a row-column group pair.
__device__ __forceinline__ float expected_checked_words_wordwise_prefix_dev(
    float dRx, float dSz,
    const float* __restrict__ prefix_rho,
    int words
) {
    if (dRx <= 0.0f || dSz <= 0.0f || words <= 0) return 0.0f;

    const float k = dRx * dSz;
    float checked_words = 0.0f;

    #pragma unroll 1
    for (int w = 0; w < words; ++w) {
        const float reach = __expf(-k * prefix_rho[w]);
        checked_words += reach;
        if (reach < 1e-6f) break;
    }
    return checked_words;
}

__device__ __forceinline__ float p_hit_rho_total_dev(float dRx, float dSz, float rho_total) {
    return 1.0f - __expf(-(dRx * dSz) * rho_total);
}

static __global__ void est_probe_words_total_bins_wordwise(
    const uint32_t* __restrict__ cntX,
    const uint64_t* __restrict__ sumX,
    const uint32_t* __restrict__ cntZ,
    const uint64_t* __restrict__ sumZ,
    const float* __restrict__ d_prefix_rho,
    int words,
    const float* __restrict__ d_rho_total,
    double* __restrict__ d_probe_words_total,
    double* __restrict__ d_outP_estimated
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= NBINS * NBINS) return;

    int i = idx / NBINS;
    int j = idx - i * NBINS;

    const uint32_t cx = cntX[i];
    const uint32_t cz = cntZ[j];
    if (cx == 0 || cz == 0) return;

    const float dRx = (float)((double)sumX[i] / (double)cx);
    const float dSz = (float)((double)sumZ[j] / (double)cz);
    if (dRx <= 0.0f || dSz <= 0.0f) return;

    const float checked_words = expected_checked_words_wordwise_prefix_dev(dRx, dSz, d_prefix_rho, words);
    const double contrib = (double)cx * (double)cz * (double)checked_words;
    atomicAdd(d_probe_words_total, contrib);

    const float rho_total = *d_rho_total;
    const float p_hit = p_hit_rho_total_dev(dRx, dSz, rho_total);
    atomicAdd(d_outP_estimated, (double)cx * (double)cz * (double)p_hit);
}

}  // namespace gjp::cost_model
