// Microbenchmarks for the cost-model constants in include/gjp/cost_model/params.hpp; the summary prints them as CostParams initializer lines.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>
#include <gjp/cost_model/params.hpp>
#include <gjp/cost_model/selector.cuh>
#include <gjp/join_project.cuh>
#include <gjp/engines/dense_wit/dense_wit.cuh>
#include <gjp/engines/dt_sparsebmm/dt_sparsebmm.cuh>
#include <baselines/phj_tr/thrust_dedup.cuh>
#include <bench/join_project/phj_tr.cuh>

using gjp::div_up;

constexpr int BW_GRID = 120;
constexpr int BW_BLOCK = 256;

__global__ void store_pairs_bw(gjp::PairXZ* __restrict__ out, int n_pairs, int iters)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  for (int it = 0; it < iters; ++it) {
    for (int i = tid; i < n_pairs; i += nthreads) {
      out[i].x = i;
      out[i].z = i ^ 0x5a5a5a5a;
    }
  }
}

__global__ void tuple2_halfmatrix_bench(
    const int* __restrict__ rows, const int* __restrict__ cols, int tuple_num, int mat_width,
    half* __restrict__ matrix_out)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tuple_num) return;
  matrix_out[(size_t)rows[idx] * (size_t)mat_width + (size_t)cols[idx]] = __float2half(1.0f);
}

__global__ void hgemm_scan_only(const float* __restrict__ matrix_c, int num_elems, unsigned long long* __restrict__ out_sum)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  unsigned long long acc = 0;
  for (int i = tid; i < num_elems; i += stride) acc += (unsigned long long)((matrix_c[i] > 0.5f) ? 1 : 0);
  out_sum[tid] = acc;
}

__global__ void materialize_atomic_per_thread(int n, int* __restrict__ out_count, int* __restrict__ sink)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int pos = atomicAdd(out_count, 1);
  if (pos == -1) sink[0] = idx;
}

__global__ void smem_hash_build_probe(
    const int32_t* __restrict__ d_keys_R, const int32_t* __restrict__ d_keys_S, unsigned long long* __restrict__ d_found,
    int items_R_per_block, int items_S_per_block)
{
  constexpr int MAX_BUILD = 4096;
  constexpr int HT_SIZE = 2048;
  constexpr int HT_MASK = HT_SIZE - 1;

  extern __shared__ char s_raw[];
  int32_t* s_elem = (int32_t*)s_raw;
  int16_t* s_next = (int16_t*)&s_elem[MAX_BUILD + 512];
  int32_t* s_head = (int32_t*)&s_next[MAX_BUILD + 512];

  for (int i = threadIdx.x; i < HT_SIZE; i += blockDim.x) s_head[i] = -1;
  __syncthreads();

  const int base_R = blockIdx.x * items_R_per_block;
  const int base_S = blockIdx.x * items_S_per_block;
  unsigned long long local_found = 0;

  for (int i = threadIdx.x; i < items_R_per_block; i += blockDim.x) {
    const int key = d_keys_R[base_R + i];
    s_elem[i] = key;
    const int32_t last = atomicExch(&s_head[(unsigned int)key & HT_MASK], (int32_t)i);
    s_next[i] = (int16_t)last;
  }
  __syncthreads();

  for (int i = threadIdx.x; i < items_S_per_block; i += blockDim.x) {
    const int key = d_keys_S[base_S + i];
    int32_t pos = s_head[(unsigned int)key & HT_MASK];
    while (pos >= 0) {
      if (s_elem[pos] == key) { local_found++; break; }
      pos = s_next[pos];
    }
  }

  if (local_found > 0) atomicAdd(d_found, local_found);
}

constexpr int EST_SCAN_BLOCK = 256;

__global__ void est_joinsize_scan(const int32_t* __restrict__ keys, int64_t n, uint32_t sample_mask, unsigned long long* __restrict__ d_count)
{
  using BlockReduce = cub::BlockReduce<unsigned long long, EST_SCAN_BLOCK>;
  __shared__ typename BlockReduce::TempStorage temp;

  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  unsigned long long local = 0;
  while (idx < n) {
    const uint32_t h = (uint32_t)keys[idx] * 2654435761u;
    if ((h & sample_mask) == 0u) local++;
    idx += stride;
  }
  const unsigned long long block_sum = BlockReduce(temp).Sum(local);
  if (threadIdx.x == 0 && block_sum > 0u) atomicAdd(d_count, block_sum);
}

__global__ void clustered_gather(const int32_t* __restrict__ in, const int32_t* __restrict__ map, int32_t* __restrict__ out, int64_t n)
{
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
    out[i] = in[map[i]];
  }
}

struct GpuTimer {
  cudaEvent_t start, stop;
  GpuTimer() { CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop)); }
  ~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
  float ms(const std::function<void()>& fn, int warmup) {
    for (int i = 0; i < warmup; i++) fn();
    CHECK_CUDA(cudaEventRecord(start));
    fn();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float out = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&out, start, stop));
    return out;
  }
};

static GpuTimer* g_timer = nullptr;

static inline double GBps(double bytes, double sec) { return bytes / sec / 1e9; }

static uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

template <class T>
static T* device_copy(const std::vector<T>& h)
{
  T* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, sizeof(T) * h.size()));
  CHECK_CUDA(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
  return d;
}

static std::pair<double, double> fit_base_plus_rate(const std::vector<std::pair<double, double>>& samples)
{
  double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
  for (const auto& s : samples) {
    if (s.first <= 0.0 || s.second <= 0.0) continue;
    n += 1.0;
    sx += s.first;
    sy += s.second;
    sxx += s.first * s.first;
    sxy += s.first * s.second;
  }
  const double denom = n * sxx - sx * sx;
  if (n < 2.0 || denom <= 0.0) return {0.0, 0.0};
  const double slope = (n * sxy - sx * sy) / denom;
  const double intercept = (sy - slope * sx) / n;
  return {std::max(0.0, intercept) * 1.0e3, slope > 0.0 ? 1.0 / slope : 0.0};
}

struct TwoTermSample { double a, b, sec; };

static std::pair<double, double> fit_two_rates(const std::vector<TwoTermSample>& samples)
{
  double s_aa = 0.0, s_ab = 0.0, s_bb = 0.0, s_at = 0.0, s_bt = 0.0;
  for (const auto& s : samples) {
    s_aa += s.a * s.a;
    s_ab += s.a * s.b;
    s_bb += s.b * s.b;
    s_at += s.a * s.sec;
    s_bt += s.b * s.sec;
  }
  const double det = s_aa * s_bb - s_ab * s_ab;
  double ca = 0.0, cb = 0.0;
  if (std::fabs(det) > 1.0e-24) {
    ca = (s_at * s_bb - s_bt * s_ab) / det;
    cb = (s_bt * s_aa - s_at * s_ab) / det;
  }
  auto mean_ratio = [&](double TwoTermSample::*work) {
    double sum = 0.0, cnt = 0.0;
    for (const auto& s : samples) {
      if (s.*work <= 0.0) continue;
      sum += s.sec / (s.*work);
      cnt += 1.0;
    }
    return (cnt > 0.0) ? sum / cnt : 0.0;
  };
  if (ca <= 0.0) ca = mean_ratio(&TwoTermSample::a);
  if (cb <= 0.0) cb = mean_ratio(&TwoTermSample::b);
  return {ca > 0.0 ? 1.0 / ca : 0.0, cb > 0.0 ? 1.0 / cb : 0.0};
}

// bw_store_pair_GBps: coalesced stores of 8-byte (x, z) pairs.
static void measure_store(gjp::cost_model::CostParams& m)
{
  constexpr int N_PAIRS = 1 << 26;
  constexpr int ITERS = 200;
  gjp::PairXZ* d_pairs = nullptr;
  CHECK_CUDA(cudaMalloc(&d_pairs, (size_t)N_PAIRS * sizeof(gjp::PairXZ)));
  const float ms = g_timer->ms([&] { store_pairs_bw<<<BW_GRID, BW_BLOCK>>>(d_pairs, N_PAIRS, ITERS); }, 1);
  CHECK_CUDA(cudaGetLastError());
  const double bytes = (double)N_PAIRS * ITERS * sizeof(gjp::PairXZ);
  m.bw_store_pair_GBps = GBps(bytes, ms / 1e3);
  printf("\n[Coalesced store of %d PairXZ x %d]\n  %.3f ms, %.2f GB/s\n", N_PAIRS, ITERS, ms, m.bw_store_pair_GBps);
  CHECK_CUDA(cudaFree(d_pairs));
}

static double time_dense_wit_ms(int dim_x, int dim_z, int words, int hit_z, int hit_word, int iters)
{
  const int dim_x_aligned = ((dim_x + 31) & ~31) + 32;
  const int dim_z_aligned = div_up(dim_z, 128) * 128;
  std::vector<uint32_t> h_R((size_t)words * dim_x_aligned, 0u);
  std::vector<uint32_t> h_S((size_t)words * dim_z_aligned, 0u);
  std::vector<int> h_ids_x(dim_x), h_ids_z(dim_z);
  for (int x = 0; x < dim_x; ++x) {
    h_ids_x[x] = x;
    for (int w = 0; w < words; ++w) h_R[(size_t)w * dim_x_aligned + x] = 1u;
  }
  for (int z = 0; z < dim_z; ++z) h_ids_z[z] = z;
  if (hit_word >= 0) {
    for (int z = 0; z < hit_z; ++z) h_S[(size_t)hit_word * dim_z_aligned + z] = 1u;
  }

  uint32_t* d_R = device_copy(h_R);
  uint32_t* d_S = device_copy(h_S);
  int* d_dense_id2v_z = device_copy(h_ids_z);
  int* d_ID2V_x = device_copy(h_ids_x);
  int* d_ID2V_z = device_copy(h_ids_z);
  gjp::PairXZ* d_out = nullptr;
  int* d_outcnt = nullptr;
  CHECK_CUDA(cudaMalloc(&d_out, sizeof(gjp::PairXZ) * (size_t)dim_x * dim_z));
  CHECK_CUDA(cudaMalloc(&d_outcnt, sizeof(int)));

  const dim3 grid(div_up(dim_x, gjp::dense_wit::X_TILE), div_up(dim_z, gjp::dense_wit::Z_TILE));
  const float ms = g_timer->ms([&] {
    for (int it = 0; it < iters; ++it) {
      CHECK_CUDA(cudaMemsetAsync(d_outcnt, 0, sizeof(int)));
      gjp::dense_wit::tiled_kernel<<<grid, 256>>>(
          dim_x, dim_z, dim_x_aligned, dim_z_aligned, words, d_R, d_S, d_dense_id2v_z, d_ID2V_x, d_ID2V_z, d_out, d_outcnt);
    }
  }, 1);
  CHECK_CUDA(cudaGetLastError());
  for (void* p : {(void*)d_R, (void*)d_S, (void*)d_dense_id2v_z, (void*)d_ID2V_x, (void*)d_ID2V_z, (void*)d_out, (void*)d_outcnt}) {
    CHECK_CUDA(cudaFree(p));
  }
  return ms / iters;
}

// dense_direct_probe_words_s: the DenseWIT kernel with 64-1024 words, the S hit word at varying depth, fitted over probe words and stored pairs.
static void measure_dense_wit(gjp::cost_model::CostParams& m)
{
  constexpr int DIM_X = 1024, DIM_Z = 2048, ITERS = 40;
  struct Case { int words, hit_z, hit_word; };
  const std::vector<Case> cases = {
      {64, 0, -1}, {64, DIM_Z / 4, 15}, {64, DIM_Z / 4, 63}, {64, DIM_Z, 63},
      {256, 0, -1}, {256, DIM_Z / 4, 63}, {256, DIM_Z / 2, 127}, {256, DIM_Z, 255},
      {1024, 0, -1}, {1024, DIM_Z / 4, 255}, {1024, DIM_Z / 2, 511}, {1024, DIM_Z, 1023},
  };
  printf("\n[DenseWIT]\n");
  std::vector<TwoTermSample> samples;
  for (const Case& c : cases) {
    const double ms = time_dense_wit_ms(DIM_X, DIM_Z, c.words, c.hit_z, c.hit_word, ITERS);
    const double hit_words = (c.hit_word >= 0) ? c.hit_word + 1.0 : (double)c.words;
    const double s_words = (double)DIM_X * ((double)c.hit_z * hit_words + (double)(DIM_Z - c.hit_z) * c.words);
    const double hit_tiles = div_up(c.hit_z, gjp::dense_wit::Z_TILE);
    const double all_tiles = div_up(DIM_Z, gjp::dense_wit::Z_TILE);
    const double r_words = (double)DIM_X * (hit_tiles * hit_words + (all_tiles - hit_tiles) * c.words);
    const double store_pairs = (double)DIM_X * c.hit_z;
    samples.push_back({r_words + s_words, store_pairs, ms * 1.0e-3});
    printf("  words=%-4d hit_z=%-4d hit_word=%-4d %.3f ms, probe_words=%.3e, store_pairs=%.3e\n",
           c.words, c.hit_z, c.hit_word, ms, r_words + s_words, store_pairs);
  }
  m.dense_direct_probe_words_s = fit_two_rates(samples).first;
  printf("  probe %.3e words/s\n", m.dense_direct_probe_words_s);
}

struct RowbinCase {
  int nx = 0, ny = 0, nz = 0, unique_per_row = 0;
  int* d_R_rowptr = nullptr;
  int* d_R_col = nullptr;
  int* d_S_rowptr = nullptr;
  int* d_S_col = nullptr;
  int* d_x_worklist = nullptr;
  int* d_ID2V_x = nullptr;
  int* d_ID2V_z = nullptr;
  gjp::PairXZ* d_out = nullptr;
  int* d_outcnt = nullptr;
  int* d_task_counter = nullptr;
  int* d_overflow_count = nullptr;
  int* d_overflow_x = nullptr;

  RowbinCase(int num_rows, int products_per_row, int unique, int force_nz, bool task_counter, bool overflow)
  {
    constexpr int FANOUT_CAP = 32;
    const int fanout_cap = std::max(1, std::min(FANOUT_CAP, products_per_row));
    const int row_deg = div_up(products_per_row, fanout_cap);
    nx = num_rows;
    unique_per_row = unique;
    ny = num_rows * row_deg;
    nz = (force_nz > 0) ? force_nz : std::max(32, div_up(unique, 32) * 32);

    std::vector<int> R_rowptr(nx + 1), R_col, S_rowptr(ny + 1), S_col, worklist(nx), ids_x(nx), ids_z(nz);
    R_col.reserve((size_t)nx * row_deg);
    S_col.reserve((size_t)nx * products_per_row);
    int cur_y = 0, cur_s = 0;
    for (int row = 0; row < nx; ++row) {
      R_rowptr[row] = (int)R_col.size();
      worklist[row] = row;
      ids_x[row] = row;
      int remaining = products_per_row, local = 0;
      while (remaining > 0) {
        const int fanout = std::min(fanout_cap, remaining);
        R_col.push_back(cur_y);
        S_rowptr[cur_y] = cur_s;
        for (int j = 0; j < fanout; ++j, ++cur_s) S_col.push_back((local + j) % unique);
        local += fanout;
        remaining -= fanout;
        ++cur_y;
      }
    }
    R_rowptr[nx] = (int)R_col.size();
    S_rowptr[cur_y] = cur_s;
    for (int z = 0; z < nz; ++z) ids_z[z] = z;

    d_R_rowptr = device_copy(R_rowptr);
    d_R_col = device_copy(R_col);
    d_S_rowptr = device_copy(S_rowptr);
    d_S_col = device_copy(S_col);
    d_x_worklist = device_copy(worklist);
    d_ID2V_x = device_copy(ids_x);
    d_ID2V_z = device_copy(ids_z);
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(gjp::PairXZ) * (size_t)nx * unique));
    CHECK_CUDA(cudaMalloc(&d_outcnt, sizeof(int)));
    if (task_counter) CHECK_CUDA(cudaMalloc(&d_task_counter, sizeof(int)));
    if (overflow) {
      CHECK_CUDA(cudaMalloc(&d_overflow_count, sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_overflow_x, sizeof(int) * (size_t)nx));
    }
  }

  ~RowbinCase()
  {
    for (void* p : {(void*)d_R_rowptr, (void*)d_R_col, (void*)d_S_rowptr, (void*)d_S_col, (void*)d_x_worklist,
                    (void*)d_ID2V_x, (void*)d_ID2V_z, (void*)d_out, (void*)d_outcnt, (void*)d_task_counter,
                    (void*)d_overflow_count, (void*)d_overflow_x}) {
      if (p) cudaFree(p);
    }
  }
};

using RowbinLaunch = std::function<void(const RowbinCase&)>;

struct RowbinBin {
  const char* name;
  int fit_rows;
  std::vector<std::pair<int, int>> fit_samples;
  bool task_counter, overflow;
  RowbinLaunch kernel;
};

static void measure_dt_sparsebmm(gjp::cost_model::CostParams& m, const cudaDeviceProp& prop)
{
  constexpr int ITERS = 20;
  constexpr int THREADS = 256;
  constexpr int MEDIUM_THREADS = 8 * 32;
  const int blocks = std::max(1, prop.multiProcessorCount * 4);

  // sparse_rowbin_build_rows_s: row-worklist build of the four bins over 1K-8M rows.
  auto time_worklist_build_ms = [&](int nx) {
    constexpr int BUILD_ITERS = 40;
    std::vector<std::vector<uint8_t>> h_flags(4, std::vector<uint8_t>(nx, 0));
    for (int x = 0; x < nx; ++x) h_flags[x & 3][x] = 1;
    uint8_t* d_flags[4];
    for (int b = 0; b < 4; ++b) d_flags[b] = device_copy(h_flags[b]);
    const float ms = g_timer->ms([&] {
      for (int it = 0; it < BUILD_ITERS; ++it) {
        gjp::dt_sparsebmm::RowWorklist work[4];
        for (int b = 0; b < 4; ++b) gjp::dt_sparsebmm::build_row_worklist_async(d_flags[b], nx, 0, work[b]);
        CHECK_CUDA(cudaStreamSynchronize(0));
        for (int b = 0; b < 4; ++b) gjp::dt_sparsebmm::destroy_row_worklist(work[b], 0);
        CHECK_CUDA(cudaStreamSynchronize(0));
      }
    }, 1);
    CHECK_CUDA(cudaGetLastError());
    for (int b = 0; b < 4; ++b) CHECK_CUDA(cudaFree(d_flags[b]));
    return ms / BUILD_ITERS;
  };
  std::vector<std::pair<double, double>> build_samples;
  for (int nx : {1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 22, 1 << 23}) {
    build_samples.emplace_back((double)nx, time_worklist_build_ms(nx) * 1.0e-3);
  }
  m.sparse_rowbin_build_rows_s = fit_base_plus_rate(build_samples).second;

  auto time_rowbin_ms = [&](int rows, int products, int unique, bool task_counter, bool overflow, const RowbinLaunch& launch) {
    RowbinCase c(rows, products, unique, 0, task_counter, overflow);
    const float ms = g_timer->ms([&] {
      for (int it = 0; it < ITERS; ++it) {
        CHECK_CUDA(cudaMemsetAsync(c.d_outcnt, 0, sizeof(int)));
        if (c.d_task_counter) CHECK_CUDA(cudaMemsetAsync(c.d_task_counter, 0, sizeof(int)));
        if (c.d_overflow_count) CHECK_CUDA(cudaMemsetAsync(c.d_overflow_count, 0, sizeof(int)));
        launch(c);
      }
    }, 1);
    CHECK_CUDA(cudaGetLastError());
    return ms / ITERS;
  };

#define ROWBIN_ARGS(c) c.nx, c.d_x_worklist, c.d_R_rowptr, c.d_R_col, c.d_S_rowptr, c.d_S_col, c.d_ID2V_x, c.d_ID2V_z
  std::vector<RowbinBin> bins = {
      {"tiny", 1 << 16,
       {{1, 1}, {2, 1}, {4, 1}, {4, 4}, {8, 2}, {8, 8}, {12, 3}, {12, 12}, {15, 4}, {15, 8}, {15, 15}},
       true, false,
       [&](const RowbinCase& c) {
         gjp::dt_sparsebmm::subwarp_linear_kernel<4, 16><<<blocks, THREADS>>>(ROWBIN_ARGS(c), c.d_out, c.d_outcnt, c.d_task_counter);
       }},
      {"small", 1 << 16,
       {{16, 4}, {16, 16}, {24, 4}, {24, 24}, {32, 8}, {32, 32}, {48, 12}, {48, 48}, {63, 16}, {63, 32}, {63, 63}},
       true, false,
       [&](const RowbinCase& c) {
         gjp::dt_sparsebmm::subwarp_linear_kernel<8, 64><<<blocks, THREADS>>>(ROWBIN_ARGS(c), c.d_out, c.d_outcnt, c.d_task_counter);
       }},
      {"medium", 1 << 15,
       {{64, 16}, {128, 32}, {192, 64}, {255, 128}, {384, 128}, {510, 192}},
       true, true,
       [&](const RowbinCase& c) {
         gjp::dt_sparsebmm::warp_hash_kernel<256, 8, 64><<<blocks, MEDIUM_THREADS>>>(
             ROWBIN_ARGS(c), c.d_out, c.d_outcnt, c.d_task_counter, c.d_overflow_count, c.d_overflow_x);
       }},
      {"large", 1 << 12,
       {{512, 32}, {512, 128}, {512, 512}, {1024, 32}, {1024, 256}, {1024, 1024}, {2048, 32}, {2048, 256}, {2048, 1024}, {2048, 2048}},
       false, false,
       [&](const RowbinCase& c) {
         gjp::dt_sparsebmm::launch_ztiled_bitmap(
             c.nx, c.d_x_worklist, c.nz, c.d_R_rowptr, c.d_R_col, c.d_S_rowptr, c.d_S_col, c.d_ID2V_x, c.d_ID2V_z, c.d_out, c.d_outcnt, 0);
       }},
  };
#undef ROWBIN_ARGS

  // sparse_<bin>_scan_products_s, sparse_<bin>_store_pairs_s: each bin's kernel, fitted over products and unique pairs.
  double* scan_s[] = {&m.sparse_tiny_scan_products_s, &m.sparse_small_scan_products_s, &m.sparse_medium_scan_products_s, &m.sparse_large_scan_products_s};
  double* store_s[] = {&m.sparse_tiny_store_pairs_s, &m.sparse_small_store_pairs_s, &m.sparse_medium_store_pairs_s, &m.sparse_large_store_pairs_s};
  printf("\n[DT-SparseBMM]\n");
  printf("  row-worklist build %.3e rows/s\n", m.sparse_rowbin_build_rows_s);
  for (size_t i = 0; i < bins.size(); ++i) {
    const RowbinBin& b = bins[i];
    std::vector<TwoTermSample> samples;
    for (const auto& smp : b.fit_samples) {
      const double ms = time_rowbin_ms(b.fit_rows, smp.first, smp.second, b.task_counter, b.overflow, b.kernel);
      samples.push_back({(double)b.fit_rows * smp.first, (double)b.fit_rows * smp.second, ms * 1.0e-3});
    }
    std::tie(*scan_s[i], *store_s[i]) = fit_two_rates(samples);
    printf("  %-6s scan %.3e products/s, store %.3e pairs/s\n", b.name, *scan_s[i], *store_s[i]);
  }
}

static void cublas_gemm(cublasHandle_t h, int m, int n, int k, const half* A, const half* B, float* C)
{
  const float alpha = 1.0f, beta = 0.0f;
  CHECK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, CUDA_R_16F, n, A, CUDA_R_16F, k,
                            &beta, C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static void measure_hgemm(gjp::cost_model::CostParams& m)
{
  constexpr int M = 4096, N = 4096, K = 4096, ITERS = 20;
  constexpr int NNZ = 1 << 20;
  constexpr int SMALL = 16;

  cublasHandle_t cublas = nullptr;
  CHECK_CUBLAS(cublasCreate(&cublas));
  CHECK_CUBLAS(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

  const size_t bytes_A = (size_t)M * K * sizeof(half);
  const size_t bytes_B = (size_t)K * N * sizeof(half);
  const size_t bytes_C = (size_t)M * N * sizeof(float);
  half *d_A, *d_B, *d_A16, *d_B16;
  float *d_C, *d_C16;
  unsigned long long* d_sum;
  CHECK_CUDA(cudaMalloc(&d_A16, sizeof(half) * SMALL * SMALL));
  CHECK_CUDA(cudaMalloc(&d_B16, sizeof(half) * SMALL * SMALL));
  CHECK_CUDA(cudaMalloc(&d_C16, sizeof(float) * SMALL * SMALL));
  CHECK_CUDA(cudaMemset(d_A16, 0, sizeof(half) * SMALL * SMALL));
  CHECK_CUDA(cudaMemset(d_B16, 0, sizeof(half) * SMALL * SMALL));
  CHECK_CUDA(cudaMemset(d_C16, 0, sizeof(float) * SMALL * SMALL));
  cublas_gemm(cublas, SMALL, SMALL, SMALL, d_A16, d_B16, d_C16);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<int> h_Arow(NNZ), h_Acol(NNZ), h_Brow(NNZ), h_Bcol(NNZ);
  uint32_t seed = 246813579u;
  for (int i = 0; i < NNZ; ++i) { h_Arow[i] = i % M; h_Acol[i] = (int)(xorshift32(seed) % (uint32_t)K); }
  for (int i = 0; i < NNZ; ++i) { h_Brow[i] = i % K; h_Bcol[i] = (int)(xorshift32(seed) % (uint32_t)N); }
  int* d_Arow = device_copy(h_Arow);
  int* d_Acol = device_copy(h_Acol);
  int* d_Brow = device_copy(h_Brow);
  int* d_Bcol = device_copy(h_Bcol);
  CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
  CHECK_CUDA(cudaMalloc(&d_B, bytes_B));
  CHECK_CUDA(cudaMalloc(&d_C, bytes_C));
  CHECK_CUDA(cudaMalloc(&d_sum, (size_t)BW_GRID * BW_BLOCK * sizeof(unsigned long long)));
  CHECK_CUDA(cudaMemset(d_C, 0, bytes_C));

  printf("\n[HGEMM]\n");
  // hgemm_memset_GBps: clearing the two half-precision input matrices.
  const float ms_memset = g_timer->ms([&] {
    for (int it = 0; it < ITERS; ++it) {
      CHECK_CUDA(cudaMemsetAsync(d_A, 0, bytes_A));
      CHECK_CUDA(cudaMemsetAsync(d_B, 0, bytes_B));
    }
  }, 1);
  m.hgemm_memset_GBps = GBps((double)(bytes_A + bytes_B) * ITERS, ms_memset / 1e3);
  printf("  memset of A and B (%d x %d, %d x %d): %.2f GB/s\n", M, K, K, N, m.hgemm_memset_GBps);

  // hgemm_tuple_scatter_tuples_s: writing the tuples into the half-precision matrices.
  const float ms_scatter = g_timer->ms([&] {
    for (int it = 0; it < ITERS; ++it) {
      tuple2_halfmatrix_bench<<<div_up(NNZ, 256), 256>>>(d_Arow, d_Acol, NNZ, K, d_A);
      tuple2_halfmatrix_bench<<<div_up(NNZ, 256), 256>>>(d_Brow, d_Bcol, NNZ, N, d_B);
    }
  }, 1);
  CHECK_CUDA(cudaGetLastError());
  m.hgemm_tuple_scatter_tuples_s = 2.0 * NNZ * ITERS / (ms_scatter / 1e3);
  printf("  tuple scatter (2 x %d tuples): %.3e tuples/s\n", NNZ, m.hgemm_tuple_scatter_tuples_s);

  // hgemm_tc_flops_s: cuBLAS FP16 GEMM on Tensor Cores.
  const float ms_gemm = g_timer->ms([&] { for (int it = 0; it < ITERS; ++it) cublas_gemm(cublas, M, N, K, d_A, d_B, d_C); }, 1);
  m.hgemm_tc_flops_s = 2.0 * M * N * K * ITERS / (ms_gemm / 1e3);
  printf("  GEMM %d x %d x %d: %.3f ms, %.2f TFLOP/s\n", M, N, K, ms_gemm / ITERS, m.hgemm_tc_flops_s / 1e12);

  // hgemm_output_scan_GBps: scanning the FP32 output matrix.
  CHECK_CUDA(cudaMemset(d_C, 0, bytes_C));
  const float ms_scan = g_timer->ms([&] { for (int it = 0; it < ITERS; ++it) hgemm_scan_only<<<BW_GRID, BW_BLOCK>>>(d_C, M * N, d_sum); }, 1);
  CHECK_CUDA(cudaGetLastError());
  m.hgemm_output_scan_GBps = GBps((double)bytes_C * ITERS, ms_scan / 1e3);
  printf("  output scan (%d x %d floats): %.2f GB/s\n", M, N, m.hgemm_output_scan_GBps);

  // gmem_atomic_add_ops_s_thread: one atomicAdd per output pair on one counter, as the materialization reserves its slots.
  constexpr int ATOMIC_N = 1 << 26, ATOMIC_THREADS = 512;
  int *d_count, *d_sink;
  CHECK_CUDA(cudaMalloc(&d_count, sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_sink, sizeof(int)));
  const float ms_atomic = g_timer->ms([&] {
    for (int it = 0; it < ITERS; ++it) {
      CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(int)));
      materialize_atomic_per_thread<<<div_up(ATOMIC_N, ATOMIC_THREADS), ATOMIC_THREADS>>>(ATOMIC_N, d_count, d_sink);
    }
  }, 1);
  CHECK_CUDA(cudaGetLastError());
  m.gmem_atomic_add_ops_s_thread = (double)ATOMIC_N * ITERS / (ms_atomic * 1.0e-3);
  printf("  per-thread atomicAdd on one counter (%d threads): %.3e ops/s\n", ATOMIC_N, m.gmem_atomic_add_ops_s_thread);

  for (void* p : {(void*)d_Arow, (void*)d_Acol, (void*)d_Brow, (void*)d_Bcol, (void*)d_A, (void*)d_B, (void*)d_C, (void*)d_sum,
                  (void*)d_A16, (void*)d_B16, (void*)d_C16, (void*)d_count, (void*)d_sink}) {
    CHECK_CUDA(cudaFree(p));
  }
  CHECK_CUBLAS(cublasDestroy(cublas));
}

static std::vector<int32_t> random_i32(int64_t n, uint32_t seed, uint32_t mask = 0xFFFFFFFFu)
{
  std::vector<int32_t> v(n);
  for (int64_t i = 0; i < n; i++) v[i] = (int32_t)(xorshift32(seed) & mask);
  return v;
}

static void measure_mapping(gjp::cost_model::CostParams& m)
{
  printf("\n[Mapping]\n");
  // sparse_mapping_sort_32bit_tuples_s: CUB radix sort of 32-bit key-value pairs.
  {
    constexpr int N = 1 << 26;
    std::vector<int32_t> h_keys(N), h_vals(N);
    uint32_t seed = 12345;
    for (int i = 0; i < N; i++) { h_keys[i] = (int32_t)xorshift32(seed); h_vals[i] = (int32_t)xorshift32(seed); }
    int32_t* d_keys_in = device_copy(h_keys);
    int32_t* d_vals_in = device_copy(h_vals);
    int32_t *d_keys_out, *d_vals_out;
    CHECK_CUDA(cudaMalloc(&d_keys_out, sizeof(int32_t) * N));
    CHECK_CUDA(cudaMalloc(&d_vals_out, sizeof(int32_t) * N));
    size_t temp_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out, N, 0, 32));
    void* d_temp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
    const float ms = g_timer->ms([&] {
      size_t tb = temp_bytes;
      cub::DeviceRadixSort::SortPairs(d_temp, tb, d_keys_in, d_keys_out, d_vals_in, d_vals_out, N, 0, 32);
    }, 2);
    m.sparse_mapping_sort_32bit_tuples_s = N / (ms * 1e-3);
    printf("  radix sort of %d int32 pairs: %.3f ms, %.3e tuples/s\n", N, ms, m.sparse_mapping_sort_32bit_tuples_s);
    for (void* p : {(void*)d_keys_in, (void*)d_vals_in, (void*)d_keys_out, (void*)d_vals_out, d_temp}) CHECK_CUDA(cudaFree(p));
  }
  // sparse_mapping_linear_pass_tuples_s: CUB inclusive scan over int32.
  {
    constexpr int N = 1 << 26, ITERS = 20;
    int32_t* d_in = device_copy(random_i32(N, 24680, 1u));
    int32_t* d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(int32_t) * N));
    size_t temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, d_in, d_out, N));
    void* d_temp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
    const float ms = g_timer->ms([&] {
      for (int it = 0; it < ITERS; ++it) {
        size_t tb = temp_bytes;
        cub::DeviceScan::InclusiveSum(d_temp, tb, d_in, d_out, N);
      }
    }, 1);
    m.sparse_mapping_linear_pass_tuples_s = (double)N * ITERS / (ms * 1e-3);
    printf("  inclusive scan of %d int32: %.3e tuples/s\n", N, m.sparse_mapping_linear_pass_tuples_s);
    for (void* p : {(void*)d_in, (void*)d_out, d_temp}) CHECK_CUDA(cudaFree(p));
  }
  // sparse_mapping_base_ms: the selector's mapping and CSR time on R and S of 1024 tuples each.
  {
    constexpr int N = 1024, TRIALS = 21;
    std::vector<int> h_x(N), h_y(N), h_z(N);
    uint32_t seed = 13579;
    for (int i = 0; i < N; i++) { h_x[i] = i; h_y[i] = (int)(xorshift32(seed) % N); h_z[i] = (int)(xorshift32(seed) % N); }
    int* d_x = device_copy(h_x);
    int* d_y = device_copy(h_y);
    int* d_z = device_copy(h_z);
    gjp::cost_model::SelectorOptions options;
    std::vector<double> ms;
    for (int t = 0; t < TRIALS + 3; ++t) {
      gjp::cost_model::SelectorTimes times;
      auto res = gjp::cost_model::select(d_x, d_y, N, d_y, d_z, N, options, times, 0);
      CHECK_CUDA(cudaStreamSynchronize(0));
      if (t >= 3) ms.push_back(times.mapping_ms + times.csr_ms);
      res.free_all_async(0);
    }
    CHECK_CUDA(cudaStreamSynchronize(0));
    std::sort(ms.begin(), ms.end());
    m.sparse_mapping_base_ms = ms[ms.size() / 2];
    printf("  fixed cost (mapping + CSR of 2 x %d tuples, median of %d): %.3f ms\n", N, TRIALS, m.sparse_mapping_base_ms);
    for (void* p : {(void*)d_x, (void*)d_y, (void*)d_z}) CHECK_CUDA(cudaFree(p));
  }
}

static void measure_classical(gjp::cost_model::CostParams& m)
{
  printf("\n[Classical]\n");

  // classical_thrust_sort_unique_pairs_s: the thrust dedup as PHJ-TR runs it.
  {
    constexpr int N = 1 << 26;
    std::vector<int32_t> h_x(N), h_z(N);
    uint32_t seed = 54321;
    for (int i = 0; i < N; i++) { h_x[i] = (int32_t)xorshift32(seed); h_z[i] = (int32_t)xorshift32(seed); }
    int32_t* d_x_orig = device_copy(h_x);
    int32_t* d_z_orig = device_copy(h_z);
    int32_t *d_x, *d_z;
    CHECK_CUDA(cudaMalloc(&d_x, sizeof(int32_t) * N));
    CHECK_CUDA(cudaMalloc(&d_z, sizeof(int32_t) * N));
    const float ms = g_timer->ms([&] {
      gjp::PairXZ* d_out = nullptr;
      CHECK_CUDA(cudaMemcpy(d_x, d_x_orig, sizeof(int32_t) * N, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaMemcpy(d_z, d_z_orig, sizeof(int32_t) * N, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaMalloc(&d_out, sizeof(gjp::PairXZ) * N));
      uint32_t unique_count = 0;
      baselines::phj_tr::dedup_pairs(d_x, d_z, (unsigned long long)N, d_out, unique_count);
      CHECK_CUDA(cudaFree(d_out));
    }, 2);
    m.classical_thrust_sort_unique_pairs_s = N / (ms * 1e-3);
    printf("  thrust dedup of %d pairs: %.3f ms, %.3e pairs/s\n", N, ms, m.classical_thrust_sort_unique_pairs_s);
    for (void* p : {(void*)d_x_orig, (void*)d_z_orig, (void*)d_x, (void*)d_z}) CHECK_CUDA(cudaFree(p));
  }

  // classical_partition_var_tuples_s: PHJ-TR's partitioning of two tables at 1M and 20M tuples each.
  {
    constexpr int BEGIN_BIT = 0, END_BIT = 16;
    constexpr int N_PART = 1 << (END_BIT - BEGIN_BIT);
    constexpr int64_t N_SMALL = 1000000, N_LARGE = 20000000;
    std::vector<int32_t> h_keys(N_LARGE), h_vals(N_LARGE);
    uint32_t seed = 99999;
    for (int64_t i = 0; i < N_LARGE; i++) { h_keys[i] = (int32_t)(xorshift32(seed) & 0xFFFF); h_vals[i] = (int32_t)xorshift32(seed); }
    int32_t* d_keys_in = device_copy(h_keys);
    int32_t* d_vals_in = device_copy(h_vals);

    auto partition_one_table = [&](int64_t n) {
      int32_t *keys_out = nullptr, *vals_out = nullptr, *counts = nullptr, *offsets = nullptr;
      void *sort_temp = nullptr, *hist_temp = nullptr, *scan_temp = nullptr;
      size_t sort_tb = 0, hist_tb = 0, scan_tb = 0;
      cudaMalloc(&keys_out, sizeof(int32_t) * n);
      cudaMalloc(&vals_out, sizeof(int32_t) * n);
      cub::DeviceRadixSort::SortPairs(nullptr, sort_tb, d_keys_in, keys_out, d_vals_in, vals_out, (int)n, BEGIN_BIT, END_BIT);
      cudaMalloc(&sort_temp, sort_tb);
      cub::DeviceRadixSort::SortPairs(sort_temp, sort_tb, d_keys_in, keys_out, d_vals_in, vals_out, (int)n, BEGIN_BIT, END_BIT);
      cudaFree(sort_temp);
      cudaMalloc(&counts, sizeof(int32_t) * N_PART);
      cudaMalloc(&offsets, sizeof(int32_t) * N_PART);
      cub::DeviceHistogram::HistogramEven(nullptr, hist_tb, keys_out, counts, N_PART + 1, 0, N_PART, (int)n);
      cudaMalloc(&hist_temp, hist_tb);
      cub::DeviceHistogram::HistogramEven(hist_temp, hist_tb, keys_out, counts, N_PART + 1, 0, N_PART, (int)n);
      cudaFree(hist_temp);
      cub::DeviceScan::InclusiveSum(nullptr, scan_tb, counts, offsets, N_PART);
      cudaMalloc(&scan_temp, scan_tb);
      cub::DeviceScan::InclusiveSum(scan_temp, scan_tb, counts, offsets, N_PART);
      cudaFree(scan_temp);
    };
    auto time_two_tables_ms = [&](int64_t n) {
      for (int w = 0; w < 2; w++) {
        partition_one_table(n);
        partition_one_table(n);
        CHECK_CUDA(cudaDeviceSynchronize());
      }
      return g_timer->ms([&] { partition_one_table(n); partition_one_table(n); }, 0);
    };
    const double t_small = time_two_tables_ms(N_SMALL);
    const double t_large = time_two_tables_ms(N_LARGE);
    const double n_small = 2.0 * N_SMALL, n_large = 2.0 * N_LARGE;
    m.classical_partition_var_tuples_s = (t_large > t_small) ? (n_large - n_small) / ((t_large - t_small) * 1e-3)
                                                             : n_large / (t_large * 1e-3);
    printf("  partition of 2 x 1M / 2 x 20M tuples: %.3f / %.3f ms -> %.3e tuples/s\n",
           t_small, t_large, m.classical_partition_var_tuples_s);
    CHECK_CUDA(cudaFree(d_keys_in));
    CHECK_CUDA(cudaFree(d_vals_in));
  }

  // classical_hash_join_pure_tuples_s: hash build and probe in the shape of PHJ-TR's join kernel (65536 blocks x 512 threads x 59 KB).
  constexpr int PHJ_BLOCKS = 1 << 16, PHJ_THREADS = 512;
  constexpr size_t PHJ_SMEM = 59 * 1024;
  {
    constexpr int ITEMS_PER_BLOCK = 128;
    constexpr int64_t N_SIDE = (int64_t)PHJ_BLOCKS * ITEMS_PER_BLOCK;
    std::vector<int32_t> h_R(N_SIDE), h_S(N_SIDE);
    uint32_t seed = 77777;
    for (int64_t i = 0; i < N_SIDE; i++) h_R[i] = (int32_t)(xorshift32(seed) & 2047);
    for (int64_t i = 0; i < N_SIDE; i++) h_S[i] = (int32_t)(xorshift32(seed) & 2047);
    int32_t* d_R = device_copy(h_R);
    int32_t* d_S = device_copy(h_S);
    unsigned long long* d_found;
    CHECK_CUDA(cudaMalloc(&d_found, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_found, 0, sizeof(unsigned long long)));
    CHECK_CUDA(cudaFuncSetAttribute(smem_hash_build_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PHJ_SMEM));
    const float ms = g_timer->ms([&] {
      smem_hash_build_probe<<<PHJ_BLOCKS, PHJ_THREADS, PHJ_SMEM>>>(d_R, d_S, d_found, ITEMS_PER_BLOCK, ITEMS_PER_BLOCK);
    }, 2);
    m.classical_hash_join_pure_tuples_s = 2.0 * N_SIDE / (ms * 1e-3);
    printf("  hash build + probe of 2 x %lld tuples: %.3f ms, %.3e tuples/s\n", (long long)N_SIDE, ms, m.classical_hash_join_pure_tuples_s);
    for (void* p : {(void*)d_R, (void*)d_S, (void*)d_found}) CHECK_CUDA(cudaFree(p));
  }

  // classical_est_joinsize_scan_tuples_s: the sampled join-size estimate's scan over 20M tuples.
  {
    constexpr int64_t N = 20000000;
    constexpr uint32_t SAMPLE_MASK = (1u << 5) - 1u;
    int32_t* d_keys = device_copy(random_i32(N, 11111));
    unsigned long long* d_count;
    CHECK_CUDA(cudaMalloc(&d_count, sizeof(unsigned long long)));
    const int grid = std::min<int>((int)((N + EST_SCAN_BLOCK - 1) / EST_SCAN_BLOCK), 65535);
    const float ms = g_timer->ms([&] {
      CHECK_CUDA(cudaMemset(d_count, 0, sizeof(unsigned long long)));
      est_joinsize_scan<<<grid, EST_SCAN_BLOCK>>>(d_keys, N, SAMPLE_MASK, d_count);
    }, 2);
    m.classical_est_joinsize_scan_tuples_s = N / (ms * 1e-3);
    printf("  join-size estimate scan of %lld tuples: %.3f ms, %.3e tuples/s\n", (long long)N, ms, m.classical_est_joinsize_scan_tuples_s);
    for (void* p : {(void*)d_keys, (void*)d_count}) CHECK_CUDA(cudaFree(p));
  }

  // classical_gather_tuples_s: the materialization gather with a partition-clustered map.
  {
    constexpr int64_t N = 25000000;
    constexpr int N_PART = 65536;
    constexpr int PER_PART = (int)(N / N_PART);
    std::vector<int32_t> h_in(N), h_map(N);
    uint32_t seed = 33333;
    for (int64_t i = 0; i < N; i++) h_in[i] = (int32_t)xorshift32(seed);
    for (int p = 0; p < N_PART; p++) {
      for (int j = 0; j < PER_PART; j++) h_map[p * PER_PART + j] = p * PER_PART + (int)(xorshift32(seed) % (unsigned)PER_PART);
    }
    int32_t* d_in = device_copy(h_in);
    int32_t* d_map = device_copy(h_map);
    int32_t* d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(int32_t) * N));
    const int grid = std::min<int>((int)((N + 255) / 256), 65535);
    const float ms = g_timer->ms([&] { clustered_gather<<<grid, 256>>>(d_in, d_map, d_out, N); }, 2);
    m.classical_gather_tuples_s = N / (ms * 1e-3);
    printf("  clustered gather of %lld tuples: %.3f ms, %.3e tuples/s\n", (long long)N, ms, m.classical_gather_tuples_s);
    for (void* p : {(void*)d_in, (void*)d_map, (void*)d_out}) CHECK_CUDA(cudaFree(p));
  }
}

struct TinyInput {
  std::vector<int> Rx, Ry, Sy, Sz;
  void add_rows(int first_x, int rows, int p)
  {
    for (int x = first_x; x < first_x + rows; ++x) {
      Rx.push_back(x);
      Ry.push_back(x);
      for (int j = 0; j < p; ++j) {
        Sy.push_back(x);
        Sz.push_back((x * p + j) % 4096);
      }
    }
  }
};

static double fixed_cost_ms(const TinyInput& in, const gjp::EngineType* engine)
{
  constexpr int WARMUP = 3, TRIALS = 21;
  int* d_Rx = device_copy(in.Rx);
  int* d_Ry = device_copy(in.Ry);
  int* d_Sy = device_copy(in.Sy);
  int* d_Sz = device_copy(in.Sz);
  const int nR = (int)in.Rx.size(), nS = (int)in.Sy.size();
  gjp::cost_model::SelectorOptions options;
  gjp::cost_model::SelectorTimes times;
  auto plan = gjp::cost_model::select(d_Rx, d_Ry, nR, d_Sy, d_Sz, nS, options, times, 0);
  gjp::JoinProject join_project(options, 0);
  std::vector<gjp::PairXZ> out;
  std::vector<double> ms;
  for (int t = 0; t < WARMUP + TRIALS; ++t) {
    double run_ms = 0.0;
    if (engine != nullptr) {
      join_project.engine(*engine).run(gjp::engine_input(plan), out, run_ms);
    } else {
      bench::join_project::PHJTRJoinProject run;
      bench::join_project::run_phj_tr_join_project(d_Rx, d_Ry, nR, d_Sz, d_Sy, nS, run);
      run_ms = run.estimation_ms + run.allocation_ms + run.materialization_ms + run.dedup_ms;
    }
    if (t >= WARMUP) ms.push_back(run_ms);
  }
  plan.free_all_async(0);
  CHECK_CUDA(cudaStreamSynchronize(0));
  for (void* p : {(void*)d_Rx, (void*)d_Ry, (void*)d_Sy, (void*)d_Sz}) CHECK_CUDA(cudaFree(p));
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

// The *_base_ms fixed costs: the engines (and the driver's Classical path) on tiny inputs of 64 rows with 8, 32, 256 or 1024 products per row.
static void measure_engine_fixed_costs(gjp::cost_model::CostParams& m)
{
  constexpr int ROWS = 64;
  const int products[4] = {8, 32, 256, 1024};
  const char* names[4] = {"tiny", "small", "medium", "large"};
  const gjp::EngineType sparse = gjp::EngineType::ENGINE_DT_SparseBMM;
  const gjp::EngineType dense = gjp::EngineType::ENGINE_DenseWIT;
  const gjp::EngineType hgemm = gjp::EngineType::ENGINE_HGEMM;
  printf("\n[Fixed costs on tiny inputs (median of 21 runs)]\n");

  // A bin's base is what adding its rows to the tiny rows costs; the rest of a one-bin run is sparse_engine_base_ms.
  TinyInput tiny;
  tiny.add_rows(0, ROWS, products[0]);
  const double e_tiny = fixed_cost_ms(tiny, &sparse);
  double bin_ms[4] = {0.0, 0.0, 0.0, 0.0};
  double engine_sum = 0.0;
  for (int b = 1; b < 4; ++b) {
    TinyInput only, with_tiny = tiny;
    only.add_rows(0, ROWS, products[b]);
    with_tiny.add_rows(ROWS, ROWS, products[b]);
    const double e_b = fixed_cost_ms(only, &sparse);
    const double e_tb = fixed_cost_ms(with_tiny, &sparse);
    bin_ms[b] = std::max(0.0, e_tb - e_tiny);
    engine_sum += e_b - bin_ms[b];
    printf("  DT-SparseBMM %-6s only %.3f ms, with tiny rows %.3f ms\n", names[b], e_b, e_tb);
  }
  m.sparse_engine_base_ms = std::max(0.0, engine_sum / 3.0);
  bin_ms[0] = std::max(0.0, e_tiny - m.sparse_engine_base_ms);
  m.sparse_tiny_base_ms = bin_ms[0];
  m.sparse_small_base_ms = bin_ms[1];
  m.sparse_medium_base_ms = bin_ms[2];
  m.sparse_large_base_ms = bin_ms[3];
  printf("  DT-SparseBMM tiny only %.3f ms -> engine %.3f ms, bins %.3f / %.3f / %.3f / %.3f ms\n",
         e_tiny, m.sparse_engine_base_ms, bin_ms[0], bin_ms[1], bin_ms[2], bin_ms[3]);

  m.dense_direct_base_ms = fixed_cost_ms(tiny, &dense);
  m.hgemm_base_ms = fixed_cost_ms(tiny, &hgemm);
  m.classical_base_ms = fixed_cost_ms(tiny, nullptr);
  printf("  DenseWIT %.3f ms, HGEMM %.3f ms, Classical (PHJ-TR + dedup) %.3f ms\n",
         m.dense_direct_base_ms, m.hgemm_base_ms, m.classical_base_ms);
}

int main()
{
  CHECK_CUDA(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  cudaMemPool_t pool;
  CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
  uint64_t threshold = UINT64_MAX;
  CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
  printf("GPU: %s (SM %d.%d), SMs=%d, mem=%.1f GB\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         (double)prop.totalGlobalMem / 1e9);

  GpuTimer timer;
  g_timer = &timer;
  gjp::cost_model::CostParams m{};
  measure_store(m);
  measure_dense_wit(m);
  measure_dt_sparsebmm(m, prop);
  measure_hgemm(m);
  measure_mapping(m);
  measure_classical(m);
  measure_engine_fixed_costs(m);

  printf("\n[CostParams]\n");
#define ROW(f) printf("  /*%s=*/%.4g,\n", #f, m.f)
  ROW(bw_store_pair_GBps);
  ROW(dense_direct_probe_words_s);
  ROW(dense_direct_base_ms);
  ROW(sparse_engine_base_ms);
  ROW(sparse_rowbin_build_rows_s);
  ROW(sparse_tiny_base_ms);
  ROW(sparse_tiny_scan_products_s);
  ROW(sparse_tiny_store_pairs_s);
  ROW(sparse_small_base_ms);
  ROW(sparse_small_scan_products_s);
  ROW(sparse_small_store_pairs_s);
  ROW(sparse_medium_base_ms);
  ROW(sparse_medium_scan_products_s);
  ROW(sparse_medium_store_pairs_s);
  ROW(sparse_large_base_ms);
  ROW(sparse_large_scan_products_s);
  ROW(sparse_large_store_pairs_s);
  ROW(gmem_atomic_add_ops_s_thread);
  ROW(hgemm_memset_GBps);
  ROW(hgemm_tuple_scatter_tuples_s);
  ROW(hgemm_tc_flops_s);
  ROW(hgemm_output_scan_GBps);
  ROW(hgemm_base_ms);
  ROW(classical_base_ms);
  ROW(classical_est_joinsize_scan_tuples_s);
  ROW(classical_partition_var_tuples_s);
  ROW(classical_hash_join_pure_tuples_s);
  ROW(classical_gather_tuples_s);
  ROW(classical_thrust_sort_unique_pairs_s);
  ROW(sparse_mapping_base_ms);
  ROW(sparse_mapping_sort_32bit_tuples_s);
  ROW(sparse_mapping_linear_pass_tuples_s);
#undef ROW
  return 0;
}
