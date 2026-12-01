#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gjp/engines/dt_sparsebmm/dt_sparsebmm.cuh>
#include <gjp/join_aggregate/value_mapping.cuh>
#include <gjp/common/cuda_utils.cuh>

namespace gjp::join_aggregate {

struct PairXZValueSum {
    int x;
    int z;
    std::int64_t numerator;
};

static_assert(sizeof(PairXZValueSum) == 16, "SUM product output must remain 16 bytes");

struct DTSparseValueStats {
    int tiny_rows = 0;
    int small_rows = 0;
    int medium_rows = 0;
    int large_rows = 0;
    int cooperative_rows = 0;
    int cooperative_blocks_per_row = 0;
    int hash_overflow_rows = 0;
    int large_hash_slots = 0;
    unsigned long long fallback_tile_tasks = 0;
    unsigned long long overflow_bitmap_words = 0;
    unsigned long long overflow_compact_groups = 0;
    int overflow_blocks_per_row = 0;
    double worklist_ms = 0.0;
    double tiny_ms = 0.0;
    double small_ms = 0.0;
    double medium_ms = 0.0;
    double large_ms = 0.0;
    double cooperative_ms = 0.0;
    double overflow_ms = 0.0;
};

struct DTValueHashResult {
    int status;  // 0: existing, 1: inserted, 2: overflow
    int slot;
};

template <int HASH_SLOTS, int LOAD_LIMIT, int PROBE_LIMIT>
__device__ __forceinline__ DTValueHashResult dt_value_hash_find_or_insert(std::uint32_t* slots, std::uint32_t z)
{
    static_assert((HASH_SLOTS & (HASH_SLOTS - 1)) == 0, "HASH_SLOTS must be a power of two");
    const std::uint32_t key = z + 1u;
    const std::uint32_t hash = dt_sparsebmm::fast_hash<HASH_SLOTS>(z);
    #pragma unroll 1
    for (int probe = 0; probe < PROBE_LIMIT; ++probe) {
        const int slot = static_cast<int>((hash + static_cast<std::uint32_t>(probe)) & (HASH_SLOTS - 1u));
        const std::uint32_t old = atomicCAS(&slots[slot], 0u, key);
        if (old == 0u) return DTValueHashResult{1, slot};
        if (old == key) return DTValueHashResult{0, slot};
    }
    return DTValueHashResult{2, -1};
}

struct DTValueCooperativePlan {
    bool use = false;
    int blocks_per_row = 1;
};

static inline DTValueCooperativePlan make_dt_value_cooperative_plan(const BagCSRSelectResult& mapped, int large_rows)
{
    DTValueCooperativePlan plan;
    constexpr int MAX_COOPERATIVE_NZ = 128;
    if (large_rows <= 0 || mapped.nz <= 0 || mapped.nz > MAX_COOPERATIVE_NZ) {
        return plan;
    }
    const int target_blocks = std::max(1, dt_sparsebmm::multiprocessor_count() * dt_sparsebmm::TARGET_BLOCKS_PER_SM);
    if (large_rows >= target_blocks) return plan;

    const unsigned long long avg_row_degree =
        (mapped.sparse_rowdeg_large +
         static_cast<unsigned long long>(large_rows) - 1ull) /
        static_cast<unsigned long long>(large_rows);
    const int useful_blocks = static_cast<int>(std::min<unsigned long long>(32ull, (avg_row_degree + 255ull) / 256ull));
    const int desired_blocks = std::min(32, (target_blocks + large_rows - 1) / large_rows);
    plan.blocks_per_row = std::max(1, std::min(useful_blocks, desired_blocks));
    plan.use = plan.blocks_per_row > 1;
    return plan;
}

static inline int dt_value_max_optin_shared_bytes()
{
    int device = 0;
    int bytes = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return bytes;
}

class ValuePhaseEvent {
public:
    ValuePhaseEvent()
    {
        CHECK_CUDA(cudaEventCreate(&start_));
        CHECK_CUDA(cudaEventCreate(&stop_));
    }

    ~ValuePhaseEvent()
    {
        if (start_ != nullptr) cudaEventDestroy(start_);
        if (stop_ != nullptr) cudaEventDestroy(stop_);
    }

    void start(cudaStream_t stream)
    {
        active_ = true;
        CHECK_CUDA(cudaEventRecord(start_, stream));
    }

    void stop(cudaStream_t stream)
    {
        CHECK_CUDA(cudaEventRecord(stop_, stream));
    }

    double elapsed()
    {
        if (!active_) return 0.0;
        CHECK_CUDA(cudaEventSynchronize(stop_));
        float milliseconds = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start_, stop_));
        return milliseconds;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
    bool active_ = false;
};

__device__ __forceinline__ void value_atomic_add_i64(std::int64_t* address, std::int64_t value)
{
    atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value));
}

__device__ __forceinline__ void write_value_output(
    unsigned long long base, int offset,
    int original_x, int original_z,
    std::int64_t sum,
    bool swap_output,
    PairXZValueSum* output, unsigned long long output_capacity, unsigned int* overflow)
{
    const unsigned long long position = base + static_cast<unsigned long long>(offset);
    if (position < output_capacity) {
        output[position] = swap_output
            ? PairXZValueSum{original_z, original_x, sum}
            : PairXZValueSum{original_x, original_z, sum};
    } else {
        atomicExch(overflow, 1u);
    }
}

template <int LANES_PER_ROW, int ROW_CAPACITY, int MAX_WARPS = 8>
__global__ void dt_sparse_value_subwarp_linear(
    int num_x_work, const int* __restrict__ x_worklist,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const std::int64_t* __restrict__ r_value,
    const int* __restrict__ s_row_ptr, const int* __restrict__ s_col_idx,
    const std::int64_t* __restrict__ s_value,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool swap_output,
    bool exclude_equal_pairs,
    PairXZValueSum* __restrict__ output, unsigned long long output_capacity,
    unsigned long long* __restrict__ output_count, unsigned int* __restrict__ overflow,
    int* __restrict__ task_counter)
{
    constexpr int groups_per_warp = 32 / LANES_PER_ROW;
    constexpr int group_count = MAX_WARPS * groups_per_warp;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group_in_warp = lane / LANES_PER_ROW;
    const int leader = group_in_warp * LANES_PER_ROW;
    const int lane_in_group = lane - leader;
    const int group = warp * groups_per_warp + group_in_warp;
    const unsigned mask = (((1u << LANES_PER_ROW) - 1u) << leader);
    __shared__ int unique_z[group_count * ROW_CAPACITY];
    __shared__ std::int64_t states[group_count * ROW_CAPACITY];
    __shared__ int unique_count[group_count];

    while (true) {
        int work = 0;
        if (lane_in_group == 0) work = atomicAdd(task_counter, 1);
        work = __shfl_sync(mask, work, leader);
        if (work >= num_x_work) return;
        const int x = x_worklist[work];
        int* group_z = unique_z + group * ROW_CAPACITY;
        std::int64_t* group_state = states + group * ROW_CAPACITY;
        if (lane_in_group == 0) unique_count[group] = 0;
        __syncwarp(mask);

        for (int r_pos = r_row_ptr[x]; r_pos < r_row_ptr[x + 1]; ++r_pos) {
            const int y = r_col_idx[r_pos];
            for (int base = s_row_ptr[y]; base < s_row_ptr[y + 1];
                 base += LANES_PER_ROW) {
                const int s_pos = base + lane_in_group;
                const bool valid = s_pos < s_row_ptr[y + 1];
                const int z = valid ? s_col_idx[s_pos] : 0;
                const std::int64_t contribution = valid
                    ? r_value[r_pos] * s_value[s_pos]
                    : 0;
                unsigned active = __ballot_sync(mask, valid);
                while (active != 0u) {
                    const int source = __ffs(static_cast<int>(active)) - 1;
                    const int candidate_z = __shfl_sync(mask, z, source);
                    const std::int64_t candidate = __shfl_sync(mask, contribution, source);
                    if (lane_in_group == 0) {
                        int position = -1;
                        const int count = unique_count[group];
                        for (int i = 0; i < count; ++i) {
                            if (group_z[i] == candidate_z) {
                                position = i;
                                break;
                            }
                        }
                        if (position >= 0) {
                            group_state[position] += candidate;
                        } else if (count < ROW_CAPACITY) {
                            group_z[count] = candidate_z;
                            group_state[count] = candidate;
                            unique_count[group] = count + 1;
                        }
                    }
                    active &= active - 1u;
                }
            }
        }
        __syncwarp(mask);

        const int original_x = id2v_x[x];
        const int count = unique_count[group];
        for (int i = lane_in_group; i < count; i += LANES_PER_ROW) {
            const int original_z = id2v_z[group_z[i]];
            if (exclude_equal_pairs && original_x == original_z) continue;
            const unsigned long long position = atomicAdd(output_count, 1ull);
            write_value_output(
                position, 0, original_x, original_z, group_state[i],
                swap_output, output, output_capacity, overflow);
        }
        __syncwarp(mask);
    }
}

template <int HASH_SLOTS, int LOAD_LIMIT, int PROBE_LIMIT>
__global__ void dt_sparse_value_block_hash(
    int num_x_work, const int* __restrict__ x_worklist,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const std::int64_t* __restrict__ r_value,
    const int* __restrict__ s_row_ptr, const int* __restrict__ s_col_idx,
    const std::int64_t* __restrict__ s_value,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool swap_output,
    bool exclude_equal_pairs,
    PairXZValueSum* __restrict__ output, unsigned long long output_capacity,
    unsigned long long* __restrict__ output_count, unsigned int* __restrict__ output_overflow,
    int* __restrict__ hash_overflow_count, int* __restrict__ hash_overflow_x)
{
    extern __shared__ unsigned char dynamic_shared[];
    auto* keys = reinterpret_cast<std::uint32_t*>(dynamic_shared);
    auto* states = reinterpret_cast<std::int64_t*>(dynamic_shared + sizeof(std::uint32_t) * HASH_SLOTS);
    __shared__ int next_r;
    __shared__ int unique_count;
    __shared__ int failed;
    const int work = static_cast<int>(blockIdx.x);
    if (work >= num_x_work) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int x = x_worklist[work];
    for (int slot = tid; slot < HASH_SLOTS; slot += blockDim.x) {
        keys[slot] = 0u;
        states[slot] = 0;
    }
    if (tid == 0) {
        next_r = r_row_ptr[x];
        unique_count = 0;
        failed = 0;
    }
    __syncthreads();

    const int r_end = r_row_ptr[x + 1];
    while (true) {
        int r_pos = 0;
        if (lane == 0) r_pos = atomicAdd(&next_r, 1);
        r_pos = __shfl_sync(0xffffffffu, r_pos, 0);
        // Leave the loop as a whole warp: a per-lane read of `failed` can differ within a warp and strand the remaining lanes in the next full-mask shuffle.
        const bool stop = r_pos >= r_end || atomicAdd(&failed, 0) != 0;
        if (__any_sync(0xffffffffu, stop)) break;
        const int y = r_col_idx[r_pos];
        for (int base = s_row_ptr[y]; base < s_row_ptr[y + 1]; base += 32) {
            const int s_pos = base + lane;
            const bool valid = s_pos < s_row_ptr[y + 1];
            const std::uint32_t z = valid
                ? static_cast<std::uint32_t>(s_col_idx[s_pos]) : 0u;
            DTValueHashResult hash_result{0, -1};
            if (valid) {
                hash_result = dt_value_hash_find_or_insert<HASH_SLOTS, LOAD_LIMIT, PROBE_LIMIT>(keys, z);
            }
            if (__ballot_sync(0xffffffffu, valid && hash_result.status == 2) != 0u) {
                if (lane == 0) atomicExch(&failed, 1);
                break;
            }
            if (valid) {
                value_atomic_add_i64(&states[hash_result.slot], r_value[r_pos] * s_value[s_pos]);
            }
            const unsigned inserted_mask = __ballot_sync(0xffffffffu, valid && hash_result.status == 1);
            const int inserted = __popc(inserted_mask);
            int base_unique = 0;
            if (lane == 0 && inserted > 0) {
                base_unique = atomicAdd(&unique_count, inserted);
            }
            base_unique = __shfl_sync(0xffffffffu, base_unique, 0);
            if (base_unique + inserted > LOAD_LIMIT) {
                if (lane == 0) atomicExch(&failed, 1);
                break;
            }
        }
    }
    __syncthreads();
    if (failed != 0) {
        if (tid == 0) {
            const int position = atomicAdd(hash_overflow_count, 1);
            hash_overflow_x[position] = x;
        }
        return;
    }

    const int original_x = id2v_x[x];
    for (int base = 0; base < HASH_SLOTS; base += blockDim.x) {
        const int slot = base + tid;
        const bool occupied = slot < HASH_SLOTS && keys[slot] != 0u;
        const int z = occupied ? static_cast<int>(keys[slot] - 1u) : 0;
        const int original_z = occupied ? id2v_z[z] : 0;
        const bool keep = occupied && !(exclude_equal_pairs && original_x == original_z);
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        unsigned long long output_base = 0;
        if (lane == 0 && keep_mask != 0u) {
            output_base = atomicAdd(output_count, static_cast<unsigned long long>(__popc(keep_mask)));
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = keep_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
            write_value_output(
                output_base, __popc(lower), original_x, original_z,
                states[slot], swap_output,
                output, output_capacity, output_overflow);
        }
    }
}

__global__ void dt_sparse_value_cooperative_accumulate(
    int num_x_work, const int* __restrict__ x_worklist,
    int nz,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const std::int64_t* __restrict__ r_value,
    const int* __restrict__ s_row_ptr, const int* __restrict__ s_col_idx,
    const std::int64_t* __restrict__ s_value,
    std::int64_t* __restrict__ row_states,
    std::uint32_t* __restrict__ row_presence, int presence_words)
{
    __shared__ std::int64_t local[128];
    __shared__ std::uint32_t local_presence[4];
    const int work = static_cast<int>(blockIdx.y);
    if (work >= num_x_work) return;
    for (int z = threadIdx.x; z < nz; z += blockDim.x) local[z] = 0;
    for (int word = threadIdx.x; word < presence_words;
         word += blockDim.x) {
        local_presence[word] = 0u;
    }
    __syncthreads();
    const int x = x_worklist[work];
    const int r_begin = r_row_ptr[x];
    const int r_end = r_row_ptr[x + 1];
    const long long degree = static_cast<long long>(r_end - r_begin);
    const int begin = r_begin + static_cast<int>(degree * blockIdx.x / gridDim.x);
    const int end = r_begin + static_cast<int>(degree * (blockIdx.x + 1) / gridDim.x);
    for (int r_pos = begin + threadIdx.x; r_pos < end;
         r_pos += blockDim.x) {
        const int y = r_col_idx[r_pos];
        for (int s_pos = s_row_ptr[y]; s_pos < s_row_ptr[y + 1]; ++s_pos) {
            const int z = s_col_idx[s_pos];
            value_atomic_add_i64(&local[z], r_value[r_pos] * s_value[s_pos]);
            atomicOr(&local_presence[z >> 5], 1u << (z & 31));
        }
    }
    __syncthreads();
    for (int z = threadIdx.x; z < nz; z += blockDim.x) {
        if (local[z] != 0) {
            value_atomic_add_i64(&row_states[static_cast<std::size_t>(work) * nz + z], local[z]);
        }
    }
    for (int word = threadIdx.x; word < presence_words;
         word += blockDim.x) {
        const std::uint32_t bits = local_presence[word];
        if (bits != 0u) {
            atomicOr(&row_presence[static_cast<std::size_t>(work) * presence_words + word], bits);
        }
    }
}

__global__ void dt_sparse_value_cooperative_emit(
    int num_x_work, const int* __restrict__ x_worklist,
    int nz,
    const std::int64_t* __restrict__ row_states,
    const std::uint32_t* __restrict__ row_presence, int presence_words,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool swap_output,
    bool exclude_equal_pairs,
    PairXZValueSum* __restrict__ output, unsigned long long output_capacity,
    unsigned long long* __restrict__ output_count, unsigned int* __restrict__ overflow)
{
    const int work = static_cast<int>(blockIdx.x);
    if (work >= num_x_work) return;
    const int lane = threadIdx.x & 31;
    const int original_x = id2v_x[x_worklist[work]];
    const int z = threadIdx.x;
    const std::int64_t sum = z < nz
        ? row_states[static_cast<std::size_t>(work) * nz + z]
        : 0;
    const int original_z = z < nz ? id2v_z[z] : 0;
    const bool present = z < nz &&
        (row_presence[
             static_cast<std::size_t>(work) * presence_words + (z >> 5)] &
         (1u << (z & 31))) != 0u;
    const bool keep = present && !(exclude_equal_pairs && original_x == original_z);
    const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
    unsigned long long base = 0;
    if (lane == 0 && keep_mask != 0u) {
        base = atomicAdd(output_count, static_cast<unsigned long long>(__popc(keep_mask)));
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    if (keep) {
        const unsigned lower = keep_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
        write_value_output(
            base, __popc(lower), original_x, original_z, sum,
            swap_output, output, output_capacity, overflow);
    }
}

// Overflow rows use the Boolean DT-SparseBMM bitmap only as a compact group index.
// Payload state is stored densely over discovered groups, not over the full z domain, so every overflow row is traversed once for discovery and once for aggregation regardless of nz.
__global__ void dt_sparse_value_overflow_discover(
    unsigned long long task_count, int overflow_rows, int blocks_per_row, int bitmap_words_per_row,
    const int* __restrict__ overflow_x,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const int* __restrict__ s_row_ptr, const int* __restrict__ s_col_idx,
    std::uint32_t* __restrict__ bitmap)
{
    for (unsigned long long task = blockIdx.x; task < task_count;
         task += gridDim.x) {
        const int work = static_cast<int>(task / blocks_per_row);
        if (work >= overflow_rows) return;
        const int part = static_cast<int>(task % blocks_per_row);
        const int x = overflow_x[work];
        const int r_begin = r_row_ptr[x];
        const int r_end = r_row_ptr[x + 1];
        const long long degree = static_cast<long long>(r_end - r_begin);
        const int begin = r_begin + static_cast<int>(degree * part / blocks_per_row);
        const int end = r_begin + static_cast<int>(degree * (part + 1) / blocks_per_row);
        auto* row_bitmap = bitmap + static_cast<std::size_t>(work) * bitmap_words_per_row;
        for (int r_pos = begin + threadIdx.x; r_pos < end;
             r_pos += blockDim.x) {
            const int y = r_col_idx[r_pos];
            for (int s_pos = s_row_ptr[y]; s_pos < s_row_ptr[y + 1]; ++s_pos) {
                const int z = s_col_idx[s_pos];
                atomicOr(&row_bitmap[z >> 5], 1u << (z & 31));
            }
        }
    }
}

template <int BLOCK_THREADS>
__global__ void dt_sparse_value_overflow_word_prefix(
    int overflow_rows, int bitmap_words_per_row,
    const std::uint32_t* __restrict__ bitmap,
    std::uint32_t* __restrict__ word_prefix,
    std::uint64_t* __restrict__ row_group_counts)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= overflow_rows) return;
    using BlockScan = cub::BlockScan<std::uint64_t, BLOCK_THREADS>;
    __shared__ typename BlockScan::TempStorage scan_storage;
    const int words_per_thread = (bitmap_words_per_row + BLOCK_THREADS - 1) / BLOCK_THREADS;
    const int begin = threadIdx.x * words_per_thread;
    const int end = min(begin + words_per_thread, bitmap_words_per_row);
    const std::size_t row_base = static_cast<std::size_t>(row) * bitmap_words_per_row;
    std::uint32_t local_prefix = 0;
    for (int word = begin; word < end; ++word) {
        word_prefix[row_base + word] = local_prefix;
        local_prefix += __popc(bitmap[row_base + word]);
    }
    std::uint64_t thread_offset = 0;
    std::uint64_t row_total = 0;
    BlockScan(scan_storage).ExclusiveSum(static_cast<std::uint64_t>(local_prefix), thread_offset, row_total);
    for (int word = begin; word < end; ++word) {
        word_prefix[row_base + word] += static_cast<std::uint32_t>(thread_offset);
    }
    if (threadIdx.x == 0) row_group_counts[row] = row_total;
}

__global__ void dt_sparse_value_finish_row_offsets(
    int rows,
    const std::uint64_t* __restrict__ row_group_counts,
    std::uint64_t* __restrict__ row_offsets)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        row_offsets[rows] = rows == 0
            ? 0ull : row_offsets[rows - 1] + row_group_counts[rows - 1];
    }
}

__global__ void dt_sparse_value_overflow_accumulate(
    unsigned long long task_count, int overflow_rows, int blocks_per_row, int bitmap_words_per_row,
    const int* __restrict__ overflow_x,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const std::int64_t* __restrict__ r_value,
    const int* __restrict__ s_row_ptr, const int* __restrict__ s_col_idx,
    const std::int64_t* __restrict__ s_value,
    const std::uint32_t* __restrict__ bitmap,
    const std::uint32_t* __restrict__ word_prefix,
    const std::uint64_t* __restrict__ row_offsets,
    std::int64_t* __restrict__ compact_states)
{
    for (unsigned long long task = blockIdx.x; task < task_count;
         task += gridDim.x) {
        const int work = static_cast<int>(task / blocks_per_row);
        if (work >= overflow_rows) return;
        const int part = static_cast<int>(task % blocks_per_row);
        const int x = overflow_x[work];
        const int r_begin = r_row_ptr[x];
        const int r_end = r_row_ptr[x + 1];
        const long long degree = static_cast<long long>(r_end - r_begin);
        const int begin = r_begin + static_cast<int>(degree * part / blocks_per_row);
        const int end = r_begin + static_cast<int>(degree * (part + 1) / blocks_per_row);
        const std::size_t row_base = static_cast<std::size_t>(work) * bitmap_words_per_row;
        for (int r_pos = begin + threadIdx.x; r_pos < end;
             r_pos += blockDim.x) {
            const int y = r_col_idx[r_pos];
            for (int s_pos = s_row_ptr[y]; s_pos < s_row_ptr[y + 1]; ++s_pos) {
                const int z = s_col_idx[s_pos];
                const int word = z >> 5;
                const int bit = z & 31;
                const std::uint32_t lower_bits = bit == 0
                    ? 0u : ((1u << bit) - 1u);
                const std::uint64_t local_offset =
                    word_prefix[row_base + word] +
                    __popc(bitmap[row_base + word] & lower_bits);
                value_atomic_add_i64(
                    &compact_states[row_offsets[work] + local_offset],
                    r_value[r_pos] * s_value[s_pos]);
            }
        }
    }
}

__global__ void dt_sparse_value_overflow_materialize(
    std::size_t bitmap_word_count, int bitmap_words_per_row,
    const int* __restrict__ overflow_x,
    const std::uint32_t* __restrict__ bitmap,
    const std::uint32_t* __restrict__ word_prefix,
    const std::uint64_t* __restrict__ row_offsets,
    const std::int64_t* __restrict__ compact_states,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    int nz,
    bool swap_output,
    bool exclude_equal_pairs,
    PairXZValueSum* __restrict__ output, unsigned long long output_capacity,
    unsigned long long* __restrict__ output_count, unsigned int* __restrict__ overflow)
{
    std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (flat < bitmap_word_count) {
        const int work = static_cast<int>(flat / bitmap_words_per_row);
        const int word = static_cast<int>(flat % bitmap_words_per_row);
        const int original_x = id2v_x[overflow_x[work]];
        std::uint32_t bits = bitmap[flat];
        int kept = 0;
        for (std::uint32_t remaining = bits; remaining != 0u;
             remaining &= remaining - 1u) {
            const int bit = __ffs(static_cast<int>(remaining)) - 1;
            const int z = (word << 5) + bit;
            if (z < nz) {
                const int original_z = id2v_z[z];
                if (!exclude_equal_pairs || original_x != original_z) ++kept;
            }
        }
        unsigned long long output_base = 0;
        if (kept > 0) {
            output_base = atomicAdd(output_count, static_cast<unsigned long long>(kept));
        }
        int emitted = 0;
        int rank = 0;
        while (bits != 0u) {
            const int bit = __ffs(static_cast<int>(bits)) - 1;
            const int z = (word << 5) + bit;
            if (z < nz) {
                const int original_z = id2v_z[z];
                if (!exclude_equal_pairs || original_x != original_z) {
                    const std::uint64_t state_index = row_offsets[work] + word_prefix[flat] + rank;
                    write_value_output(
                        output_base, emitted, original_x, original_z,
                        compact_states[state_index], swap_output,
                        output, output_capacity, overflow);
                    ++emitted;
                }
            }
            ++rank;
            bits &= bits - 1u;
        }
        flat += stride;
    }
}

template <int HASH_SLOTS, int LOAD_LIMIT>
static inline void launch_value_hash_kernel(
    int rows, const int* worklist,
    const ValueCSRSelectResult& mapped,
    bool swap_output,
    bool exclude_equal_pairs,
    PairXZValueSum* output, unsigned long long output_capacity,
    unsigned long long* output_count, unsigned int* output_overflow,
    int* hash_overflow_count, int* hash_overflow_x,
    cudaStream_t stream)
{
    constexpr int shared_bytes = HASH_SLOTS * static_cast<int>(sizeof(std::uint32_t) + sizeof(std::int64_t));
    CHECK_CUDA(cudaFuncSetAttribute(
        dt_sparse_value_block_hash<HASH_SLOTS, LOAD_LIMIT, 64>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        shared_bytes));
    dt_sparse_value_block_hash<HASH_SLOTS, LOAD_LIMIT, 64>
        <<<rows, 256, shared_bytes, stream>>>(
            rows, worklist,
            mapped.structure.R_full.d_row_ptr, mapped.structure.R_full.d_col_idx, mapped.d_r_value,
            mapped.structure.S_full.d_row_ptr, mapped.structure.S_full.d_col_idx, mapped.d_s_value,
            mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
            swap_output, exclude_equal_pairs,
            output, output_capacity, output_count, output_overflow,
            hash_overflow_count, hash_overflow_x);
    CHECK_CUDA(cudaGetLastError());
}

class DTSparseValueExecutor {
public:

    void prepare(const ValueCSRSelectResult& mapped, DTSparseValueStats& stats, cudaStream_t stream)
    {
        const auto& metadata = mapped.structure.sparse_rowbin_meta;
        if (!metadata.available) {
            throw std::runtime_error("DT-Sparse value aggregate requires row-bin metadata");
        }
        worklist_event_.start(stream);
        dt_sparsebmm::build_row_worklist_async(metadata.d_tiny_flags, mapped.structure.nx, stream, tiny_);
        dt_sparsebmm::build_row_worklist_async(metadata.d_small_flags, mapped.structure.nx, stream, small_);
        dt_sparsebmm::build_row_worklist_async(metadata.d_medium_flags, mapped.structure.nx, stream, medium_);
        dt_sparsebmm::build_row_worklist_async(metadata.d_large_flags, mapped.structure.nx, stream, large_);
        worklist_event_.stop(stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        stats.tiny_rows = tiny_.num;
        stats.small_rows = small_.num;
        stats.medium_rows = medium_.num;
        stats.large_rows = large_.num;
        // The architecture-derived planner targets multiprocessor_count * blocks_per_SM blocks and partitions a large row only when the independent row count cannot occupy that grid.
        // SUM carries an explicit presence bitmap so exact zero-sum groups do not disable this path.
        cooperative_plan_ = make_dt_value_cooperative_plan(mapped.structure, large_.num);
        stats.cooperative_rows = cooperative_plan_.use ? large_.num : 0;
        stats.cooperative_blocks_per_row = cooperative_plan_.use
            ? cooperative_plan_.blocks_per_row : 0;
        CHECK_CUDA(cudaMallocAsync(&task_counter_, sizeof(int), stream));
        CHECK_CUDA(cudaMallocAsync(&hash_overflow_count_, sizeof(int), stream));
        CHECK_CUDA(cudaMallocAsync(
            &hash_overflow_x_,
            sizeof(int) * static_cast<std::size_t>(mapped.structure.nx),
            stream));
        if (cooperative_plan_.use) {
            CHECK_CUDA(cudaMallocAsync(
                &cooperative_states_,
                sizeof(std::int64_t) * static_cast<std::size_t>(large_.num) *
                    mapped.structure.nz,
                stream));
            cooperative_presence_words_ = (mapped.structure.nz + 31) / 32;
            CHECK_CUDA(cudaMallocAsync(
                &cooperative_presence_,
                sizeof(std::uint32_t) *
                    static_cast<std::size_t>(large_.num) *
                    cooperative_presence_words_,
                stream));
        }
        prepared_ = true;
    }

    void launch(
        const ValueCSRSelectResult& mapped,
        bool swap_output,
        bool exclude_equal_pairs,
        PairXZValueSum* output, unsigned long long output_capacity,
        unsigned long long* output_count, unsigned int* output_overflow,
        DTSparseValueStats& stats,
        cudaStream_t stream)
    {
        if (!prepared_) throw std::runtime_error("value executor not prepared");
        const int persistent_blocks = std::max(
            1, dt_sparsebmm::multiprocessor_count() *
                dt_sparsebmm::TARGET_BLOCKS_PER_SM);
        CHECK_CUDA(cudaMemsetAsync(hash_overflow_count_, 0, sizeof(int), stream));
        if (tiny_.num > 0) {
            CHECK_CUDA(cudaMemsetAsync(task_counter_, 0, sizeof(int), stream));
            tiny_event_.start(stream);
            dt_sparse_value_subwarp_linear<
                4, dt_sparsebmm::TINY_PRODUCTS_THRESHOLD>
                <<<persistent_blocks, 256, 0, stream>>>(
                    tiny_.num, tiny_.d_x,
                    mapped.structure.R_full.d_row_ptr,
                    mapped.structure.R_full.d_col_idx, mapped.d_r_value,
                    mapped.structure.S_full.d_row_ptr,
                    mapped.structure.S_full.d_col_idx, mapped.d_s_value,
                    mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
                    swap_output, exclude_equal_pairs,
                    output, output_capacity, output_count, output_overflow,
                    task_counter_);
            CHECK_CUDA(cudaGetLastError());
            tiny_event_.stop(stream);
        }
        if (small_.num > 0) {
            CHECK_CUDA(cudaMemsetAsync(task_counter_, 0, sizeof(int), stream));
            small_event_.start(stream);
            dt_sparse_value_subwarp_linear<
                8, dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD>
                <<<persistent_blocks, 256, 0, stream>>>(
                    small_.num, small_.d_x,
                    mapped.structure.R_full.d_row_ptr,
                    mapped.structure.R_full.d_col_idx, mapped.d_r_value,
                    mapped.structure.S_full.d_row_ptr,
                    mapped.structure.S_full.d_col_idx, mapped.d_s_value,
                    mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
                    swap_output, exclude_equal_pairs,
                    output, output_capacity, output_count, output_overflow,
                    task_counter_);
            CHECK_CUDA(cudaGetLastError());
            small_event_.stop(stream);
        }
        if (medium_.num > 0) {
            medium_event_.start(stream);
            launch_value_hash_kernel<1024, 768>(
                medium_.num, medium_.d_x, mapped,
                swap_output, exclude_equal_pairs,
                output, output_capacity, output_count, output_overflow,
                hash_overflow_count_, hash_overflow_x_, stream);
            medium_event_.stop(stream);
        }
        if (large_.num > 0) {
            if (cooperative_plan_.use) {
                const std::size_t cells = static_cast<std::size_t>(large_.num) * mapped.structure.nz;
                CHECK_CUDA(cudaMemsetAsync(cooperative_states_, 0, sizeof(std::int64_t) * cells, stream));
                CHECK_CUDA(cudaMemsetAsync(
                    cooperative_presence_, 0,
                    sizeof(std::uint32_t) *
                        static_cast<std::size_t>(large_.num) *
                        cooperative_presence_words_,
                    stream));
                cooperative_event_.start(stream);
                const dim3 grid(cooperative_plan_.blocks_per_row, large_.num);
                dt_sparse_value_cooperative_accumulate
                    <<<grid, 256, 0, stream>>>(
                        large_.num, large_.d_x, mapped.structure.nz,
                        mapped.structure.R_full.d_row_ptr,
                        mapped.structure.R_full.d_col_idx, mapped.d_r_value,
                        mapped.structure.S_full.d_row_ptr,
                        mapped.structure.S_full.d_col_idx, mapped.d_s_value,
                        cooperative_states_,
                        cooperative_presence_, cooperative_presence_words_);
                dt_sparse_value_cooperative_emit
                    <<<large_.num, 128, 0, stream>>>(
                        large_.num, large_.d_x, mapped.structure.nz,
                        cooperative_states_,
                        cooperative_presence_, cooperative_presence_words_,
                        mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
                        swap_output, exclude_equal_pairs,
                        output, output_capacity, output_count, output_overflow);
                CHECK_CUDA(cudaGetLastError());
                cooperative_event_.stop(stream);
            } else {
                large_event_.start(stream);
                if (dt_value_max_optin_shared_bytes() >= 96 * 1024) {
                    launch_value_hash_kernel<8192, 6144>(
                        large_.num, large_.d_x, mapped,
                        swap_output, exclude_equal_pairs,
                        output, output_capacity,
                        output_count, output_overflow,
                        hash_overflow_count_, hash_overflow_x_, stream);
                    stats.large_hash_slots = 8192;
                } else {
                    launch_value_hash_kernel<4096, 3072>(
                        large_.num, large_.d_x, mapped,
                        swap_output, exclude_equal_pairs,
                        output, output_capacity,
                        output_count, output_overflow,
                        hash_overflow_count_, hash_overflow_x_, stream);
                    stats.large_hash_slots = 4096;
                }
                large_event_.stop(stream);
            }
        }

        int overflow_rows = 0;
        CHECK_CUDA(cudaMemcpyAsync(&overflow_rows, hash_overflow_count_, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        stats.hash_overflow_rows = overflow_rows;
        if (overflow_rows > 0) {
            constexpr int blocks_per_row = 4;
            const int bitmap_words_per_row = static_cast<int>(
                (static_cast<std::uint64_t>(mapped.structure.nz) + 31ull) /
                32ull);
            if (static_cast<std::size_t>(overflow_rows) >
                std::numeric_limits<std::size_t>::max() /
                    static_cast<std::size_t>(bitmap_words_per_row)) {
                throw std::runtime_error("value overflow bitmap size exceeds size_t");
            }
            const std::size_t bitmap_word_count = static_cast<std::size_t>(overflow_rows) * bitmap_words_per_row;
            std::uint32_t* d_bitmap = nullptr;
            std::uint32_t* d_word_prefix = nullptr;
            std::uint64_t* d_row_group_counts = nullptr;
            std::uint64_t* d_row_offsets = nullptr;
            std::int64_t* d_compact_states = nullptr;
            void* d_scan_temporary = nullptr;
            std::size_t scan_temporary_bytes = 0;
            overflow_event_.start(stream);
            CHECK_CUDA(cudaMallocAsync(&d_bitmap, sizeof(std::uint32_t) * bitmap_word_count, stream));
            CHECK_CUDA(cudaMallocAsync(&d_word_prefix, sizeof(std::uint32_t) * bitmap_word_count, stream));
            CHECK_CUDA(cudaMallocAsync(&d_row_group_counts, sizeof(std::uint64_t) * overflow_rows, stream));
            CHECK_CUDA(cudaMallocAsync(&d_row_offsets, sizeof(std::uint64_t) * (overflow_rows + 1ull), stream));
            CHECK_CUDA(cudaMemsetAsync(d_bitmap, 0, sizeof(std::uint32_t) * bitmap_word_count, stream));

            const unsigned long long row_tasks = static_cast<unsigned long long>(overflow_rows) * blocks_per_row;
            const unsigned int task_blocks = static_cast<unsigned int>(
                std::min<unsigned long long>(row_tasks, 1000000ull));
            dt_sparse_value_overflow_discover
                <<<task_blocks, 256, 0, stream>>>(
                    row_tasks, overflow_rows, blocks_per_row,
                    bitmap_words_per_row, hash_overflow_x_,
                    mapped.structure.R_full.d_row_ptr, mapped.structure.R_full.d_col_idx,
                    mapped.structure.S_full.d_row_ptr, mapped.structure.S_full.d_col_idx,
                    d_bitmap);
            dt_sparse_value_overflow_word_prefix<256>
                <<<overflow_rows, 256, 0, stream>>>(
                    overflow_rows, bitmap_words_per_row,
                    d_bitmap, d_word_prefix, d_row_group_counts);
            CHECK_CUDA(cub::DeviceScan::ExclusiveSum(
                nullptr, scan_temporary_bytes,
                d_row_group_counts, d_row_offsets,
                overflow_rows, stream));
            if (scan_temporary_bytes > 0) {
                CHECK_CUDA(cudaMallocAsync(&d_scan_temporary, scan_temporary_bytes, stream));
            }
            CHECK_CUDA(cub::DeviceScan::ExclusiveSum(
                d_scan_temporary, scan_temporary_bytes,
                d_row_group_counts, d_row_offsets,
                overflow_rows, stream));
            dt_sparse_value_finish_row_offsets<<<1, 1, 0, stream>>>(overflow_rows, d_row_group_counts, d_row_offsets);

            std::uint64_t compact_groups = 0;
            CHECK_CUDA(cudaMemcpyAsync(
                &compact_groups, d_row_offsets + overflow_rows,
                sizeof(compact_groups), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (compact_groups > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t)) {
                throw std::runtime_error("value overflow compact state size exceeds size_t");
            }
            if (compact_groups > 0) {
                CHECK_CUDA(cudaMallocAsync(
                    &d_compact_states,
                    sizeof(std::int64_t) * static_cast<std::size_t>(compact_groups),
                    stream));
                CHECK_CUDA(cudaMemsetAsync(
                    d_compact_states, 0,
                    sizeof(std::int64_t) * static_cast<std::size_t>(compact_groups),
                    stream));
                dt_sparse_value_overflow_accumulate
                    <<<task_blocks, 256, 0, stream>>>(
                        row_tasks, overflow_rows, blocks_per_row,
                        bitmap_words_per_row, hash_overflow_x_,
                        mapped.structure.R_full.d_row_ptr,
                        mapped.structure.R_full.d_col_idx, mapped.d_r_value,
                        mapped.structure.S_full.d_row_ptr,
                        mapped.structure.S_full.d_col_idx, mapped.d_s_value,
                        d_bitmap, d_word_prefix, d_row_offsets,
                        d_compact_states);
                const int materialize_blocks = static_cast<int>(
                    std::min<std::size_t>(
                        (bitmap_word_count + 255) / 256, 65535));
                dt_sparse_value_overflow_materialize
                    <<<materialize_blocks, 256, 0, stream>>>(
                        bitmap_word_count, bitmap_words_per_row,
                        hash_overflow_x_, d_bitmap, d_word_prefix,
                        d_row_offsets, d_compact_states,
                        mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
                        mapped.structure.nz,
                        swap_output, exclude_equal_pairs,
                        output, output_capacity, output_count, output_overflow);
            }
            CHECK_CUDA(cudaGetLastError());
            if (d_compact_states != nullptr) {
                CHECK_CUDA(cudaFreeAsync(d_compact_states, stream));
            }
            if (d_scan_temporary != nullptr) {
                CHECK_CUDA(cudaFreeAsync(d_scan_temporary, stream));
            }
            CHECK_CUDA(cudaFreeAsync(d_bitmap, stream));
            CHECK_CUDA(cudaFreeAsync(d_word_prefix, stream));
            CHECK_CUDA(cudaFreeAsync(d_row_group_counts, stream));
            CHECK_CUDA(cudaFreeAsync(d_row_offsets, stream));
            overflow_event_.stop(stream);
            stats.fallback_tile_tasks = 0;
            stats.overflow_bitmap_words = bitmap_word_count;
            stats.overflow_compact_groups = compact_groups;
            stats.overflow_blocks_per_row = blocks_per_row;
        }
    }

    void collect_prepare_stats(DTSparseValueStats& stats)
    {
        stats.worklist_ms += worklist_event_.elapsed();
    }

    void collect_launch_stats(DTSparseValueStats& stats)
    {
        stats.tiny_ms += tiny_event_.elapsed();
        stats.small_ms += small_event_.elapsed();
        stats.medium_ms += medium_event_.elapsed();
        stats.large_ms += large_event_.elapsed();
        stats.cooperative_ms += cooperative_event_.elapsed();
        stats.overflow_ms += overflow_event_.elapsed();
    }

    void free_async(cudaStream_t stream)
    {
        dt_sparsebmm::destroy_row_worklist(tiny_, stream);
        dt_sparsebmm::destroy_row_worklist(small_, stream);
        dt_sparsebmm::destroy_row_worklist(medium_, stream);
        dt_sparsebmm::destroy_row_worklist(large_, stream);
        if (task_counter_ != nullptr) CHECK_CUDA(cudaFreeAsync(task_counter_, stream));
        if (hash_overflow_count_ != nullptr) {
            CHECK_CUDA(cudaFreeAsync(hash_overflow_count_, stream));
        }
        if (hash_overflow_x_ != nullptr) {
            CHECK_CUDA(cudaFreeAsync(hash_overflow_x_, stream));
        }
        if (cooperative_states_ != nullptr) {
            CHECK_CUDA(cudaFreeAsync(cooperative_states_, stream));
        }
        if (cooperative_presence_ != nullptr) {
            CHECK_CUDA(cudaFreeAsync(cooperative_presence_, stream));
        }
        task_counter_ = nullptr;
        hash_overflow_count_ = nullptr;
        hash_overflow_x_ = nullptr;
        cooperative_states_ = nullptr;
        cooperative_presence_ = nullptr;
        cooperative_presence_words_ = 0;
        prepared_ = false;
    }

private:
    dt_sparsebmm::RowWorklist tiny_;
    dt_sparsebmm::RowWorklist small_;
    dt_sparsebmm::RowWorklist medium_;
    dt_sparsebmm::RowWorklist large_;
    int* task_counter_ = nullptr;
    int* hash_overflow_count_ = nullptr;
    int* hash_overflow_x_ = nullptr;
    std::int64_t* cooperative_states_ = nullptr;
    std::uint32_t* cooperative_presence_ = nullptr;
    int cooperative_presence_words_ = 0;
    DTValueCooperativePlan cooperative_plan_;
    bool prepared_ = false;
    ValuePhaseEvent worklist_event_;
    ValuePhaseEvent tiny_event_;
    ValuePhaseEvent small_event_;
    ValuePhaseEvent medium_event_;
    ValuePhaseEvent large_event_;
    ValuePhaseEvent cooperative_event_;
    ValuePhaseEvent overflow_event_;
};

}  // namespace gjp::join_aggregate
