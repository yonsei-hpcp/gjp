/*
 * MIT License
 *
 * Copyright (c) 2023 Bowen Wu
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <baselines/phj_tr/phj_tr.cuh>

#include <stdexcept>
#include <string>

#ifndef CHECK_CUDA_ERROR
#define CHECK_CUDA_ERROR(x) do { \
  cudaError_t err__ = (x); \
  if (err__ != cudaSuccess) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
    exit(EXIT_FAILURE); \
  } \
} while(0)
#endif

#ifndef CHECK_LAST_CUDA_ERROR
#define CHECK_LAST_CUDA_ERROR() do { \
  cudaError_t err__ = cudaGetLastError(); \
  if (err__ != cudaSuccess) { \
    printf("CUDA kernel error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
    exit(EXIT_FAILURE); \
  } \
} while(0)
#endif

/*
 * PHJ-TR, adapted as standalone functions from src/cuda/operators/join/partition_hash_join.cu and src/cuda/operators/partition/partition.cu of the authors' code.
 * We added join_project_xz, which materializes the (x, z) pairs through the tuple-ID path and reports a ring-buffer overflow or an output larger than its capacity.
 * We also added join_aggregate_value, which carries the packed (x, z) key and the value through the narrow early-materialization path and outputs R.value * S.value per match.
 *
 * Source code: https://github.com/BowenforGit/sigmod25-reprod
 * Reference: Bowen Wu, Dimitrios Koutsoukos, and Gustavo Alonso. 2025. Efficiently Processing Joins and Grouped Aggregations on GPUs.
 *            In Proc. ACM Manag. of Data 3, 1 (SIGMOD '25), https://doi.org/10.1145/3709689
 */

namespace baselines::phj_tr {

__device__ __forceinline__ int get_cuda_tid() { return (int)(blockIdx.x * blockDim.x + threadIdx.x); }
__device__ __forceinline__ int nthreads()     { return (int)(gridDim.x * blockDim.x); }
__host__ __forceinline__ int num_tb(int n, int tb) { return (n + tb - 1) / tb; }

using tid_type  = int32_t;
using size_type = int32_t;

struct partition_hash_join_params {
    int begin_bit = 0;
    int end_bit = 16;
    int join_kernel_tb_size = 512;
    std::size_t join_kernel_smem_bytes = 0;
    size_type n_partitions = 1 << (16 - 0);
    size_type max_build_bucket_size = 1 << 12;
    size_type max_probe_bucket_size = 1 << 13;
    size_type hash_table_size = 1 << 11;
    size_type shuffle_space_size = 1 << 5;

    explicit partition_hash_join_params(std::size_t payload_bytes = sizeof(size_type)) {
        join_kernel_smem_bytes
            = (max_build_bucket_size + 512) *
                (sizeof(int32_t) + payload_bytes + sizeof(int16_t))
            + hash_table_size * sizeof(int32_t)
            + shuffle_space_size * (join_kernel_tb_size / 32) * (sizeof(int32_t) + payload_bytes * 2);
    }
};

template<typename KeyT, typename ValT>
struct shuffle_space {
    ValT* val_S_elem {nullptr};
    ValT* val_R_elem {nullptr};

    __device__ shuffle_space create_warp_shuffle_space(int wid, int shuffle_space_size) {
        shuffle_space warp_shuffle;
        int offset = shuffle_space_size * wid;
        warp_shuffle.val_S_elem = this->val_S_elem + offset;
        warp_shuffle.val_R_elem = this->val_R_elem + offset;
        return warp_shuffle;
    }
};

static void partition_column_pair(
    const int32_t* key_in, const int32_t* val_in,
    int32_t* key_out, int32_t* val_out,
    size_type num_items,
    int begin_bit, int end_bit,
    cudaStream_t stream)
{
    void*  d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(
        nullptr, temp_storage_bytes,
        key_in, key_out,
        val_in, val_out,
        (int)num_items,
        begin_bit, end_bit,
        stream));

    CHECK_CUDA_ERROR(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(
        d_temp_storage, temp_storage_bytes,
        key_in, key_out,
        val_in, val_out,
        (int)num_items,
        begin_bit, end_bit,
        stream));

    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));
}

template<typename T>
struct RadixExtractor {
    int begin_bit;
    int mask;
    __host__ __device__ RadixExtractor(int begin_bit, int end_bit)
        : begin_bit(begin_bit), mask((1 << (end_bit - begin_bit)) - 1) {}
    __host__ __device__ __forceinline__ T operator()(const T &a) const {
        return (a >> begin_bit) & mask;
    }
};

static void compute_partition_offsets(
    const int32_t* partitioned_key_col, size_type num_items,
    size_type* offsets,
    int begin_bit, int end_bit,
    cudaStream_t stream)
{
    const int n_partitions = (1 << (end_bit - begin_bit));

    size_type* d_counts_out_ptr = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_counts_out_ptr, sizeof(size_type) * n_partitions));

    RadixExtractor<int32_t> conversion_op(begin_bit, end_bit);
    cub::TransformInputIterator<int32_t, RadixExtractor<int32_t>, const int32_t*> itr(partitioned_key_col, conversion_op);

    void*  d_temp1 = nullptr;
    size_t temp1 = 0;
    CHECK_CUDA_ERROR(cub::DeviceHistogram::HistogramEven(
        nullptr, temp1,
        itr, d_counts_out_ptr,
        n_partitions + 1,
        0, n_partitions,
        (int)num_items,
        stream));
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp1, temp1));
    CHECK_CUDA_ERROR(cub::DeviceHistogram::HistogramEven(
        d_temp1, temp1,
        itr, d_counts_out_ptr,
        n_partitions + 1,
        0, n_partitions,
        (int)num_items,
        stream));
    CHECK_CUDA_ERROR(cudaFree(d_temp1));

    void*  d_temp2 = nullptr;
    size_t temp2 = 0;
    CHECK_CUDA_ERROR(cub::DeviceScan::InclusiveSum(nullptr, temp2, d_counts_out_ptr, offsets, n_partitions, stream));
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp2, temp2));
    CHECK_CUDA_ERROR(cub::DeviceScan::InclusiveSum(d_temp2, temp2, d_counts_out_ptr, offsets, n_partitions, stream));
    CHECK_CUDA_ERROR(cudaFree(d_temp2));

    CHECK_CUDA_ERROR(cudaFree(d_counts_out_ptr));
}

struct triple_raw_t {
    int32_t*  par_key = nullptr;
    int32_t*  par_val = nullptr;
    size_type* par_offs = nullptr;
};

struct triple_value_raw_t {
    int32_t* par_key = nullptr;
    uint64_t* par_val = nullptr;
    size_type* par_offs = nullptr;
};

__global__ void pack_value_payload(
    const int32_t* __restrict__ group_key, const int32_t* __restrict__ value,
    uint64_t* __restrict__ packed,
    int count)
{
    for (int i = get_cuda_tid(); i < count; i += nthreads()) {
        packed[i] =
            (static_cast<uint64_t>(static_cast<uint32_t>(group_key[i])) << 32) |
            static_cast<uint32_t>(value[i]);
    }
}

static void partition_transform_value(
    const int32_t* key, const int32_t* group_key, const int32_t* value, size_type num_items,
    int begin_bit, int end_bit,
    cudaStream_t stream,
    triple_value_raw_t& out)
{
    uint64_t* packed_in = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&packed_in, sizeof(uint64_t) * (size_t)num_items));
    if (num_items > 0) {
        pack_value_payload<<<num_tb(num_items, 256), 256, 0, stream>>>(group_key, value, packed_in, num_items);
        CHECK_LAST_CUDA_ERROR();
    }

    CHECK_CUDA_ERROR(cudaMalloc(&out.par_key, sizeof(int32_t) * (size_t)num_items));
    CHECK_CUDA_ERROR(cudaMalloc(&out.par_val, sizeof(uint64_t) * (size_t)num_items));
    void* temporary = nullptr;
    size_t temporary_bytes = 0;
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(
        nullptr, temporary_bytes,
        key, out.par_key,
        packed_in, out.par_val,
        num_items, begin_bit, end_bit, stream));
    CHECK_CUDA_ERROR(cudaMalloc(&temporary, temporary_bytes));
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(
        temporary, temporary_bytes,
        key, out.par_key,
        packed_in, out.par_val,
        num_items, begin_bit, end_bit, stream));
    CHECK_CUDA_ERROR(cudaFree(temporary));
    CHECK_CUDA_ERROR(cudaFree(packed_in));

    const int n_partitions = 1 << (end_bit - begin_bit);
    CHECK_CUDA_ERROR(cudaMalloc(&out.par_offs, sizeof(size_type) * (size_t)(n_partitions + 1)));
    compute_partition_offsets(out.par_key, num_items, out.par_offs, begin_bit, end_bit, stream);
}

static void partition_transform(
    const int32_t* key, const int32_t* val, size_type num_items,
    int begin_bit, int end_bit,
    cudaStream_t stream,
    triple_raw_t& out)
{
    CHECK_CUDA_ERROR(cudaMalloc(&out.par_key, sizeof(int32_t) * (size_t)num_items));
    CHECK_CUDA_ERROR(cudaMalloc(&out.par_val, sizeof(int32_t) * (size_t)num_items));

    partition_column_pair(key, val, out.par_key, out.par_val, num_items, begin_bit, end_bit, stream);

    const int n_partitions = (1 << (end_bit - begin_bit));
    CHECK_CUDA_ERROR(cudaMalloc(&out.par_offs, sizeof(size_type) * (size_t)(n_partitions + 1)));

    compute_partition_offsets(out.par_key, num_items, out.par_offs, begin_bit, end_bit, stream);
}

__global__ void generate_work_units(
    const size_type* __restrict__ r_offsets, const size_type* __restrict__ s_offsets,
    uint64_t* __restrict__ r_work, uint64_t* __restrict__ s_work,
    size_type*        total_work, // make sure this is initialized to 0
    const size_type   n_partitions,
    const size_type probe_threshold, const size_type build_threshold,
    unsigned long long* build_limit_violation)
{
    for(int p = get_cuda_tid(); p < n_partitions; p += nthreads()) {
        uint64_t r_start = (p >= 1 ? r_offsets[p-1] : 0);
        uint64_t r_end = r_offsets[p];
        uint64_t s_start = (p >= 1 ? s_offsets[p-1] : 0);
        uint64_t s_end = s_offsets[p];
        auto r_len = r_end - r_start;
        auto s_len = s_end - s_start;

        if (s_len > 0 && r_len > static_cast<uint64_t>(build_threshold)) {
            const unsigned long long violation =
                (static_cast<unsigned long long>(
                    static_cast<uint32_t>(p)) << 32) |
                static_cast<unsigned long long>(
                    static_cast<uint32_t>(r_len));
            atomicCAS(build_limit_violation, ~0ull, violation);
            continue;
        }

        auto n_units = (s_len + probe_threshold - 1) / probe_threshold;
        auto pos = atomicAdd(total_work, (size_type)n_units);

        #pragma unroll
        for(int i = 0; i < (int)n_units;
            i++, pos++, s_len -= probe_threshold,
            s_start += probe_threshold) {
            r_work[pos] = (r_start << 32) + r_len;
            s_work[pos] = (s_start << 32) + min(s_len, static_cast<uint64_t>(probe_threshold));
        }
    }
}

struct work_units_raw_t {
    uint64_t* left_work = nullptr;
    uint64_t* right_work = nullptr;
    size_type* total_work = nullptr;
};

static void create_work_units(
    const size_type* left_offs, const size_type* right_offs,
    partition_hash_join_params const& params,
    cudaStream_t stream,
    work_units_raw_t& out)
{
    auto n_partitions = params.n_partitions;

    CHECK_CUDA_ERROR(cudaMalloc(&out.left_work,  sizeof(uint64_t) * (size_t)n_partitions * 2));
    CHECK_CUDA_ERROR(cudaMalloc(&out.right_work, sizeof(uint64_t) * (size_t)n_partitions * 2));
    CHECK_CUDA_ERROR(cudaMalloc(&out.total_work, sizeof(size_type)));
    unsigned long long* d_build_limit_violation = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_build_limit_violation, sizeof(unsigned long long)));

    CHECK_CUDA_ERROR(cudaMemsetAsync(out.total_work, 0, sizeof(size_type), stream));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_build_limit_violation, 0xff, sizeof(unsigned long long), stream));

    generate_work_units<<<num_tb(n_partitions,512),512, 0, stream>>>(
        left_offs, right_offs,
        out.left_work, out.right_work,
        out.total_work,
        n_partitions,
        params.max_probe_bucket_size, params.max_build_bucket_size,
        d_build_limit_violation);
    CHECK_LAST_CUDA_ERROR();

    unsigned long long build_limit_violation = ~0ull;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        &build_limit_violation, d_build_limit_violation,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost,
        stream));

    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_CUDA_ERROR(cudaFree(d_build_limit_violation));

    if (build_limit_violation != ~0ull) {
        const uint32_t partition = static_cast<uint32_t>(build_limit_violation >> 32);
        const uint32_t build_size = static_cast<uint32_t>(build_limit_violation);
        CHECK_CUDA_ERROR(cudaFree(out.left_work));
        CHECK_CUDA_ERROR(cudaFree(out.right_work));
        CHECK_CUDA_ERROR(cudaFree(out.total_work));
        out.left_work = nullptr;
        out.right_work = nullptr;
        out.total_work = nullptr;
        throw std::runtime_error(
            "PHJ-TR build partition exceeds the original shared-memory "
            "limit: partition=" + std::to_string(partition) +
            ", size=" + std::to_string(build_size) +
            ", limit=" +
            std::to_string(params.max_build_bucket_size) +
            ". Kernel launch was aborted to prevent shared-memory "
            "corruption and a non-terminating hash-chain probe.");
    }
}

template<typename KeyT, typename ValT, typename ValIt = thrust::counting_iterator<ValT>>
__global__ void join_copartitions_arr(
    const KeyT* R, ValIt Pr,
    const KeyT* S, ValIt Ps,
    const uint64_t*  R_offsets, // offsets of partitions in R (inclusive prefix sum)
    const uint64_t*  S_offsets, // offsets of partitions in S (inclusive prefix sum)
    const int*  n_work_units, // number of work units
    partition_hash_join_params params,
    unsigned long long* results,
    ValT* r_output, ValT* s_output,
    unsigned long long circular_buffer_size,
    uint32_t*   overflow_flag)
{
    constexpr int VT = 4;

    const int hash_table_size = params.hash_table_size;
    const int log_parts = params.end_bit - params.begin_bit; // number of partitions in log2
    const auto max_build_bucket_size = params.max_build_bucket_size;
    const int shuffle_space_size = params.shuffle_space_size;
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int pwidth = gridDim.x;
    const int buckets_cnt = *n_work_units;
    const int lid = tid % 32;
    const int wid = tid / 32;
    const int nwarps = blockDim.x/32;
    const int threadmask = (lid < 31)? ~((1 << (lid+1)) - 1) : 0;

    extern __shared__ int16_t temp[];

    KeyT* elem = (KeyT*)temp;
    ValT* payload = (ValT*)&elem[max_build_bucket_size+512];
    int16_t* next = (int16_t*)&payload[max_build_bucket_size+512];
    int32_t* head = (int32_t*)&next[max_build_bucket_size+512];

    shuffle_space<KeyT, ValT> block_shuffle;
    block_shuffle.val_S_elem = (ValT*)&head[hash_table_size];
    block_shuffle.val_R_elem = (ValT*)&block_shuffle.val_S_elem[shuffle_space_size*nwarps];

    auto warp_shuffle = block_shuffle.create_warp_shuffle_space(wid, shuffle_space_size);

    int shuffle_ptr = 0;
    unsigned long long ptr = 0;

    // one thread block per partition
    // Always let R be the build table, S be the probe table
    for(uint32_t bucket_r = block; bucket_r < (uint32_t)buckets_cnt; bucket_r += pwidth) {
        auto start = (R_offsets[bucket_r] >> 32);
        auto len_R = R_offsets[bucket_r] & 0xFFFFFFFF;

        for (int i = tid; i < hash_table_size; i += blockDim.x)
            head[i] = -1;
        __syncthreads();

        for(int base_r = 0; base_r < (int)len_R; base_r += VT*blockDim.x) {
            KeyT data_R[VT];
            ValT data_Pr[VT];

            #pragma unroll
            for(int i = 0; i < VT; i++) {
                data_R[i] = R[start + base_r + VT*threadIdx.x + i];
                data_Pr[i] = Pr[start + base_r + VT*threadIdx.x + i];
            }

            int l_cnt_R = (int)len_R - base_r - VT * threadIdx.x;

            #pragma unroll
            for (int k = 0; k < VT; k++) {
                if (k < l_cnt_R) {
                    auto val = data_R[k];
                    elem[base_r + k*blockDim.x + tid] = val;
                    payload[base_r + k*blockDim.x + tid] = data_Pr[k];
                    int hval = (val >> log_parts) & (hash_table_size - 1);

                    int32_t last = atomicExch(&head[hval], base_r + k*blockDim.x + tid);
                    next[base_r + k*blockDim.x + tid] = last;
                }
            }
        }
        __syncthreads();

        // probe
        start = (S_offsets[bucket_r] >> 32);
        auto len_S = S_offsets[bucket_r] & 0xFFFFFFFF;
        for(int offset_s = 0; offset_s < (int)len_S; offset_s += VT*blockDim.x) {
            KeyT data_S[VT];
            ValT data_Ps[VT];

            #pragma unroll
            for(int i = 0; i < VT; i++) {
                data_S[i] = S[start + offset_s + VT*threadIdx.x + i];
                data_Ps[i] = Ps[start + offset_s + VT*threadIdx.x + i];
            }

            int l_cnt_S = (int)len_S - offset_s - VT * threadIdx.x;

            #pragma unroll
            for (int k = 0; k < VT; k++) {
                auto val = data_S[k];
                auto pval = data_Ps[k];
                int32_t hval =  (val >> log_parts) & (hash_table_size - 1);
                ValT pay;

                int32_t pos = (k < l_cnt_S)? head[hval] : -1;

                /*check at warp level whether someone is still following chain => this way we can shuffle without risk*/
                int pred = (pos >= 0);

                while (__any_sync(__activemask(), pred)) {
                    int wr_intention = 0;

                    /*we have a match, fetch the data to be written*/
                    if (pred) {
                        if(elem[pos] == val) {
                            pay = payload[pos];
                            wr_intention = 1;
                        }

                        pos = next[pos];
                        pred = (pos >= 0);
                    }

                    /*find out who had a match in this execution step*/
                    int mask = __ballot_sync(__activemask(), wr_intention);

                    /*our software managed buffer will overflow, flush it*/
                    int wr_offset = shuffle_ptr +  __popc(mask & threadmask);
                    shuffle_ptr = shuffle_ptr + __popc(mask);

                    /*while it overflows, flush
                    we flush 16 keys and then the 16 corresponding payloads consecutively, of course other formats might be friendlier*/
                    while (shuffle_ptr >= shuffle_space_size) {
                        if (wr_intention && (wr_offset < shuffle_space_size)) {
                            warp_shuffle.val_R_elem[wr_offset] = pay;
                            warp_shuffle.val_S_elem[wr_offset] = pval;
                            wr_intention = 0;
                        }

                        if (lid == 0) {
                            ptr = atomicAdd(results, (unsigned long long)shuffle_space_size);
                        }

                        ptr = __shfl_sync(__activemask(), ptr, 0);

                        auto w_pos = ptr + lid;

                        if (lid == 0) {
                            if (ptr + (unsigned long long)shuffle_space_size > circular_buffer_size) {
                                atomicExch(overflow_flag, 1u);
                            }
                        }

                        if(lid < shuffle_space_size && ptr + (unsigned long long)lid < circular_buffer_size) {
                            r_output[w_pos] = warp_shuffle.val_R_elem[lid];
                            s_output[w_pos] = warp_shuffle.val_S_elem[lid];
                        }

                        wr_offset -= shuffle_space_size;
                        shuffle_ptr -= shuffle_space_size;
                    }

                    /*now the fit, write them in buffer*/
                    if (wr_intention && (wr_offset >= 0)) {
                        warp_shuffle.val_R_elem[wr_offset] = pay; // R
                        warp_shuffle.val_S_elem[wr_offset] = pval; // S
                        wr_intention = 0;
                    }
                }
            }
        }

        if(bucket_r + pwidth >= (uint32_t)buckets_cnt) break;
        __syncthreads();
    }

    if (lid == 0) {
        ptr = atomicAdd(results, (unsigned long long)shuffle_ptr);
        if (ptr + (unsigned long long)shuffle_ptr > circular_buffer_size) {
            atomicExch(overflow_flag, 1u);
        }
    }

    ptr = __shfl_sync(__activemask(), ptr, 0);

    if (lid < shuffle_ptr && ptr + (unsigned long long)lid < circular_buffer_size) {
        auto w_pos = ptr + lid;
        if(lid < shuffle_space_size) {
            r_output[w_pos] = warp_shuffle.val_R_elem[lid];
            s_output[w_pos] = warp_shuffle.val_S_elem[lid];
        }
    }
}

__global__ void gather_i32(const int32_t* __restrict__ in,
                          const tid_type* __restrict__ map,
                          int32_t* __restrict__ out,
                          size_t n)
{
    for (int i = get_cuda_tid(); i < n; i += nthreads()) {
        out[i] = in[ map[i] ];
    }
}

__global__ void materialize_narrow_value_contribution(
    std::uint64_t* __restrict__ left_payload_and_group_key,
    std::uint64_t* __restrict__ right_payload_and_contribution,
    std::size_t count,
    bool swap_group_keys)
{
    for (std::size_t i = static_cast<std::size_t>(get_cuda_tid());
         i < count;
         i += static_cast<std::size_t>(nthreads())) {
        const std::uint64_t left = left_payload_and_group_key[i];
        const std::uint64_t right = right_payload_and_contribution[i];
        const std::int32_t left_group = static_cast<std::int32_t>(static_cast<std::uint32_t>(left >> 32));
        const std::int32_t right_group = static_cast<std::int32_t>(static_cast<std::uint32_t>(right >> 32));
        const std::int32_t rv = static_cast<std::int32_t>(static_cast<std::uint32_t>(left));
        const std::int32_t sv = static_cast<std::int32_t>(static_cast<std::uint32_t>(right));
        const std::int64_t contribution = static_cast<std::int64_t>(rv) * sv;
        const std::uint32_t x = static_cast<std::uint32_t>(swap_group_keys ? right_group : left_group);
        const std::uint32_t z = static_cast<std::uint32_t>(swap_group_keys ? left_group : right_group);
        left_payload_and_group_key[i] = (static_cast<std::uint64_t>(x) << 32) | z;
        reinterpret_cast<std::int64_t*>(right_payload_and_contribution)[i] = contribution;
    }
}

JoinResult join_project_xz(
    const int32_t* d_Ry, const int32_t* d_Rx, int R_size,
    const int32_t* d_Sy, const int32_t* d_Sz, int S_size,
    int32_t* d_out_x, int32_t* d_out_z, size_t out_capacity,
    cudaStream_t stream,
    bool measure_output_count_d2h)
{
    if (R_size <= 0 || S_size <= 0) return JoinResult{};

    partition_hash_join_params params;

    triple_raw_t par_left;
    triple_raw_t par_right;

    partition_transform(d_Ry, d_Rx, (size_type)R_size, params.begin_bit, params.end_bit, stream, par_left);
    partition_transform(d_Sy, d_Sz, (size_type)S_size, params.begin_bit, params.end_bit, stream, par_right);

    work_units_raw_t work;
    create_work_units(par_left.par_offs, par_right.par_offs, params, stream, work);

    size_t* d_n_matches = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_n_matches, sizeof(size_t)));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_n_matches, 0, sizeof(size_t), stream));

    tid_type* left_tid = nullptr;
    tid_type* right_tid = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&left_tid,  sizeof(tid_type) * (size_t)out_capacity));
    CHECK_CUDA_ERROR(cudaMalloc(&right_tid, sizeof(tid_type) * (size_t)out_capacity));

    auto join_fn = join_copartitions_arr<int32_t, tid_type>;
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(join_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          (int)params.join_kernel_smem_bytes));

    thrust::counting_iterator<tid_type> left_itr(0);
    thrust::counting_iterator<tid_type> right_itr(0);

    uint32_t* d_overflow_flag = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc((void**) &d_overflow_flag, sizeof(uint32_t)));
    CHECK_CUDA_ERROR(cudaMemset(d_overflow_flag, 0, sizeof(uint32_t)));

    join_fn<<<params.n_partitions, params.join_kernel_tb_size, params.join_kernel_smem_bytes, stream>>>(
        par_left.par_key, left_itr,
        par_right.par_key, right_itr,
        work.left_work, work.right_work,
        work.total_work,
        params,
        (unsigned long long*) d_n_matches,
        left_tid, right_tid,
        out_capacity,
        d_overflow_flag);
    CHECK_LAST_CUDA_ERROR();

    size_t h_n_matches = 0;
    uint32_t h_overflow_flag = 0;
    float output_count_d2h_ms = 0.0f;
    if (measure_output_count_d2h) {
        cudaEvent_t count_copy_start = nullptr;
        cudaEvent_t count_copy_stop = nullptr;
        CHECK_CUDA_ERROR(cudaEventCreate(&count_copy_start));
        CHECK_CUDA_ERROR(cudaEventCreate(&count_copy_stop));
        CHECK_CUDA_ERROR(cudaEventRecord(count_copy_start, stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(&h_n_matches, d_n_matches, sizeof(size_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(
            &h_overflow_flag, d_overflow_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaEventRecord(count_copy_stop, stream));
        CHECK_CUDA_ERROR(cudaEventSynchronize(count_copy_stop));
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&output_count_d2h_ms, count_copy_start, count_copy_stop));
        CHECK_CUDA_ERROR(cudaEventDestroy(count_copy_start));
        CHECK_CUDA_ERROR(cudaEventDestroy(count_copy_stop));
    } else {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(&h_n_matches, d_n_matches, sizeof(size_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(
            &h_overflow_flag, d_overflow_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    }
    CHECK_CUDA_ERROR(cudaFree(d_overflow_flag));

    if (h_overflow_flag || h_n_matches > out_capacity) {
        cudaFree(d_n_matches);
        cudaFree(left_tid);
        cudaFree(right_tid);

        cudaFree(work.left_work);
        cudaFree(work.right_work);
        cudaFree(work.total_work);

        cudaFree(par_left.par_key);
        cudaFree(par_left.par_val);
        cudaFree(par_left.par_offs);

        cudaFree(par_right.par_key);
        cudaFree(par_right.par_val);
        cudaFree(par_right.par_offs);

        return JoinResult{h_n_matches, 1u, output_count_d2h_ms};
    }

    int tb = 256;
    size_t gb = num_tb(h_n_matches, tb);
    if (gb > 0) {
        gather_i32<<<gb, tb, 0, stream>>>(par_left.par_val, left_tid, d_out_x, h_n_matches);
        gather_i32<<<gb, tb, 0, stream>>>(par_right.par_val, right_tid, d_out_z, h_n_matches);
        CHECK_LAST_CUDA_ERROR();
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    }

    cudaFree(d_n_matches);
    cudaFree(left_tid);
    cudaFree(right_tid);

    cudaFree(work.left_work);
    cudaFree(work.right_work);
    cudaFree(work.total_work);

    cudaFree(par_left.par_key);
    cudaFree(par_left.par_val);
    cudaFree(par_left.par_offs);

    cudaFree(par_right.par_key);
    cudaFree(par_right.par_val);
    cudaFree(par_right.par_offs);

    return JoinResult{h_n_matches, h_overflow_flag, output_count_d2h_ms};
}

JoinResult join_aggregate_value(
    const int32_t* d_Ry, const int32_t* d_Rx, const int32_t* d_Rvalue, int R_size,
    const int32_t* d_Sy, const int32_t* d_Sz, const int32_t* d_Svalue, int S_size,
    std::uint64_t* d_out_group_key, int64_t* d_out_contribution, size_t out_capacity,
    bool swap_group_keys,
    cudaStream_t stream)
{
    partition_hash_join_params params(sizeof(std::uint64_t));
    triple_value_raw_t par_left;
    triple_value_raw_t par_right;
    partition_transform_value(
        d_Ry, d_Rx, d_Rvalue, (size_type)R_size,
        params.begin_bit, params.end_bit, stream, par_left);
    partition_transform_value(
        d_Sy, d_Sz, d_Svalue, (size_type)S_size,
        params.begin_bit, params.end_bit, stream, par_right);

    work_units_raw_t work;
    create_work_units(par_left.par_offs, par_right.par_offs, params, stream, work);

    size_t* d_n_matches = nullptr;
    uint32_t* d_overflow_flag = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_n_matches, sizeof(size_t)));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_n_matches, 0, sizeof(size_t), stream));
    CHECK_CUDA_ERROR(cudaMalloc(&d_overflow_flag, sizeof(uint32_t)));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_overflow_flag, 0, sizeof(uint32_t), stream));

    auto join_fn = join_copartitions_arr<int32_t, std::uint64_t, const std::uint64_t*>;
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        join_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)params.join_kernel_smem_bytes));
    join_fn<<<
        params.n_partitions,
        params.join_kernel_tb_size,
        params.join_kernel_smem_bytes,
        stream>>>(
            par_left.par_key, par_left.par_val,
            par_right.par_key, par_right.par_val,
            work.left_work, work.right_work,
            work.total_work, params,
            reinterpret_cast<unsigned long long*>(d_n_matches),
            d_out_group_key,
            reinterpret_cast<std::uint64_t*>(d_out_contribution),
            out_capacity, d_overflow_flag);
    CHECK_LAST_CUDA_ERROR();

    size_t h_n_matches = 0;
    uint32_t h_overflow_flag = 0;
    float output_count_d2h_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_CUDA_ERROR(cudaEventRecord(start, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&h_n_matches, d_n_matches, sizeof(size_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        &h_overflow_flag, d_overflow_flag, sizeof(uint32_t),
        cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR(cudaEventRecord(stop, stream));
    CHECK_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&output_count_d2h_ms, start, stop));
    CHECK_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_CUDA_ERROR(cudaEventDestroy(stop));

    if (!h_overflow_flag && h_n_matches <= out_capacity && h_n_matches > 0) {
        const int block = 256;
        const int grid = num_tb((int)h_n_matches, block);
        materialize_narrow_value_contribution<<<grid, block, 0, stream>>>(
            d_out_group_key, reinterpret_cast<std::uint64_t*>(d_out_contribution),
            h_n_matches, swap_group_keys);
        CHECK_LAST_CUDA_ERROR();
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    }

    cudaFree(d_n_matches);
    cudaFree(d_overflow_flag);
    cudaFree(work.left_work);
    cudaFree(work.right_work);
    cudaFree(work.total_work);
    cudaFree(par_left.par_key);
    cudaFree(par_left.par_val);
    cudaFree(par_left.par_offs);
    cudaFree(par_right.par_key);
    cudaFree(par_right.par_val);
    cudaFree(par_right.par_offs);

    return JoinResult{
        h_n_matches,
        static_cast<uint32_t>(h_overflow_flag || h_n_matches > out_capacity),
        output_count_d2h_ms};
}

}  // namespace baselines::phj_tr
