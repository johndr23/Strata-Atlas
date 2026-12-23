#pragma once

// Included inside ncx::dsapp, after the common exact emit and scan kernels.
#if !defined(STRATA_USE_HIP)
template <int Bits, int Shift>
__global__ void __launch_bounds__(256, 4) k_atlas_radix_parts(
    const float* scores, int stride, int pos, int width, const uint2* cutoff, uint32_t* partial) {
    constexpr int bins = 1 << Bits;
    const int row = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const int begin = part * width, end = min(begin + width, pos + row + 1);
    const float* values = scores + (size_t)row * stride;
    const uint32_t prefix = Shift + Bits < 32 ? cutoff[row].x : 0;
    __shared__ uint32_t histogram[bins];
    for (int i = tid; i < bins; i += 256) histogram[i] = 0;
    __syncthreads();

    auto count = [&](float score) {
        const uint32_t key = ord_u32(score);
        if constexpr (Shift + Bits == 32)
            count_bin<true>(histogram, (key >> Shift) & (bins - 1));
        else if ((key >> (Shift + Bits)) == (prefix >> (Shift + Bits)))
            atomicAdd(histogram + ((key >> Shift) & (bins - 1)), 1u);
    };
    if (((uintptr_t)values & 15u) == 0) {
        const int vector_end = end & ~3;
        for (int i = begin + 4 * tid; i < vector_end; i += 1024) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(values + i));
            count(v.x); count(v.y); count(v.z); count(v.w);
        }
        for (int i = max(begin, vector_end) + tid; i < end; i += 256) count(__ldg(values + i));
    } else {
        for (int i = begin + tid; i < end; i += 256) count(__ldg(values + i));
    }
    __syncthreads();
    uint32_t* out = partial + ((size_t)row * gridDim.y + part) * bins;
    for (int i = tid; i < bins; i += 256) out[i] = histogram[i];
}

template <int Bits, int Shift>
__global__ void __launch_bounds__(256) k_atlas_radix_select(
    int top, int parts, const uint32_t* partial, uint2* cutoff) {
    constexpr int bins = 1 << Bits;
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint2 prefix = Shift + Bits < 32 ? cutoff[row] : make_uint2(0, top);
    __shared__ uint32_t histogram[bins], groups[256], digit, remain, count;
    for (int i = tid; i < bins; i += 256) {
        uint32_t sum = 0;
        for (int part = 0; part < parts; ++part) sum += partial[((size_t)row * parts + part) * bins + i];
        histogram[i] = sum;
    }
    __syncthreads();
    find_bin_desc<bins>(histogram, groups, tid, prefix.y, digit, remain, count);
    if (tid == 0) cutoff[row] = make_uint2(prefix.x | (digit << Shift), remain);
}

static bool launch_atlas_small_topk(const float* scores, int stride, int32_t* out,
                                    int pos, int rows, int top, int part_limit,
                                    uint32_t* scratch, size_t words, cudaStream_t stream, bool wide = false) {
    if (!scratch || rows < 1 || pos < 32768 || pos < top) return false;
    if (wide ? (rows < 9 || rows > 64) : (rows > 8)) return false;
    const int min_parts = wide ? 2 : 4;
    int parts = wide ? (rows <= 16 ? 8 : rows <= 32 ? 4 : 2)
                     : (pos < 65536 ? 8 : pos < 131072 ? 16 : 32);
    if (part_limit > 1) parts = std::min(parts, part_limit);
    while (parts >= min_parts && (size_t)rows * (parts * 2048 + 2 * (1 + parts)) > words) parts >>= 1;
    if (parts < min_parts) return false;
    const int width = ((stride + parts * 1024 - 1) / (parts * 1024)) * 1024;
    const dim3 grid(rows, parts);
    uint2* cutoff = reinterpret_cast<uint2*>(scratch + (size_t)rows * parts * 2048);
    uint2* counts = cutoff + rows;
    k_atlas_radix_parts<11, 21><<<grid,256,0,stream>>>(scores, stride, pos, width, cutoff, scratch);
    k_atlas_radix_select<11, 21><<<rows,256,0,stream>>>(top, parts, scratch, cutoff);
    k_atlas_radix_parts<11, 10><<<grid,256,0,stream>>>(scores, stride, pos, width, cutoff, scratch);
    k_atlas_radix_select<11, 10><<<rows,256,0,stream>>>(top, parts, scratch, cutoff);
    k_atlas_radix_parts<10, 0><<<grid,256,0,stream>>>(scores, stride, pos, width, cutoff, scratch);
    k_atlas_radix_select<10, 0><<<rows,256,0,stream>>>(top, parts, scratch, cutoff);
    k_topk_count_stripes<<<grid,256,0,stream>>>(scores, stride, pos, width, cutoff, counts);
    k_topk_emit_stripes<<<grid,256,0,stream>>>(scores, stride, pos, width, top, cutoff, counts, out);
    return true;
}
#endif
