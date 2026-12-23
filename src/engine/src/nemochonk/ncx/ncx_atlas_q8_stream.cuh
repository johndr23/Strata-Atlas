#pragma once

// Included inside sm86q after the reference DP4A kernel.
// The same lane owns the same terms and executes the original FP32 FMA and shuffles.
template <int K, int Rows, bool Stage, typename Out, bool Pipeline=false, bool Mapped=false>
__global__ void __launch_bounds__(128, 4) k_atlas_q8_stream(
    const int8_t* __restrict__ q, const float* __restrict__ scales,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
    const float* __restrict__ xsc, int M, int N, Out* __restrict__ output, const int* row_map) {
    static_assert(K % 512 == 0);
    extern __shared__ __align__(16) unsigned char staging[];
    const int tid = threadIdx.x, lane = tid & 31;
    const int row = blockIdx.x * 4 + (tid >> 5);
    ncpdl::trigger();
    ncpdl::wait();
    if constexpr (Stage) {
        uint4* shared_high = reinterpret_cast<uint4*>(staging);
        uint4* shared_low = shared_high + Rows * K / 16;
        for (int i = tid; i < M * K / 16; i += 128) {
            shared_high[i] = reinterpret_cast<const uint4*>(xh)[i];
            shared_low[i] = reinterpret_cast<const uint4*>(xl)[i];
        }
        __syncthreads();
        xh = reinterpret_cast<const int8_t*>(shared_high);
        xl = reinterpret_cast<const int8_t*>(shared_low);
    }
    if (row >= N) return;
    float acc[Rows] = {};
    const int weight_row = Mapped ? row_map[row] : row;
    const int8_t* qr = q + (size_t)weight_row * K;
    const float* sr = scales + (size_t)weight_row * (K / 64);
    // Keep only one weight vector per lane live across the activation rows.
    uint4 ahead;
    if constexpr (Pipeline) ahead=ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr+lane*16));
    #pragma unroll 1
    for (int offset = lane * 16; offset < K; offset += 512) {
        uint4 w;
        if constexpr (Pipeline) {
            w=ahead;
            if (offset+512<K) ahead=ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr+offset+512));
        } else w=ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr+offset));
        const float scale = sr[offset / 64];
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            if (m >= M) continue;
            const size_t at = (size_t)m * K + offset;
            const uint4 hi = *reinterpret_cast<const uint4*>(xh + at);
            const uint4 lo = *reinterpret_cast<const uint4*>(xl + at);
            int h = __dp4a((int)w.x, (int)hi.x, 0x4B400000);
            h = __dp4a((int)w.y, (int)hi.y, h);
            h = __dp4a((int)w.z, (int)hi.z, h);
            h = __dp4a((int)w.w, (int)hi.w, h);
            int l = __dp4a((int)w.x, (int)lo.x, 0x4B400000);
            l = __dp4a((int)w.y, (int)lo.y, l);
            l = __dp4a((int)w.z, (int)lo.z, l);
            l = __dp4a((int)w.w, (int)lo.w, l);
            const float value = fmaf(__uint_as_float((uint32_t)h) - 12582912.f, 256.f,
                                     __uint_as_float((uint32_t)l) - 12582912.f);
            acc[m] = fmaf(scale * xsc[m * (K / 128) + offset / 128], value, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) output[(size_t)m * N + row] = cvt_out<Out>(a);
    }
}

template <int K, int Rows, typename Out>
static void atlas_q8_launch(bool stage, const int8_t* q, const float* sc, const int8_t* xh,
                            const int8_t* xl, const float* xsc, int M, int N, Out* y, cudaStream_t st) {
    const dim3 grid((N + 3) / 4);
    static const bool pipeline=[] {
        const char* v=std::getenv("ATLAS_Q8_PIPELINE"); return v && std::strcmp(v,"1")==0;
    }();
    if (pipeline && !stage)
        ncpdl::launch(k_atlas_q8_stream<K,Rows,false,Out,true>,grid,dim3(128),0,st,q,sc,xh,xl,xsc,M,N,y,(const int*)nullptr);
    else if (stage && Rows <= 4)
        ncpdl::launch(k_atlas_q8_stream<K,Rows,true,Out>, grid, dim3(128), 2 * K * Rows, st, q, sc, xh, xl, xsc, M, N, y,(const int*)nullptr);
    else
        ncpdl::launch(k_atlas_q8_stream<K,Rows,false,Out>, grid, dim3(128), 0, st, q, sc, xh, xl, xsc, M, N, y,(const int*)nullptr);
}
