// A cold prefill writes each index-cache interval once. Decode and warm resumes
// use the original primary index cache and never depend on this replica.
class AtlasDsaPeer {
public:
    AtlasDsaPeer(int device, int context, int max_batch, int tile, int layers)
        : gpu(device), ctx(context), elems((size_t)tile * context), words(2052 + (size_t)context),
          key_bytes((size_t)layers * ctx * IDX_HD * sizeof(bf16)) {
        CK(cudaSetDevice(0));
        CK(cudaEventCreateWithFlags(&input, cudaEventDisableTiming));
        CK(cudaSetDevice(gpu));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&output, cudaEventDisableTiming));
        CK(cudaMalloc(&keys, key_bytes));
        CK(cudaMalloc(&q, (size_t)max_batch * IDX_HEADS * IDX_HD * sizeof(bf16)));
        CK(cudaMalloc(&w, (size_t)max_batch * IDX_HEADS * sizeof(bf16)));
        CK(cudaMalloc(&scores, elems * sizeof(float)));
        CK(cudaMalloc(&work, words * sizeof(uint32_t)));
        CK(cudaMalloc(&out, (size_t)max_batch * DSA_TOPK * sizeof(int32_t)));
        CK(cudaSetDevice(0));
        const size_t reserved = ((size_t)layers * ctx * IDX_HD + (size_t)max_batch * IDX_HEADS * (IDX_HD + 1)) * sizeof(bf16)
            + elems * sizeof(float) + words * sizeof(uint32_t) + (size_t)max_batch * DSA_TOPK * sizeof(int32_t);
        std::fprintf(stderr, "[atlas-dsa-peer] %d layers, device %d, cold prefill scratch+replica %.2f MiB\n",
                     layers, gpu, reserved / 1048576.0);
    }
    AtlasDsaPeer(const AtlasDsaPeer&) = delete;
    AtlasDsaPeer& operator=(const AtlasDsaPeer&) = delete;
    ~AtlasDsaPeer() {
        (void)cudaSetDevice(gpu);
        (void)cudaStreamSynchronize(stream);
        cudaFree(keys); cudaFree(q); cudaFree(w); cudaFree(scores); cudaFree(work); cudaFree(out);
        cudaEventDestroy(output); cudaStreamDestroy(stream);
        (void)cudaSetDevice(0);
        cudaEventDestroy(input);
    }
    bf16* layer_keys(int layer) const { return keys + (size_t)layer * ctx * IDX_HD; }

    void begin(cudaStream_t primary, int layer, int pos, int rows, const bf16* key_rows,
               const bf16* all_q, const bf16* all_w, int local_rows) {
        ++uses;
        mirrored_rows+=rows;
        max_extent=std::max(max_extent,pos+rows);
        CK(cudaEventRecord(input, primary));
        CK(cudaSetDevice(gpu));
        CK(cudaStreamWaitEvent(stream, input, 0));
        CK(cudaMemcpyPeerAsync(layer_keys(layer) + (size_t)pos * IDX_HD, gpu, key_rows, 0,
                               (size_t)rows * IDX_HD * sizeof(bf16), stream));
        if (local_rows < rows) {
            const size_t tail = (size_t)(rows - local_rows);
            CK(cudaMemcpyPeerAsync(q, gpu, all_q + (size_t)local_rows * IDX_HEADS * IDX_HD, 0,
                                   tail * IDX_HEADS * IDX_HD * sizeof(bf16), stream));
            CK(cudaMemcpyPeerAsync(w, gpu, all_w + (size_t)local_rows * IDX_HEADS, 0,
                                   tail * IDX_HEADS * sizeof(bf16), stream));
        }
    }
    void submit(int32_t* primary_output, int rows) {
        if (rows > 0) {
            index_rows+=rows;
            CK(cudaMemcpyPeerAsync(primary_output, 0, out, gpu,
                                   (size_t)rows * DSA_TOPK * sizeof(int32_t), stream));
        }
        CK(cudaEventRecord(output, stream));
        CK(cudaSetDevice(0));
    }
    void join(cudaStream_t primary) { CK(cudaStreamWaitEvent(primary, output, 0)); }

    void report() const {
        if (uses) std::fprintf(stderr,"[atlas12-dsa] submits=%llu mirrored_rows=%llu index_rows=%llu max_extent=%d\n",
                               (unsigned long long)uses,(unsigned long long)mirrored_rows,
                               (unsigned long long)index_rows,max_extent);
    }

    const int gpu, ctx;
    const size_t elems, words, key_bytes;
    cudaStream_t stream = nullptr;
    cudaEvent_t input = nullptr, output = nullptr;
    bf16 *keys = nullptr, *q = nullptr, *w = nullptr;
    float* scores = nullptr;
    uint32_t* work = nullptr;
    int32_t* out = nullptr;
private:
    uint64_t uses=0, mirrored_rows=0, index_rows=0;
    int max_extent=0;
};
