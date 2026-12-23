// Greedy head scoring can run concurrently over disjoint vocabulary ranges.
// The lead keeps its original head for sampling, SOLO, and the draft proxy.
class AtlasHeadPeer {
public:
    AtlasHeadPeer(int peer, int min_rows, const QLin& w)
        : gpu(peer), threshold(min_rows), primary_size(w.N / 2), peer_size(w.N - primary_size), fwht(w.fwht) {
        CK(cudaSetDevice(0));
        CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CK(cudaMalloc(&returned_id, rows_max * sizeof(*returned_id)));
        CK(cudaMalloc(&returned_value, rows_max * sizeof(*returned_value)));

        CK(cudaSetDevice(gpu));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming));
        const size_t weights = (size_t)peer_size * width;
        const size_t scales = weights / 64;
        CK(cudaMalloc(&q, weights));
        CK(cudaMalloc(&sc, scales * sizeof(*sc)));
        CK(cudaMalloc(&input, window * sizeof(*input)));
        CK(cudaMalloc(&logits, (size_t)rows_max * peer_size * sizeof(*logits)));
        CK(cudaMalloc(&hi, window));
        CK(cudaMalloc(&lo, window));
        CK(cudaMalloc(&scale, window / 128 * sizeof(*scale)));
        CK(cudaMalloc(&indices, 64 * sizeof(*indices)));
        CK(cudaMalloc(&values, 64 * sizeof(*values)));
        CK(cudaMemcpyPeerAsync(q, gpu, w.q + (size_t)primary_size * width, 0, weights, stream));
        CK(cudaMemcpyPeerAsync(sc, gpu, w.sc + (size_t)primary_size * (width / 64), 0, scales * sizeof(*sc), stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaSetDevice(0));
        std::fprintf(stderr, "[atlas04-head] peer vocab %d of %d, weights and scales %.2f MiB\n",
                     peer_size, w.N, (weights + scales * sizeof(*sc)) / 1048576.0);
    }
    AtlasHeadPeer(const AtlasHeadPeer&) = delete;
    AtlasHeadPeer& operator=(const AtlasHeadPeer&) = delete;

    ~AtlasHeadPeer() {
        (void)cudaSetDevice(gpu);
        (void)cudaStreamSynchronize(stream);
        cudaFree(q); cudaFree(sc); cudaFree(input); cudaFree(logits);
        cudaFree(hi); cudaFree(lo); cudaFree(scale); cudaFree(indices); cudaFree(values);
        cudaEventDestroy(joined); cudaStreamDestroy(stream);
        (void)cudaSetDevice(0);
        cudaFree(returned_id); cudaFree(returned_value); cudaEventDestroy(ready);
    }
    void start(cudaStream_t lead, const bf16* hidden, int rows, float* joined_logits=nullptr) {
        CK(cudaEventRecord(ready,lead));
        CK(cudaSetDevice(gpu));
        CK(cudaStreamWaitEvent(stream,ready,0));
        CK(cudaMemcpyPeerAsync(input,gpu,hidden,0,(size_t)rows * width * sizeof(*input),stream));
        ncx::atlas_head_shard(q,sc,input,rows,peer_size,fwht,logits,hi,lo,scale,stream);
        if (joined_logits) {
            for (int i=0;i<rows;++i) {
                CK(cudaMemcpyPeerAsync(joined_logits+(size_t)i*(primary_size+peer_size)+primary_size,0,
                                       logits+(size_t)i*peer_size,gpu,peer_size*sizeof(float),stream));
            }
            CK(cudaEventRecord(joined,stream));
            CK(cudaSetDevice(0));
            return;
        }
        for (int i = 0; i < rows; ++i)
            nc_argmax_f32(logits + (size_t)i * peer_size,peer_size,indices+i,values+i,stream);
        CK(cudaMemcpyPeerAsync(returned_id,0,indices,gpu,rows * sizeof(*indices),stream));
        CK(cudaMemcpyPeerAsync(returned_value,0,values,gpu,rows * sizeof(*values),stream));
        CK(cudaEventRecord(joined,stream));
        CK(cudaSetDevice(0));
    }
    void join(cudaStream_t lead) { CK(cudaStreamWaitEvent(lead,joined,0)); }
    void finish(cudaStream_t lead, const float* local, int rows, int32_t* ids, float* maxima, int* output) {
        for (int i = 0; i < rows; ++i)
            nc_argmax_f32(local + (size_t)i * primary_size,primary_size,ids+i,maxima+i,lead);
        int32_t local_id[rows_max], peer_id[rows_max];
        float local_value[rows_max], peer_value[rows_max];
        CK(cudaMemcpyAsync(local_id,ids,rows * sizeof(*ids),cudaMemcpyDeviceToHost,lead));
        CK(cudaMemcpyAsync(local_value,maxima,rows * sizeof(*maxima),cudaMemcpyDeviceToHost,lead));
        CK(cudaStreamWaitEvent(lead,joined,0));
        CK(cudaMemcpyAsync(peer_id,returned_id,rows * sizeof(*ids),cudaMemcpyDeviceToHost,lead));
        CK(cudaMemcpyAsync(peer_value,returned_value,rows * sizeof(*maxima),cudaMemcpyDeviceToHost,lead));
        CK(cudaStreamSynchronize(lead));
        for (int i = 0; i < rows; ++i) {
            // The lead covers smaller token IDs and therefore wins an exact tie.
            output[i] = peer_value[i] > local_value[i] ? primary_size + peer_id[i] : local_id[i];
        }
    }
    const int gpu, threshold, primary_size, peer_size;
    const bool fwht;

private:
    static constexpr int rows_max = 8, width = 3072, window = rows_max * width;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, joined = nullptr;
    int8_t *q = nullptr, *hi = nullptr, *lo = nullptr;
    float *sc = nullptr, *logits = nullptr, *scale = nullptr, *values = nullptr, *returned_value = nullptr;
    bf16* input = nullptr;
    int32_t *indices = nullptr, *returned_id = nullptr;
};
