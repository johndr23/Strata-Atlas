// Split the dense W1 by output rows. W2 consumes the original ordered BF16 vector.
class AtlasDenseShard {
    struct Weight {
        int8_t* q{};
        float* scales{};
        uint64_t runs=0;
    };
    static constexpr int rows=4, width=12288;
    std::vector<Weight> weights;
    int device, remote, local;
    bool enabled;
    cudaStream_t side{};
    cudaEvent_t ready{}, done{};
    bf16 *inputs{}, *result{}, *returned{}, *primary{};
    int8_t *hi{}, *lo{};
    float* scale{};
public:
    AtlasDenseShard(int layers,int peer,int remote_rows,bool active):
        weights(layers),device(peer),remote(remote_rows),local(width-remote),enabled(active) {
        CK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        CK(cudaMalloc(&returned,rows*remote*sizeof(bf16)));
        CK(cudaMalloc(&primary,rows*local*sizeof(bf16)));
        CK(cudaSetDevice(device));
        CK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        CK(cudaMalloc(&inputs,rows*H*sizeof(bf16)));
        CK(cudaMalloc(&result,rows*remote*sizeof(bf16)));
        CK(cudaMalloc(&hi,rows*H));
        CK(cudaMalloc(&lo,rows*H));
        CK(cudaMalloc(&scale,rows*(H/128)*sizeof(float)));
        CK(cudaSetDevice(0));
    }
    void add(size_t li,const QLin& w) {
        auto& dst=weights.at(li);
        const size_t qbytes=(size_t)remote*H, scales=(size_t)remote*(H/64);
        CK(cudaSetDevice(device));
        CK(cudaMalloc(&dst.q,qbytes));
        CK(cudaMalloc(&dst.scales,scales*sizeof(float)));
        CK(cudaMemcpyPeer(dst.q,device,w.q+(size_t)local*H,0,qbytes));
        CK(cudaMemcpyPeer(dst.scales,device,w.sc+(size_t)local*(H/64),0,scales*sizeof(float)));
        CK(cudaSetDevice(0));
        std::fprintf(stderr,"[atlas12-dense-memory] li=%zu rows=%d bytes=%zu enabled=%d\n",
                     li,remote,qbytes+scales*sizeof(float),enabled);
    }
    bool run(size_t li,const QLin& w,const bf16* x,bf16* mixed,cudaStream_t lead) {
        auto& dst=weights[li];
        if (!enabled || !dst.q) return false;
        CK(cudaEventRecord(ready,lead));
        ncx::launch_gemv_dm_bf16(w.q,w.sc,x,rows,local,H,w.fwht,false,CLAMP,primary,lead);
        CK(cudaSetDevice(device));
        CK(cudaStreamWaitEvent(side,ready,0));
        CK(cudaMemcpyPeerAsync(inputs,device,x,0,rows*H*sizeof(bf16),side));
        ncx::atlas_gdp_shard_project(dst.q,dst.scales,inputs,remote,w.fwht,result,nullptr,hi,lo,scale,side);
        CK(cudaMemcpyPeerAsync(returned,0,result,device,rows*remote*sizeof(bf16),side));
        CK(cudaEventRecord(done,side));
        CK(cudaSetDevice(0));
        CK(cudaStreamWaitEvent(lead,done,0));
        atlas_join_gdp_heads<<<rows,256,0,lead>>>(reinterpret_cast<uint4*>(mixed),
            reinterpret_cast<const uint4*>(primary),reinterpret_cast<const uint4*>(returned),
            local*sizeof(bf16)/sizeof(uint4),remote*sizeof(bf16)/sizeof(uint4));
        ++dst.runs;
        return true;
    }
    void report() const {
        for (size_t li=0;li<weights.size();++li) {
            if (weights[li].q)
                std::fprintf(stderr,"[atlas12-dense] li=%zu rounds=%llu input_bytes=%zu output_bytes=%zu\n",
                    li,(unsigned long long)weights[li].runs,rows*H*sizeof(bf16),rows*remote*sizeof(bf16));
        }
    }
    ~AtlasDenseShard() {
        cudaSetDevice(device);
        cudaStreamSynchronize(side);
        for (auto& w:weights) { cudaFree(w.q); cudaFree(w.scales); }
        cudaFree(inputs); cudaFree(result); cudaFree(hi); cudaFree(lo); cudaFree(scale);
        cudaEventDestroy(done); cudaStreamDestroy(side);
        cudaSetDevice(0);
        cudaFree(returned); cudaFree(primary); cudaEventDestroy(ready);
    }
};
