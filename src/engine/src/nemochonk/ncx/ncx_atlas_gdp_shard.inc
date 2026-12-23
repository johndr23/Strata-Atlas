// Selected GDP blocks. Each device owns a disjoint range of heads.
// Destination positions and the reduction in wo retain the original layout.
// Copy BF16 vectors into their original head positions in one kernel.
__global__ void atlas_join_gdp_heads(uint4* mixed,const uint4* lead,const uint4* peer,int local,int remote) {
    const int row = blockIdx.x;
    const int width = local+remote;
    for (int i=threadIdx.x;i<width;i+=blockDim.x)
        mixed[row*width+i] = i<local ? lead[row*local+i] : peer[row*remote+i-local];
}

struct AtlasGdpMoves {
    struct Copy { uint4* to; const uint4* from; int vectors; };
    Copy copies[16];
    int count=0,max_vectors=0;
};

// One device-initiated read per range of bytes, with no numerical conversion.
__global__ void atlas_gdp_state_copy(AtlasGdpMoves moves) {
    const auto copy=moves.copies[blockIdx.y];
    const int first=blockIdx.x*blockDim.x+threadIdx.x;
    const int step=gridDim.x*blockDim.x;
    for (int i=first;i<copy.vectors;i+=step) copy.to[i]=copy.from[i];
}

class AtlasGdpShard {
    struct Weights {
        int layer = -1;
        const Gdp* weights{};
        bool loaded = false;
        uint64_t runs = 0;
        int8_t* q{};
        float* scales{};
        bf16 *conv{}, *norm{};
        float *a{}, *bias{};
        NcGdpBatchState remote{};
        std::array<AtlasLayerState,4> canonical{};
        std::array<bool,4> owned{};
    };
    static constexpr int fields[] = {GDP_QK,GDP_HH*GDP_QK,GDP_HH*GDP_V,GDP_V,1,GDP_HH};
    static constexpr int conv_fields[] = {GDP_QK,GDP_HH*GDP_QK,GDP_HH*GDP_V};
    static constexpr int head_width = GDP_FUSED / GDP_HEADS;
    static constexpr int rows = 4;
    int device, heads, local;
    bool enabled;
    bool merge_result=std::getenv("ATLAS_09_TP_MERGE")!=nullptr;
    const bool local_first = std::getenv("ATLAS_12_LOCAL_FIRST") != nullptr;
    const int direct = std::getenv("ATLAS_12_DIRECT") ? std::atoi(std::getenv("ATLAS_12_DIRECT")) : 0;
    std::vector<Weights> blocks;
    std::vector<int> by_layer;
    char* shared_keys;
    size_t shared_capacity, shared_used = 0, remote_bytes = 0;
    size_t key_stride;
    int tail_guard;
    std::vector<size_t> tail_offsets;
    const bool preload_shared=std::getenv("ATLAS_12_PRELOAD_SHARED")!=nullptr;
    const bool reuse_projection = std::getenv("ATLAS_12_LEAD_ARENA") != nullptr;
    const bool pack_state = std::getenv("ATLAS_12_STATE_GATHER") != nullptr;
    const bool share_state = shared_keys &&
        std::strcmp(std::getenv("ATLAS_12_DSA_REUSE"),"2")==0;
    bool replica_busy = false;
    uint64_t state_batches=0, state_bytes=0;
    uint64_t reload_bytes = 0, blocked = 0, transitions = 0;
    cudaStream_t side{};
    cudaEvent_t ready{}, done{};
    int* row_map{};
    bf16 *local_projection{}, *local_output{}, *returned{};
    bf16 *incoming{}, *projection{}, *output{};
    int8_t *hi{}, *lo{};
    float *sc{};
    uint64_t runs = 0, uploads = 0, downloads = 0;
    char* shared_buffer(size_t bytes) {
        if (tail_guard) {
            for (size_t layer=0;layer<tail_offsets.size();++layer) {
                size_t& used=tail_offsets[layer];
                const size_t start=(used+255)&~size_t{255};
                if (start>key_stride || bytes>key_stride-start) continue;
                used=start+bytes;
                shared_used+=used-start;
                return shared_keys+layer*key_stride+start;
            }
            throw std::runtime_error("GDP weights exceed guarded DSA tails");
        }
        shared_used=(shared_used+255)&~size_t{255};
        if (shared_used>shared_capacity || bytes>shared_capacity-shared_used)
            throw std::runtime_error("GDP weights exceed DSA replica");
        char* ptr=shared_keys+shared_used;
        shared_used+=bytes;
        return ptr;
    }

    template<class T>
    void weight_buffer(T*& ptr,size_t count,bool state=false) {
        const size_t bytes=count*sizeof(T);
        if (shared_keys && (!state || share_state)) {
            ptr=reinterpret_cast<T*>(shared_buffer(bytes));
        } else {
            CK(cudaMalloc(&ptr,bytes));
        }
        if (!state) remote_bytes+=bytes;
    }

    void load(Weights& block) {
        const Gdp& weights=*block.weights;
        auto move = [&](auto* dst,const auto* src,size_t count) {
            const size_t bytes = count * sizeof(*dst);
            CK(cudaMemcpyPeerAsync(dst,device,src,0,bytes,side));
            reload_bytes += bytes;
        };
        int src=0,dst=0;
        for (int field:fields) {
            const int len=heads*field;
            move(block.q+(size_t)dst*H,weights.w_in.q+(size_t)(src+local*field)*H,(size_t)len*H);
            move(block.scales+(size_t)dst*(H/64),weights.w_in.sc+(size_t)(src+local*field)*(H/64),
                 (size_t)len*(H/64));
            src+=GDP_HEADS*field;
            dst+=len;
        }
        src=0; dst=0;
        for (int field:conv_fields) {
            const int len=heads*field*4;
            move(block.conv+dst,weights.conv_w+src+local*field*4,len);
            src+=GDP_HEADS*field*4;
            dst+=len;
        }
        move(block.a,weights.A_log+local,heads);
        move(block.bias,weights.dt_bias+local,heads);
        move(block.norm,weights.o_norm+local*GDP_V,heads*GDP_V);
        block.loaded=true;
    }
    void transfer(Weights& block,int slot,bool to_peer,cudaStream_t stream,AtlasGdpMoves& moves) {
        const auto& from=block.canonical[slot];
        const auto& to=block.remote;
        auto move = [&](auto* primary,auto* peer,int size) {
            const size_t bytes = (size_t)heads * size * sizeof(*primary);
            primary += local * size;
            state_bytes+=bytes;
            if (pack_state) {
                const int vectors=bytes/sizeof(uint4);
                moves.copies[moves.count++]={reinterpret_cast<uint4*>(to_peer ? peer : primary),
                    reinterpret_cast<const uint4*>(to_peer ? primary : peer),vectors};
                moves.max_vectors=std::max(moves.max_vectors,vectors);
            } else if (to_peer) {
                CK(cudaMemcpyPeerAsync(peer,device,primary,0,bytes,stream));
            } else {
                CK(cudaMemcpyPeerAsync(primary,0,peer,device,bytes,stream));
            }
        };
        move(from.q,to.q[slot],conv_fields[0]*3);
        move(from.k,to.k[slot],conv_fields[1]*3);
        move(from.v,to.v[slot],conv_fields[2]*3);
        move(from.ssm,to.ssm[slot],GDP_V*GDP_QK);
        if (to_peer) ++uploads;
        else ++downloads;
        block.owned[slot] = to_peer;
    }
    void launch_transfers(const AtlasGdpMoves& moves,cudaStream_t stream) {
        if (!moves.count) return;
        atlas_gdp_state_copy<<<dim3((moves.max_vectors+255)/256,moves.count),256,0,stream>>>(moves);
        CK(cudaGetLastError());
        ++state_batches;
    }
public:
    AtlasGdpShard(int dev,int remote_heads,bool run_tp,int layers,char* replica,size_t bytes,int context):
        device(dev),heads(remote_heads),local(GDP_HEADS-heads),enabled(run_tp),
        by_layer(layers,-1),shared_keys(replica),shared_capacity(bytes),
        key_stride((size_t)context*IDX_HD*sizeof(bf16)),
        tail_guard(std::getenv("ATLAS_12_DSA_TAIL_GUARD") ? std::atoi(std::getenv("ATLAS_12_DSA_TAIL_GUARD")) : 0) {
        if (tail_guard) {
            if (!shared_keys || tail_guard<0 || tail_guard>=context || tail_guard%4096)
                throw std::runtime_error("Invalid DSA tail reserve");
            tail_offsets.assign(bytes/key_stride,(size_t)tail_guard*IDX_HD*sizeof(bf16));
        }
        CK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        CK(cudaMalloc(&row_map,local*head_width*sizeof(int)));
        std::vector<int> map;
        int group = 0;
        for (int field:fields) {
            for (int i=0;i<local*field;++i) map.push_back(group+i);
            group += GDP_HEADS*field;
        }
        CK(cudaMemcpy(row_map,map.data(),map.size()*sizeof(int),cudaMemcpyHostToDevice));
        if (!reuse_projection) CK(cudaMalloc(&local_projection,rows*local*head_width*sizeof(bf16)));
        if (!reuse_projection || !direct) {
            CK(cudaMalloc(&local_output,rows*local*GDP_V*sizeof(bf16)));
            CK(cudaMalloc(&returned,rows*heads*GDP_V*sizeof(bf16)));
        }
        CK(cudaSetDevice(device));
        CK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        if (!reuse_projection || direct<2) CK(cudaMalloc(&incoming,rows*H*sizeof(bf16)));
        CK(cudaMalloc(&projection,rows*heads*head_width*sizeof(bf16)));
        if (!reuse_projection || !direct) CK(cudaMalloc(&output,rows*heads*GDP_V*sizeof(bf16)));
        CK(cudaMalloc(&hi,rows*H)); CK(cudaMalloc(&lo,rows*H));
        CK(cudaMalloc(&sc,rows*(H/128)*sizeof(float)));
        CK(cudaSetDevice(0));
    }
    void add(int layer,const Gdp& weights) {
        by_layer.at(layer)=blocks.size();
        auto& b = blocks.emplace_back();
        b.layer=layer;
        b.weights=&weights;
        CK(cudaSetDevice(device));
        weight_buffer(b.q,(size_t)heads*head_width*H);
        weight_buffer(b.scales,(size_t)heads*head_width*(H/64));
        weight_buffer(b.conv,(size_t)heads*(GDP_QK+GDP_HH*GDP_QK+GDP_HH*GDP_V)*4);
        weight_buffer(b.a,heads);
        weight_buffer(b.bias,heads);
        weight_buffer(b.norm,heads*GDP_V);
        if (!shared_keys || preload_shared) load(b);
        for(int slot=0;slot<rows;++slot) {
            weight_buffer(b.remote.q[slot],(size_t)heads*conv_fields[0]*3,true);
            weight_buffer(b.remote.k[slot],(size_t)heads*conv_fields[1]*3,true);
            weight_buffer(b.remote.v[slot],(size_t)heads*conv_fields[2]*3,true);
            weight_buffer(b.remote.ssm[slot],(size_t)heads*GDP_V*GDP_QK,true);
        }
        if (!shared_keys || preload_shared) CK(cudaStreamSynchronize(side));
        CK(cudaSetDevice(0));
    }
    void flush(cudaStream_t lead,int slot=-1) {
        for (auto& b:blocks) {
            AtlasGdpMoves moves{};
            for (int i=0;i<rows;++i) {
                if ((slot<0 || slot==i) && b.owned[i]) transfer(b,i,false,lead,moves);
            }
            launch_transfers(moves,lead);
        }
    }
    void set_replica(bool busy,int extent,cudaStream_t lead) {
        if (!shared_keys || (busy && extent<=tail_guard) || busy==replica_busy) return;
        replica_busy=busy;
        ++transitions;
        if (busy) {
            // Previous TP consumers complete on lead before a DSA transfer can start.
            flush(lead);
            for (auto& block:blocks) block.loaded=false;
        }
    }

    bool run(size_t li,const Gdp& g,const bf16* x,bf16* scratch,bf16* mixed,const AtlasSpan* spans,
             const std::array<std::vector<AtlasLayerState>,4>& states,cudaStream_t lead) {
        if (!enabled || by_layer[li]<0) return false;
        if (replica_busy) {
            ++blocked;
            return false;
        }
        auto& b=blocks[by_layer[li]];
        NcGdpBatchState ordered_remote{}, ordered_local{};
        for (int i=0;i<rows;++i) {
            const int slot=spans[i].slot;
            const auto& state=states[slot][li];
            b.canonical[slot]=state;
            ordered_remote.q[i]=b.remote.q[slot]; ordered_local.q[i]=state.q;
            ordered_remote.k[i]=b.remote.k[slot]; ordered_local.k[i]=state.k;
            ordered_remote.v[i]=b.remote.v[slot]; ordered_local.v[i]=state.v;
            ordered_remote.ssm[i]=b.remote.ssm[slot]; ordered_local.ssm[i]=state.ssm;
        }
        auto launch_local = [&] {
            // The unsharded W_in is unused in this branch and the next layer is ordered on lead.
            bf16* local_fused=reuse_projection ? scratch : local_projection;
            ncx::atlas_gdp_shard_project(g.w_in.q,g.w_in.sc,x,local*head_width,g.w_in.fwht,local_fused,
                                         row_map,nullptr,nullptr,nullptr,lead);
            nc_gdp_batch_shard(local_fused,g.conv_w,g.A_log,g.dt_bias,g.o_norm,direct ? mixed : local_output,
                              ordered_local,rows,local,GDP_HEADS,-1e30f,EPS,lead,direct ? DG : 0);
        };
        CK(cudaEventRecord(ready,lead));
        if (local_first) launch_local();
        CK(cudaSetDevice(device));
        CK(cudaStreamWaitEvent(side,ready,0));
        if (!b.loaded) load(b);
        const bf16* input=x;
        if (direct<2) {
            CK(cudaMemcpyPeerAsync(incoming,device,x,0,(size_t)rows*H*sizeof(bf16),side));
            input=incoming;
        }
        AtlasGdpMoves moves{};
        for (int i=0;i<rows;++i) {
            const int slot=spans[i].slot;
            if (!b.owned[slot]) transfer(b,slot,true,side,moves);
        }
        launch_transfers(moves,side);
        ncx::atlas_gdp_shard_project(b.q,b.scales,input,heads*head_width,g.w_in.fwht,projection,
                                     nullptr,hi,lo,sc,side);
        nc_gdp_batch_shard(projection,b.conv,b.a,b.bias,b.norm,direct ? mixed+local*GDP_V : output,
                          ordered_remote,rows,heads,heads,-1e30f,EPS,side,direct ? DG : 0);
        if (!direct)
            CK(cudaMemcpyPeerAsync(returned,0,output,device,(size_t)rows*heads*GDP_V*sizeof(bf16),side));
        CK(cudaEventRecord(done,side));
        CK(cudaSetDevice(0));
        if (!local_first) launch_local();
        if (direct) {
            CK(cudaStreamWaitEvent(lead,done,0));
            ++b.runs;
            ++runs;
            return true;
        }
        if (merge_result) {
            CK(cudaStreamWaitEvent(lead,done,0));
            atlas_join_gdp_heads<<<rows,DG*sizeof(bf16)/sizeof(uint4),0,lead>>>(
                reinterpret_cast<uint4*>(mixed),reinterpret_cast<const uint4*>(local_output),
                reinterpret_cast<const uint4*>(returned),local*GDP_V*sizeof(bf16)/sizeof(uint4),
                heads*GDP_V*sizeof(bf16)/sizeof(uint4));
        } else {
            CK(cudaMemcpy2DAsync(mixed,DG*sizeof(bf16),local_output,local*GDP_V*sizeof(bf16),
                                 local*GDP_V*sizeof(bf16),rows,cudaMemcpyDeviceToDevice,lead));
            CK(cudaStreamWaitEvent(lead,done,0));
            CK(cudaMemcpy2DAsync(mixed+local*GDP_V,DG*sizeof(bf16),returned,heads*GDP_V*sizeof(bf16),
                                 heads*GDP_V*sizeof(bf16),rows,cudaMemcpyDeviceToDevice,lead));
        }
        ++b.runs;
        ++runs;
        return true;
    }
    void report() const {
        std::fprintf(stderr,"[atlas09-tp] remote_heads=%d runs=%llu upload_slots=%llu download_slots=%llu\n",
            heads,(unsigned long long)runs,(unsigned long long)uploads,(unsigned long long)downloads);
        std::fprintf(stderr,"[atlas12-gdp] direct=%d local_first=%d reload_bytes=%llu replica_transitions=%llu blocked=%llu",
                     direct,local_first,(unsigned long long)reload_bytes,(unsigned long long)transitions,
                     (unsigned long long)blocked);
        std::fprintf(stderr," share_state=%d state_batches=%llu state_bytes=%llu",share_state,
                     (unsigned long long)state_batches,(unsigned long long)state_bytes);
        for (const auto& block:blocks) std::fprintf(stderr," li%d=%llu",block.layer,(unsigned long long)block.runs);
        std::fprintf(stderr,"\n");
    }
    void report_memory() const {
        const size_t state = blocks.size() * rows * (size_t)heads *
            (3 * (GDP_QK+GDP_HH*GDP_QK+GDP_HH*GDP_V) * sizeof(bf16) + GDP_V*GDP_QK*sizeof(float));
        std::fprintf(stderr,"[atlas12-gdp-memory] blocks=%zu heads=%d enabled=%d weight_bytes=%zu state_bytes=%zu shared_bytes=%zu reuse_projection=%d tail_guard=%d preload_shared=%d\n",
                     blocks.size(),heads,enabled,remote_bytes,state,shared_used,reuse_projection,tail_guard,preload_shared);
    }
    ~AtlasGdpShard() {
        cudaSetDevice(device);
        cudaStreamSynchronize(side);
        for(auto& b:blocks) {
            if (!shared_keys) {
                cudaFree(b.q); cudaFree(b.scales); cudaFree(b.conv);
                cudaFree(b.a); cudaFree(b.bias); cudaFree(b.norm);
            }
            if (!share_state) {
                for (int s=0;s<rows;++s) {
                    cudaFree(b.remote.q[s]); cudaFree(b.remote.k[s]);
                    cudaFree(b.remote.v[s]); cudaFree(b.remote.ssm[s]);
                }
            }
        }
        cudaFree(incoming); cudaFree(projection); cudaFree(output);
        cudaFree(hi); cudaFree(lo); cudaFree(sc);
        cudaEventDestroy(done); cudaStreamDestroy(side);
        cudaSetDevice(0);
        cudaEventDestroy(ready);
        cudaFree(row_map); cudaFree(local_projection); cudaFree(local_output); cudaFree(returned);
    }
};
