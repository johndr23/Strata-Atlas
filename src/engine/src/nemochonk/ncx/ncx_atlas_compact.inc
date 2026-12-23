// Pick a lower bound for the 513th logit from maxima of 1024 disjoint groups.
// Any omitted logit is strictly below it. An oversubscribed packet, any
// nonfinite input or a tie in the first 513 entries uses the full reference.
namespace atlas_compact {
constexpr int groups = 1024, width = 256, cap = 1536;
struct Entry { float value; int id; };
struct Packet { int count, invalid; Entry entries[cap]; };
template<bool Fine>
__global__ void maxima(const float* logits, float* maxima_out, Packet* packets) {
    const int row = blockIdx.y, group = blockIdx.x, t = threadIdx.x;
    const float x = logits[row * groups * width + group * width + t];
    if (__any_sync(0xffffffff,!isfinite(x)) && !(t & 31)) atomicExch(&packets[row].invalid,1);
    float v = isfinite(x) ? x : -1e30f;
    for (int d=16; d; d/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,d));
    __shared__ float warps[8];
    if (!(t & 31)) warps[t/32]=v;
    __syncthreads();
    if constexpr (Fine) {
        if (t<4)
            maxima_out[row*(groups*4)+group*4+t]=fmaxf(warps[t*2],warps[t*2+1]);
    } else if (t==0) {
        float maximum=warps[0];
        for (int i=1;i<8;++i) maximum=fmaxf(maximum,warps[i]);
        maxima_out[row*groups+group]=maximum;
    }
}
template<bool Fine>
__global__ void bounds(float* maxima_in) {
    constexpr int threads=Fine ? 256 : 128;
    constexpr int items=Fine ? 16 : 8;
    const int row=blockIdx.x, t=threadIdx.x;
    using Sort=cub::BlockRadixSort<float,threads,items>;
    __shared__ typename Sort::TempStorage storage;
    const int base=row*threads*items;
    float keys[items];
    for (int i=0;i<items;++i) keys[i]=maxima_in[base+t+threads*i];
    Sort(storage).SortDescending(keys);
    if (t==512/items) maxima_in[base]=keys[0];
}
__global__ void gather(const float* logits,const float* floors,Packet* packets,int stride) {
    int row=blockIdx.y,t=threadIdx.x,id=blockIdx.x*width+t;
    float x=logits[row*groups*width+id];
    unsigned mask=__ballot_sync(0xffffffff,x>=floors[row*stride]);
    if (mask==0) return;
    int lane=t&31,offset=0;
    if (lane==0) offset=atomicAdd(&packets[row].count,__popc(mask));
    offset=__shfl_sync(0xffffffff,offset,0)+__popc(mask&((1u<<lane)-1));
    if ((mask&(1u<<lane)) && offset<cap) packets[row].entries[offset]={x,id};
}
class Selector {
    Packet *device=nullptr,*host=nullptr;
    float* group_max=nullptr;
    const bool fine=std::getenv("ATLAS_09_COMPACT_FLOOR")!=nullptr;
public:
    uint64_t fast=0,fallback=0;
    uint64_t nonfinite=0,under_cap=0,over_cap=0,tie=0;
    Selector() {
        CK(cudaMalloc(&device,8*sizeof(Packet)));
        CK(cudaMalloc(&group_max,8*groups*(fine ? 4 : 1)*sizeof(float)));
        CK(cudaMallocHost(&host,8*sizeof(Packet)));
    }
    ~Selector() {
        cudaFree(device); cudaFree(group_max); cudaFreeHost(host);
    }
    void prepare(const float* logits,int rows,cudaStream_t stream,bool flat_four=false) {
        static_assert(VOCAB==groups*width);
        CK(cudaMemset2DAsync(device,sizeof(Packet),0,2*sizeof(int),rows,stream));
        const bool fine_four=fine && flat_four && rows==4;
        if (fine_four) {
            // Four disjoint 64-logit groups per block. The 513th maximum
            // still proves a lower bound with at least 513 distinct IDs.
            maxima<true><<<dim3(groups,rows),width,0,stream>>>(logits,group_max,device);
            bounds<true><<<rows,256,0,stream>>>(group_max);
        } else {
            maxima<false><<<dim3(groups,rows),width,0,stream>>>(logits,group_max,device);
            bounds<false><<<rows,128,0,stream>>>(group_max);
        }
        gather<<<dim3(groups,rows),width,0,stream>>>(logits,group_max,device,fine_four ? groups*4 : groups);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(host,device,rows*sizeof(Packet),cudaMemcpyDeviceToHost,stream));
        CK(cudaStreamSynchronize(stream));
    }
    int sample(int row,AtlasRequest& r) {
        Packet& packet=host[row];
        if (!packet.invalid && packet.count>=513 && packet.count<=cap) {
            auto* p=packet.entries;
            std::partial_sort(p,p+513,p+packet.count,[](Entry a,Entry b){return a.value>b.value;});
            // The normalization sum depends only on the 512 ordered scores.
            // If the drawn score is unique, its ID is independent of every
            // other tie in partial_sort. Ambiguous draws replay the original
            // row from the untouched RNG, including the 512/513 boundary.
            std::vector<float> scores(512);
            for (int i=0;i<512;++i) scores[i]=p[i].value;
            auto trial=r.rng;
            const int pos=ncx_sample(scores,r.temp,r.top_p,r.min_p,r.top_k,trial);
            if ((!pos || p[pos-1].value!=p[pos].value) && p[pos].value!=p[pos+1].value) {
                r.rng=trial;
                ++fast;
                return p[pos].id;
            }
            ++tie;
        } else if (packet.invalid) ++nonfinite;
        else if (packet.count<513) ++under_cap;
        else ++over_cap;
        ++fallback;
        return -1;
    }
};
}
