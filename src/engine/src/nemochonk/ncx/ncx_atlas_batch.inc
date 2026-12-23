// Loopback multi-sequence runtime. The control thread owns every device pointer;
// the stdin thread only transfers immutable commands.
bool Engine::atlas_alloc_slots() {
    if (!kv_elastic || kv_type != NcKvType::BF16 || !peer_pool) {
        std::fprintf(stderr, "[atlas04] batch requires elastic BF16 KV and peer-pool\n");
        return false;
    }
    const size_t rb = nc_kv_row_bytes(ATT_HD, kv_type);
    const size_t before = bytes_state;
    for (int i = 0; i < atlas_slots; ++i) {
        ncx::KvArena& arena = atlas_kv(i);
        if (i && !arena.init(0, max_ctx)) return false;
        auto& layers = atlas_states[i];
        layers.resize(L.size());
        if (atlas_warm) atlas_prompt_states[i].resize(L.size());
        for (size_t j = 0; j < L.size(); ++j) {
            const Layer& l = L[j];
            AtlasLayerState& a = layers[j];
            if (l.mixer == 1) {
                a.q = i ? dalloc<bf16>((size_t)DQ * 3, &bytes_state) : l.gdp.q_conv;
                a.k = i ? dalloc<bf16>((size_t)DK * 3, &bytes_state) : l.gdp.k_conv;
                a.v = i ? dalloc<bf16>((size_t)DV * 3, &bytes_state) : l.gdp.v_conv;
                a.ssm = i ? dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state) : l.gdp.ssm;
                if (atlas_warm) {
                    auto& ck = atlas_prompt_states[i][j];
                    ck.q = dalloc<bf16>((size_t)DQ * 3, &bytes_state);
                    ck.k = dalloc<bf16>((size_t)DK * 3, &bytes_state);
                    ck.v = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                    ck.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
                }
            } else if (l.mixer == 2) {
                a.kc = i ? arena.add(rb) : l.dsa.kc;
                a.vc = i ? arena.add(rb) : l.dsa.vc;
                a.ikc = i ? (bf16*)arena.add((size_t)IDX_HD * sizeof(bf16)) : l.dsa.ikc;
                if (!a.kc || !a.vc || !a.ikc) return false;
            }
        }
        std::fprintf(stderr, "[atlas04] slot=%d va=%zu page=%zu kv8=%zu kv64=%zu kv128=%zu kv260=%zu\n",
                     i, arena.reserved_bytes(), arena.granule(), arena.bytes_for(8192),
                     arena.bytes_for(65536), arena.bytes_for(131072), arena.bytes_for(262144));
    }
    std::fprintf(stderr, "[atlas04] extra GDP=%zu bytes\n", bytes_state - before);
    return true;
}

#include "ncx_atlas_draft.inc"

struct AtlasRequest {
    std::vector<uint16_t> images;
    size_t img_next = 0;
    std::vector<int> ids, output;
    std::vector<float> logits;
    std::mt19937_64 rng;
    std::unique_ptr<Spec2> draft;
    bool have_prev = false, draft_stale = false;
    float temp = 0, top_p = 1, min_p = 0;
    int top_k = 0, max_new = 0, pos = 0, produced = 0, reused = 0, next = -1;
    double admitted = 0, decoded = 0;
    bool active = false, reusable = false, draft_ready = false;
    int checkpoint_pos = 0, mapped_tokens = 0;
    size_t reservation = 0;
};

#include "ncx_atlas_compact.inc"
#include "ncx_atlas_sample_team.inc"

static bool atlas_parse_gen(std::istringstream& in, AtlasRequest& r) {
    uint64_t seed = 36188;
    std::string csv;
    if (!(in >> r.max_new >> r.temp >> r.top_p >> r.min_p >> r.top_k >> seed >> csv) ||
        r.max_new < 1 || r.temp < 0 || !std::isfinite(r.temp) ||
        !(r.top_p >= 0 && r.top_p <= 1) || !(r.min_p >= 0 && r.min_p <= 1) || r.top_k < 0) return false;
    const char* p = csv.c_str();
    while (*p) {
        char* end = nullptr;
        const long id = std::strtol(p, &end, 10);
        if (end == p || id < 0 || id >= VOCAB || (*end && (*end != ',' || !end[1]))) return false;
        r.ids.push_back((int)id);
        p = *end ? end + 1 : end;
    }
    r.rng.seed(seed);
    if (r.ids.empty()) return false;
    if (!(in >> csv)) return true;
    const char* pid = std::getenv("ATLAS_19_PID");
    int fd, rows;
    if (!pid || csv!="IMG" || !(in >> fd >> rows) || fd<0 || rows<=0 || rows>16*3025 ||
        (in >> csv) || rows!=std::count(r.ids.begin(),r.ids.end(),10)) return false;
    const std::string path=std::string("/proc/")+pid+"/fd/"+std::to_string(fd);
    FILE* file=std::fopen(path.c_str(),"rb");
    if (!file) return false;
    r.images.resize(size_t(rows)*H);
    bool ok=std::fread(r.images.data(),2,r.images.size(),file)==r.images.size() &&
        std::fgetc(file)==EOF && !std::ferror(file);
    std::fclose(file);
    return ok;
}

static int run_atlas_batch(Engine& e, int tmax) {
    struct Inbox {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };
    auto inbox = std::make_shared<Inbox>();
    std::thread([inbox]() {
        for (std::string line; std::getline(std::cin, line);) {
            std::unique_lock<std::mutex> lock(inbox->mu);
            inbox->cv.wait(lock, [&]{ return inbox->lines.size() < 32; });
            inbox->lines.push_back(std::move(line));
            inbox->cv.notify_all();
        }
        std::lock_guard<std::mutex> lock(inbox->mu);
        inbox->eof = true;
        inbox->cv.notify_all();
    }).detach();
    std::array<AtlasRequest, 4> requests;
    const int ns = e.atlas_slots;
    AtlasDrafts drafts(e);
    const bool cpu_prefill = e.cpu_experts_on;
    const char* draft_slots = std::getenv("ATLAS_BATCH_DRAFT_MAX_SLOTS");
    const int draft_width = draft_slots ? std::atoi(draft_slots) : ns;
    if (draft_width < 1 || draft_width > ns) return 2;
    int decode_head = 0;
    const size_t margin = 192ull << 20;
    const char* grow = std::getenv("ATLAS_BATCH_KV_BLOCK");
    const int block = grow ? std::atoi(grow) : 0;
    if (block != 0 && block != 8192 && block != 16384 && block != 32768) return 2;
    auto rounded = [&](int tokens) { return block ? std::min(e.max_ctx, (tokens + block - 1) / block * block) : tokens; };

    const char* budget_env = std::getenv("ATLAS_BATCH_BUDGET_MIB");
    const int budget_mib = budget_env ? std::atoi(budget_env) : 4800;
    if (budget_mib < 128 || budget_mib > 11000) return 2;
    const size_t budget = (size_t)budget_mib << 20;
    const bool shared = !std::getenv("ATLAS_BATCH_SHARE") || std::atoi(std::getenv("ATLAS_BATCH_SHARE")) != 0;
    const bool trace = std::getenv("ATLAS_BATCH_TRACE") != nullptr;
    const bool warm = e.atlas_warm;
    const bool replica = [] { const char* v = std::getenv("ATLAS_BATCH_PEER_DSA"); return v && std::atoi(v); }();
    const char* bulk_env=std::getenv("ATLAS_BULK_LOCALITY");
    const bool bulk_locality=bulk_env && !std::strcmp(bulk_env,"1");
    int replica_owner = -1;
    int bulk_focus = -1;
    std::array<double,4> prefill_progress{};
    const char* fair = std::getenv("ATLAS_BATCH_PREFILL_PCT");
    const int prefill_pct = fair ? std::atoi(fair) : 50;
    if (prefill_pct < 0 || prefill_pct > 90) return 2;
    const char* active_tile_env=std::getenv("ATLAS_PREFILL_ACTIVE_TILE");
    const int active_tile=active_tile_env ? std::atoi(active_tile_env) : tmax;
    if (active_tile<1 || active_tile>tmax) return 2;
    double allow_prefill_at = 0;
    bool traced = false;
    int trace_steps = 0;
    int prefill_head = 0;
    uint64_t step = 0;
    bool had_work = false;
    uint64_t bytes_at_idle = e.tier.fetch_bytes, reads_at_idle = e.tier.ssd_reads;
    uint64_t hits_at_idle = e.tier.hits, misses_at_idle = e.tier.misses;
    std::printf("INFO engine=ncx-atlas04 arch=nemochonk backend=cuda gpus=2 atlas_batch=%d batch_slots=%d "
                "chunk=%d vocab=%d mtp=%d prefix_cache=%d images=%d atlas_kv_mib=%d\n",
                ns, ns, tmax, VOCAB, e.mtp.loaded ? 1 : 0, warm ? 1 : 0, std::getenv("ATLAS_19_PID") ? 1 : 0, budget_mib);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    auto clear = [&](int slot) {
        for (auto& layer : e.atlas_states[slot]) {
            if (layer.ssm) {
                CK(cudaMemsetAsync(layer.q, 0, (size_t)DQ * 3 * sizeof(bf16), e.st));
                CK(cudaMemsetAsync(layer.k, 0, (size_t)DK * 3 * sizeof(bf16), e.st));
                CK(cudaMemsetAsync(layer.v, 0, (size_t)DV * 3 * sizeof(bf16), e.st));
                CK(cudaMemsetAsync(layer.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * sizeof(float), e.st));
            }
            layer.atlas_rows = 0;
        }
    };
    auto copy_prompt_state = [&](int slot, bool save) {
        auto& current = e.atlas_states[slot];
        auto& checkpoint = e.atlas_prompt_states[slot];
        auto& from = save ? current : checkpoint;
        auto& to = save ? checkpoint : current;
        for (size_t layer = 0; layer < current.size(); ++layer) {
            const auto& src = from[layer];
            const auto& dst = to[layer];
            if (!src.ssm) continue;
            CK(cudaMemcpyAsync(dst.q, src.q, (size_t)DQ * 3 * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst.k, src.k, (size_t)DK * 3 * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst.v, src.v, (size_t)DV * 3 * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst.ssm, src.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * sizeof(float),
                               cudaMemcpyDeviceToDevice, e.st));
        }
    };
    // One extra checkpoint per physical slot, scoped to this Engine, never
    // published to another owner. No KV, DSA rows, sampler or RNG copies.
    // Hold final hidden rows to replay exactly the same DMTP preparation
    // as a restore from the original 4096 checkpoint, including h_prev.
    const char* policy14=std::getenv("ATLAS_14_K");
    const int stride14=policy14 ? std::atoi(policy14) : 0;
    const bool audit14=std::getenv("ATLAS_14_AUDIT")!=nullptr;
    struct Tail14 {
        char* buf=nullptr;
        int anchor=0, pos=0, filled=0;
        uint64_t generation=0;
        ~Tail14(){ if(buf) cudaFreeHost(buf); }
    };
    std::array<Tail14,4> tails;
    std::array<uint64_t,4> serial{};
    size_t state14=0;
    for (const auto& a:e.atlas_states[0]) if (a.ssm)
        state14+=(size_t)(DQ+DK+DV)*3*sizeof(bf16)+(size_t)GDP_HEADS*GDP_V*GDP_QK*sizeof(float);
    const size_t hrow14=H*sizeof(bf16);
    const size_t cap14=state14+4096*hrow14;
    if (warm && (stride14==2048 || stride14==4096) && tmax==2048 && active_tile==2048 &&
        cap14<=(64ull<<20)) for(int i=0;i<ns;++i) {
        if (cudaHostAlloc((void**)&tails[i].buf,cap14,cudaHostAllocDefault)!=cudaSuccess) {
            cudaGetLastError(); tails[i].buf=nullptr;
        }
    }
    auto transfer14=[&](int slot,bool save) {
        auto& t=tails[slot];
        e.flush_gdp_heads(slot);
        auto ptr=t.buf;
        auto move=[&](void* d,size_t n) {
            if (save) CK(cudaMemcpyAsync(ptr,d,n,cudaMemcpyDeviceToHost,e.st));
            else CK(cudaMemcpyAsync(d,ptr,n,cudaMemcpyHostToDevice,e.st));
            ptr+=n;
        };
        for(auto& a:e.atlas_states[slot]) {
            if(a.ssm) {
                move(a.q,DQ*3*sizeof(bf16)); move(a.k,DK*3*sizeof(bf16)); move(a.v,DV*3*sizeof(bf16));
                move(a.ssm,(size_t)GDP_HEADS*GDP_V*GDP_QK*sizeof(float));
            } else if(!save) a.atlas_rows=0;
        }
    };
    auto evict = [&](int slot) {
        tails[slot].pos=0; tails[slot].filled=0;
        requests[slot].reusable = false;
        requests[slot].draft_ready = false;
        e.atlas_kv(slot).shrink(0);
    };
    // Optional qualification witness. Only a short synthetic P1 replay enables
    // this option. Hash all live state bytes, excluding speculative tail pages.
    auto witness = [&](int slot,const char* why) {
        const char* path=std::getenv("ATLAS_VERIFY_STATE");
        auto& r=requests[slot];
        if (!path || r.pos<=0 || r.pos>2048) return;
        std::FILE* file=std::fopen(path,"a");
        if (!file) std::abort();
        auto rng=r.rng;
        std::fprintf(file,"state %d %d %d %s %llu\n",slot,r.pos,r.produced,why,(unsigned long long)rng());
        auto sample = [&](size_t layer,const char* kind,const void* pointer,size_t bytes) {
            std::vector<uint8_t> data(bytes);
            CK(cudaMemcpy(data.data(),pointer,bytes,cudaMemcpyDeviceToHost));
            uint64_t hash=14695981039346656037ull;
            for (auto v:data) { hash^=v; hash*=1099511628211ull; }
            std::fprintf(file,"%zu %s %zu %016llx\n",layer,kind,bytes,(unsigned long long)hash);
        };
        int i=0;
        for (const auto& layer:e.atlas_states[slot]) {
            if (layer.ssm) {
                sample(i,"ssm",layer.ssm,(size_t)GDP_HEADS*GDP_V*GDP_QK*sizeof(float));
                sample(i,"q",layer.q,DQ*3*sizeof(bf16));
                sample(i,"k",layer.k,DK*3*sizeof(bf16));
                sample(i,"v",layer.v,DV*3*sizeof(bf16));
            } else if (layer.kc) {
                const size_t used=(size_t)r.pos*nc_kv_row_bytes(ATT_HD,e.kv_type);
                sample(i,"kc",layer.kc,used); sample(i,"vc",layer.vc,used);
                sample(i,"ikc",layer.ikc,(size_t)r.pos*IDX_HD*sizeof(bf16));
            }
            ++i;
        }
        std::fclose(file);
    };
    auto finish = [&](int slot, const char* why) {
        auto& r = requests[slot];
        e.flush_gdp_heads(slot);
        CK(cudaStreamSynchronize(e.st));  // complete the last use of the slot before unmapping its KV
        witness(slot,why);
        if (replica_owner == slot) {
            replica_owner = -1;
            e.gdp_replica(false);
        }
        if (bulk_focus == slot) bulk_focus = -1;
        if (!r.images.empty())
            std::fprintf(stderr,"[atlas19] slot=%d received=%zu used=%zu end=%s\n",slot,r.images.size()/H,r.img_next,why);
        r.reusable = r.images.empty() && warm && (std::strcmp(why,"stop") == 0 || std::strcmp(why,"length") == 0);
        r.draft_ready = r.reusable && bool(r.draft) && !r.draft_stale;
        if (r.draft_ready) {
            drafts.use(slot);
            if (e.mtp.anchor_ready) {
                --e.mtp.mpos;
                e.mtp.anchor_ready = false;
            }
        }
        if (r.reusable) e.atlas_kv(slot).shrink(r.pos);
        else evict(slot);
        if (!r.images.empty()) std::vector<uint16_t>().swap(r.images);
        const double now = now_s();
        const double split = r.decoded > 0 ? r.decoded : now;
        r.active = false;
        if (r.draft) {
            const auto& st = r.draft->st;
            std::printf("AS %d %llu %llu %llu %llu %llu %llu %.6f %.6f\n", slot,
                        (unsigned long long)st.atlas_head_drafted, (unsigned long long)st.atlas_head_accepted,
                        (unsigned long long)st.drafted[1], (unsigned long long)st.accepted[1],
                        (unsigned long long)st.atlas_tail_drafted, (unsigned long long)st.atlas_tail_accepted,
                        st.t_draft, st.t_verify);
            r.draft.reset();
        }
        std::printf("ADONE %d %d %d %.2f %.2f %s %d\n", slot, r.produced, (int)r.ids.size(),
                    (split - r.admitted) * 1000, (now - split) * 1000, why, r.reused);
    };
    auto reject = [](int slot, const char* why) { std::printf("AERR %d %s\n", slot, why); };
    auto back = [&](int slot, int tokens) {
        auto& arena = e.atlas_kv(slot);
        const size_t wanted = arena.bytes_after_ensure(tokens);
        const size_t minimum = wanted - arena.mapped_bytes() + margin;
        size_t free = 0, total = 0;
        ncx_mem_info(&free,&total);
        for (int attempt = 0; free < minimum && attempt < 2; ++attempt) {
            const size_t before = free;
            e.shrink_hot_pool_for_kv(minimum - free + (32ull << 20));
            ncx_mem_info(&free,&total);
            std::fprintf(stderr, "[atlas04-fit] slot=%d need=%zu before=%zu after=%zu hot=%d\n",
                         slot, minimum, before, free, e.tier.nhot_active);
            if (free <= before) break;
        }
        if (free < minimum || !arena.ensure(tokens)) {
            std::fprintf(stderr, "[atlas04-fit] rejected slot=%d target=%d free=%zu minimum=%zu\n",
                         slot, tokens, free, minimum);
            return false;
        }
        return true;
    };
    auto grow_before = [&](int slot, int tokens) {
        auto& r = requests[slot];
        if (tokens <= r.mapped_tokens) return true;
        const int to = rounded(tokens);
        if (!back(slot,to)) {
            finish(slot,"kv_unavailable");
            return false;
        }
        r.mapped_tokens = to;
        std::printf("AL %d %d %zu %d\n",slot,to,e.atlas_kv(slot).mapped_bytes(),e.tier.nhot_active);
        return true;
    };
    auto choose_rows = [&](int rows, int contexts, bool greedy, int* out) {
        if (greedy && e.atlas_head_peer && contexts >= e.atlas_head_peer->threshold) {
            e.atlas_head_peer->start(e.st,e.d_final_h,rows);
            QLin local = e.lm_head;
            local.N = e.atlas_head_peer->primary_size;
            e.qlin_f32(local,e.d_final_h,rows,e.d_logits);
            e.atlas_head_peer->finish(e.st,e.d_logits,rows,e.d_amax_id,e.d_amax_val,out);
        } else {
            e.logits(0,rows);
            e.argmax_rows(rows,out);
        }
    };
    const char* direct_env = std::getenv("ATLAS_BATCH_SAMPLE_DIRECT");
    const bool direct_sample = direct_env && std::strcmp(direct_env, "1") == 0;
    auto enabled = [](const char* name) {
        const char* value=std::getenv(name);
        return value && std::strcmp(value,"1")==0;
    };
    std::unique_ptr<atlas_compact::Selector> compact;
    if (direct_sample && enabled("ATLAS_SAMPLE_COMPACT")) compact=std::make_unique<atlas_compact::Selector>();
    const bool audit=enabled("ATLAS_SAMPLE_AUDIT");
    const bool parallel_host=enabled("ATLAS_SAMPLE_PARALLEL");
    uint64_t audited=0;
    const char* group_env=std::getenv("ATLAS_09_SAMPLE_GROUP");
    const int group_mode=group_env ? std::atoi(group_env) : 0;
    const bool sample_timing=enabled("ATLAS_09_SAMPLE_TIMING");
    std::unique_ptr<AtlasSampleTeam> sample_team;
    float* pinned_rows=nullptr;
    auto free_pinned=[](float* p){ if(p) cudaFreeHost(p); };
    std::unique_ptr<float,decltype(free_pinned)> pinned_guard(nullptr,free_pinned);
    if (compact && !audit && (group_mode==1 || group_mode==2)) {
        CK(cudaMallocHost(&pinned_rows,4*(size_t)VOCAB*sizeof(float)));
        pinned_guard.reset(pinned_rows);
        sample_team=std::make_unique<AtlasSampleTeam>(group_mode==2);
    }
    uint64_t grouped_rows=0, grouped_batches=0;
    double grouped_copy_ms=0, grouped_sample_ms=0;
    const bool compact_verify=compact && enabled("ATLAS_SAMPLE_VERIFY_COMPACT");
    float* lead_half=nullptr;
    auto* head=enabled("ATLAS_SAMPLE_PEER") ? e.atlas_head_peer.get() : nullptr;
    if (head) CK(cudaMalloc(&lead_half,(size_t)(compact_verify ? HIST_SLOTS : ns)*head->primary_size*sizeof(float)));
    auto sampled_head = [&](int count) {
        if (!head || count<head->threshold) { e.logits(0,count); return; }
        head->start(e.st,e.d_final_h,count,e.d_logits);
        QLin local=e.lm_head;
        local.N=head->primary_size;
        e.qlin_f32(local,e.d_final_h,count,lead_half);
        CK(cudaMemcpy2DAsync(e.d_logits,VOCAB*sizeof(float),lead_half,local.N*sizeof(float),
                             local.N*sizeof(float),count,cudaMemcpyDeviceToDevice,e.st));
        head->join(e.st);
        if (audit) {
            std::vector<float> joined((size_t)count*VOCAB), full(joined.size());
            CK(cudaMemcpyAsync(joined.data(),e.d_logits,joined.size()*4,cudaMemcpyDeviceToHost,e.st));
            e.logits(0,count);
            CK(cudaMemcpyAsync(full.data(),e.d_logits,full.size()*4,cudaMemcpyDeviceToHost,e.st));
            CK(cudaStreamSynchronize(e.st));
            if (std::memcmp(joined.data(),full.data(),full.size()*4)) {
                std::fprintf(stderr,"[sample-audit] split logits differ, width=%d\n",count);
                std::abort();
            }
        }
    };
    auto read_row = [&](AtlasRequest& r, int row) {
        r.logits.resize(VOCAB);
        CK(cudaMemcpyAsync(r.logits.data(), e.d_logits + (size_t)row * VOCAB, (size_t)VOCAB * sizeof(float),
                           cudaMemcpyDeviceToHost, e.st));
    };
    auto sample_host = [&](AtlasRequest& r) {
        return ncx_sample(r.logits, r.temp, r.top_p, r.min_p, r.top_k, r.rng);
    };
    auto pick = [&](AtlasRequest& r, int row, int greedy) {
        if (r.temp == 0) return greedy;
        read_row(r, row);
        CK(cudaStreamSynchronize(e.st));
        return sample_host(r);
    };
    auto compact_pick = [&](AtlasRequest& r,int row) {
        auto saved = audit ? r.rng : std::mt19937_64{};
        int token=compact->sample(row,r);
        if (token<0) token=pick(r,row,0);
        if (audit) {
            read_row(r,row);
            CK(cudaStreamSynchronize(e.st));
            int expected=ncx_sample_reference(r.logits,r.temp,r.top_p,r.min_p,r.top_k,saved);
            if (expected!=token || saved!=r.rng) { std::fprintf(stderr,"[sample-audit] mismatch row=%d\n",row); std::abort(); }
            ++audited;
        }
        return token;
    };
    auto pick_single = [&](AtlasRequest& r) {
        if (compact && r.temp>0) {
            compact->prepare(e.d_logits,1,e.st);
            return compact_pick(r,0);
        }
        return pick(r, 0, direct_sample && r.temp > 0 ? 0 : e.argmax_row0());
    };
    const char* proposer=std::getenv("ATLAS_SAMPLE_DRAFT");
    const bool lookup=proposer && (!std::strcmp(proposer,"lookup") || !std::strcmp(proposer,"both"));
    const bool neuronal=proposer && (!std::strcmp(proposer,"dmtp") || !std::strcmp(proposer,"both"));
    auto emit = [&](int slot, int token) {
        auto& r = requests[slot];
        r.next = token;
        ++r.produced;
        if (warm || r.draft) r.output.push_back(token);
        std::printf("AT %d %d\n", slot, token);
        if (token == 2 || r.produced >= r.max_new) finish(slot, token == 2 ? "stop" : "length");
    };

    auto dispatch=[&](const std::deque<std::string>& commands) {
        for (const auto& command : commands) {
            std::istringstream in(command);
            std::string op;
            int slot;
            in >> op;
            if (op == "QUIT" || op == "EXIT") return false;
            if (!(in >> slot) || slot < 0 || slot >= ns) continue;
            if (op == "ASTOP") {
                if (requests[slot].active) finish(slot, "cancel");
                continue;
            }
            if (op != "AGEN") continue;
            if (requests[slot].active) { reject(slot, "slot_busy"); continue; }
            AtlasRequest incoming;
            if (!atlas_parse_gen(in, incoming)) { reject(slot, "invalid_request"); continue; }
            const size_t target = incoming.ids.size() + (size_t)incoming.max_new + 4;
            if (target > (size_t)e.max_ctx) { reject(slot, "context"); continue; }
            auto& arena = e.atlas_kv(slot);
            const auto& prior = requests[slot];
            const bool prompt_match = incoming.images.empty() && prior.reusable && prior.checkpoint_pos > 0 &&
                incoming.ids.size() > (size_t)prior.checkpoint_pos &&
                std::equal(prior.ids.begin(), prior.ids.begin() + prior.checkpoint_pos, incoming.ids.begin());
            const bool full_match = prompt_match && prior.pos >= (int)prior.ids.size() &&
                incoming.ids.size() > (size_t)prior.pos &&
                std::equal(prior.ids.begin() + prior.checkpoint_pos, prior.ids.end(),
                           incoming.ids.begin() + prior.checkpoint_pos) &&
                std::equal(prior.output.begin(), prior.output.begin() + (prior.pos - prior.ids.size()),
                           incoming.ids.begin() + prior.ids.size());
            const bool saved_draft = full_match && prior.draft_ready;
            auto& tail=tails[slot];
            const bool eligible14=prompt_match && !full_match && tail.buf && tail.pos>0 &&
                tail.generation==serial[slot] && tail.anchor==prior.checkpoint_pos &&
                !e.atlas_take && prior.pos>=tail.pos && tail.pos<=int(prior.ids.size()) &&
                int(incoming.ids.size())>tail.pos && prior.mapped_tokens>=tail.pos &&
                prior.temp==incoming.temp && prior.top_k==incoming.top_k &&
                prior.top_p==incoming.top_p && prior.min_p==incoming.min_p &&
                std::equal(prior.ids.begin()+tail.anchor,prior.ids.begin()+tail.pos,incoming.ids.begin()+tail.anchor);
            if(audit14) {
                size_t common=0;
                if(prior.reusable) while(common<incoming.ids.size() && common<prior.ids.size()+prior.output.size() &&
                    incoming.ids[common]==(common<prior.ids.size()?prior.ids[common]:prior.output[common-prior.ids.size()])) ++common;
                int pick=full_match?prior.pos:(eligible14?tail.pos:(prompt_match?prior.checkpoint_pos:0));
                std::fprintf(stderr,"[14cache] slot=%d gen=%llu n=%zu common=%zu base=%d extra=%d chosen=%d redo=%zu reason=%s\n",slot,(unsigned long long)serial[slot],incoming.ids.size(),common,prior.checkpoint_pos,tail.pos,pick,incoming.ids.size()-pick,full_match?"full":eligible14?"extra":prompt_match?"stable":"cold");
            }
            const int limit = rounded((int)target);
            const size_t wanted = prompt_match ? arena.bytes_after_ensure(limit) : arena.bytes_for(limit);
            size_t occupied = 0;
            for (int i = 0; i < ns; ++i) {
                if (i == slot) continue;
                occupied += requests[i].active ? requests[i].reservation : e.atlas_kv(i).mapped_bytes();
            }
            if (wanted > budget) { reject(slot, "kv_budget"); continue; }
            for (int i = 0; i < ns && occupied > budget - wanted; ++i) {
                if (i == slot || requests[i].active || !requests[i].reusable) continue;
                occupied -= e.atlas_kv(i).mapped_bytes();
                evict(i);
            }
            if (occupied > budget - wanted) { reject(slot, "kv_budget"); continue; }
            if (!prompt_match) evict(slot);
            else {
                incoming.checkpoint_pos = prior.checkpoint_pos;
                incoming.pos = incoming.reused = full_match ? prior.pos : (eligible14 ? tail.pos : prior.checkpoint_pos);
            }
            if (block) {
                size_t free = 0, total = 0;
                ncx_mem_info(&free,&total);
                const size_t floor = (size_t)e.tier.nscratch * e.tier.slot_bytes + (32ull << 20);
                const size_t pool = e.pool_arena.mapped_bytes();
                size_t need = wanted - std::min(wanted,arena.mapped_bytes());
                for (int i = 0; i < ns; ++i) {
                    if (i == slot || !requests[i].active) continue;
                    need += requests[i].reservation -
                            std::min(requests[i].reservation,e.atlas_kv(i).mapped_bytes());
                }
                if (free + (pool > floor ? pool-floor : 0) < need + margin) {
                    evict(slot);
                    reject(slot,"kv_unavailable");
                    continue;
                }
            }
            const int now_tokens = block ? rounded(incoming.pos + 1) : limit;
            if (!back(slot,now_tokens)) {
                evict(slot);
                reject(slot,"kv_unavailable");
                continue;
            }
            incoming.mapped_tokens = now_tokens;
            incoming.reservation = wanted;
            size_t free_after = 0, total = 0;
            ncx_mem_info(&free_after,&total);
            if (!prompt_match) clear(slot);
            else if (eligible14) {
                transfer14(slot,false);
                // The normal replay also moves its persistent anchor when the
                // restored tile ends on a newly stable 4096 boundary.
                if (tail.pos%4096==0 && incoming.ids.size()-tail.pos<=4096) {
                    copy_prompt_state(slot,true);
                    incoming.checkpoint_pos=tail.pos;
                }
            }
            else if (!full_match) copy_prompt_state(slot, false);
            if (e.atlas_draft_depth && (incoming.temp == 0 || neuronal || lookup)) {
                drafts.use(slot);
                if (!saved_draft) e.mtp.reset_ring(eligible14 ? tail.anchor : incoming.pos);
                incoming.have_prev = saved_draft;
                e.mtp_begin_request(incoming.ids.data(), (int)incoming.ids.size());
                incoming.draft = std::make_unique<Spec2>(e);
                auto& spec = *incoming.draft;
                spec.cfg.use_mtp = incoming.temp == 0 || neuronal;
                spec.cfg.use_pred = false;
                spec.cfg.use_look = !std::getenv("ATLAS_NO_LOOKUP") && (incoming.temp == 0 || lookup);
                spec.cfg.rho0 = e.acfg.spec_rho0;
                if (eligible14 && spec.cfg.use_mtp) {
                    for(int offset=0;offset<tail.filled;offset+=2048) {
                        CK(cudaMemcpyAsync(e.d_final_h,tail.buf+state14+offset*hrow14,2048*hrow14,cudaMemcpyHostToDevice,e.st));
                        mtp_prefill_chunk(e,incoming.ids.data(),tail.anchor+offset,2048,(int)incoming.ids.size(),incoming.have_prev);
                    }
                }
            }
            ++serial[slot];
            tail.pos=tail.filled=0;
            incoming.active = true;
            had_work = true;
            incoming.admitted = now_s();
            prefill_progress[slot] = incoming.admitted;
            requests[slot] = std::move(incoming);
            std::printf("AA %d %zu %zu %zu %d\n", slot, requests[slot].ids.size(), arena.mapped_bytes(),
                        free_after, e.tier.nhot_active);
        }
        return true;
    };
    for (;;) {
        std::deque<std::string> commands;
        {
            std::unique_lock<std::mutex> lock(inbox->mu);
            const bool busy = std::any_of(requests.begin(), requests.end(), [](const auto& r){ return r.active; });
            if (!busy) inbox->cv.wait(lock, [&]{ return !inbox->lines.empty() || inbox->eof; });
            if (inbox->eof && inbox->lines.empty()) break;
            commands.swap(inbox->lines);
            inbox->cv.notify_all();
        }
        if (!dispatch(commands)) return 0;
        std::fflush(stdout);

        std::array<AtlasSpan, 4> batch{};
        std::array<int, 4> ids{};
        int count = 0;
        for (int offset = 0; offset < ns; ++offset) {
            const int slot = (decode_head + offset) % ns;
            const auto& r = requests[slot];
            if (r.active && r.next >= 0) {
                const int pad = r.draft ? std::min(HIST_SLOTS,r.max_new-r.produced) : 1;
                if (!grow_before(slot,r.pos+pad)) continue;
                batch[count] = {slot, r.pos, 1};
                ids[count++] = r.next;
            }
        }
        if (count) {
            if (trace && !traced && count == ns) {
                CK(cudaStreamSynchronize(e.st));
                CK(cudaProfilerStart());
                traced = true;
                trace_steps = 24;
            }
            const bool speculative = e.atlas_draft_depth && count <= draft_width && (shared || count == 1) &&
                std::any_of(batch.begin(), batch.begin() + count, [&](const auto& a){ return bool(requests[a.slot].draft); });
            if (speculative) {
                std::array<Spec2Plan, 4> plan;
                std::array<int, HIST_SLOTS> trunk{};
                int row = 0;
                e.cpu_experts_on = e.spec_allow_cpu_experts();
                for (int i = 0; i < count; ++i) {
                    auto& r = requests[batch[i].slot];
                    const int room = (HIST_SLOTS - row) / (count - i);
                    if (r.draft) {
                        drafts.use(batch[i].slot);
                        if (r.draft_stale) {
                            // Restart only the proposer. The exact target
                            // state and accepted history kept advancing.
                            e.mtp.reset_ring(std::max(0,r.pos-1));
                            std::vector<int> history(r.ids);
                            history.insert(history.end(),r.output.begin(),r.output.end()-1);
                            r.draft->begin(history,r.next);
                            e.mtp_begin_request(history.data(),(int)history.size());
                            e.mtp_note_tokens(&r.next,1);
                            r.draft_stale = false;
                        }

                        r.draft->cfg.max_t = std::min({room, e.atlas_draft_depth + 1, e.acfg.spec_max_t});
                        plan[i] = spec2_prepare(*r.draft, r.next, r.max_new - r.produced);
                    }
                    trunk[row++] = r.next;
                    for (int token : plan[i].chain) trunk[row++] = token;
                    batch[i].rows = (int)plan[i].chain.size() + 1;
                }
                const int total = row;
                int greedy[HIST_SLOTS];
                std::fill(greedy,greedy+HIST_SLOTS,-1);
                const double verify_begin = now_s();
                e.record_hist = total > count;
                e.forward(trunk.data(), total, batch.data(), count);
                e.record_hist = false;
                const bool all_greedy = std::all_of(batch.begin(), batch.begin() + count,
                    [&](const AtlasSpan& span){ return requests[span.slot].temp == 0; });
                const bool compact_window=compact_verify && std::all_of(batch.begin(),batch.begin()+count,
                    [&](const AtlasSpan& span){ return requests[span.slot].temp>0; });
                if (all_greedy) choose_rows(total,count,true,greedy);
                else {
                    if (compact_window) {
                        sampled_head(total);
                        compact->prepare(e.d_logits,total,e.st);
                    } else e.logits(0,total);
                    // The first mismatch (or EOS) is the last consumed target draw.
                    // A plain sampled slot in a mixed wave is drawn in pick() below.
                    for (int i=0, at=0;i<count;at+=batch[i++].rows) {
                        auto& r=requests[batch[i].slot];
                        if (r.temp==0) {
                            for (int j=0;j<batch[i].rows;++j) {
                                nc_argmax_f32(e.d_logits+(size_t)(at+j)*VOCAB,VOCAB,e.d_amax_id,e.d_amax_val,e.st);
                                CK(cudaMemcpyAsync(greedy+at+j,e.d_amax_id,sizeof(int),cudaMemcpyDeviceToHost,e.st));
                            }
                            CK(cudaStreamSynchronize(e.st));
                        } else if (r.draft) {
                            for (int j=0;j<batch[i].rows;++j) {
                                const int token=compact_window ? compact_pick(r,at+j) : pick(r,at+j,0);
                                greedy[at+j]=token;
                                if (token==2 || j==(int)plan[i].chain.size() || token!=plan[i].chain[j]) break;
                            }
                        } else greedy[at]=0;
                    }
                }
                std::printf("AW %llu %d %d", (unsigned long long)++step, count, total);
                for (int i = 0; i < count; ++i) std::printf(" %d:%d:%d", batch[i].slot, batch[i].pos, batch[i].rows);
                std::printf("\n");
                for (int i = 0, at = 0; i < count; ++i) {
                    const int slot = batch[i].slot;
                    auto& r = requests[slot];
                    if (r.draft) {
                        drafts.use(slot, at);
                        std::vector<int> emitted;
                        bool stop = false;
                        spec2_finish(*r.draft, plan[i], r.max_new - r.produced, greedy + at,
                                     r.pos, at, verify_begin, emitted, stop);
                        r.pos = e.pos;
                        for (int token : emitted) emit(slot, token);
                    } else {
                        ++r.pos;
                        emit(slot, pick(r, at, greedy[at]));
                    }
                    at += batch[i].rows;
                }
                e.pos = 0;
                e.cpu_experts_on = cpu_prefill;
                decode_head = (decode_head + 1) % ns;
            } else if (shared || count == 1) {
                e.forward(ids.data(), count, batch.data(), count);
                int greedy[4]{};
                const bool staged = direct_sample && std::all_of(batch.begin(), batch.begin() + count,
                    [&](const AtlasSpan& span){ return requests[span.slot].temp > 0; });
                std::array<std::future<int>,4> samples;
                bool dispatched=false;
                if (staged) {
                    // One row per request. Keep slot-owned vectors and the original RNG order.
                    sampled_head(count);
                    if (compact) {
                        compact->prepare(e.d_logits,count,e.st,count==4);
                        if (sample_team && count==4) {
                            std::array<AtlasRequest*,4> sampling{};
                            std::array<int,4> selected{};
                            int remaining=0;
                            for (int i=0;i<count;++i) {
                                sampling[i]=&requests[batch[i].slot];
                                greedy[i]=compact->sample(i,*sampling[i]);
                                if(greedy[i]<0) selected[remaining++]=i;
                            }
                            if (remaining) {
                                const double start=sample_timing ? now_s() : 0;
                                for (int i=0;i<remaining;++i)
                                    CK(cudaMemcpyAsync(pinned_rows+(size_t)i*VOCAB,
                                        e.d_logits+(size_t)selected[i]*VOCAB,VOCAB*sizeof(float),
                                        cudaMemcpyDeviceToHost,e.st));
                                CK(cudaStreamSynchronize(e.st));
                                const double copied=sample_timing ? now_s() : 0;
                                sample_team->draw(sampling,selected,remaining,pinned_rows,greedy);
                                if (sample_timing) {
                                    grouped_copy_ms+=(copied-start)*1000;
                                    grouped_sample_ms+=(now_s()-copied)*1000;
                                }
                                grouped_rows+=remaining;
                                ++grouped_batches;
                            }
                            dispatched=true;
                        }
                    } else {
                        for (int i=0;i<count;++i) read_row(requests[batch[i].slot],i);
                        CK(cudaStreamSynchronize(e.st));
                        if (parallel_host && count>1) {
                            for (int i=1;i<count;++i) {
                                auto* request=&requests[batch[i].slot];
                                samples[i]=std::async(std::launch::async,[&,request]{return sample_host(*request);});
                            }
                            greedy[0]=sample_host(requests[batch[0].slot]);
                            for (int i=1;i<count;++i) greedy[i]=samples[i].get();
                            dispatched=true;
                        }

                    }
                } else {
                    const bool all_greedy = std::all_of(batch.begin(), batch.begin() + count,
                        [&](const AtlasSpan& span){ return requests[span.slot].temp == 0; });
                    choose_rows(count, count, all_greedy, greedy);
                }
                std::printf("AW %llu %d %d", (unsigned long long)++step, count, count);
                for (int i = 0; i < count; ++i) std::printf(" %d:%d:1", batch[i].slot, batch[i].pos);
                std::printf("\n");
                for (int i = 0; i < count; ++i) {
                    const int slot = batch[i].slot;
                    auto& r = requests[slot];
                    if (r.draft) {
                        drafts.remember_hidden(slot,e.d_final_h + (size_t)i * H);
                        r.draft_stale = true;
                    }
                    ++r.pos;
                    emit(slot, dispatched ? greedy[i] : staged ? (compact ? compact_pick(r,i) : sample_host(r)) : pick(r, i, greedy[i]));
                }
            } else {
                for (int i = 0; i < count; ++i) {
                    const int slot = batch[i].slot;
                    auto& r = requests[slot];
                    e.forward(&ids[i], 1, &batch[i], 1);
                    e.logits(0, 1);
                    const int token = pick_single(r);
                    if (r.draft) {
                        drafts.remember_hidden(slot,e.d_final_h);
                        r.draft_stale = true;
                    }
                    std::printf("AW %llu 1 1 %d:%d:1\n", (unsigned long long)++step, slot, r.pos++);
                    emit(slot, token);
                }
            }
            if (trace_steps && !--trace_steps) {
                CK(cudaStreamSynchronize(e.st));
                CK(cudaProfilerStop());
            }
            std::fflush(stdout);
        }

        // At most one numerical tile between decode rounds. Never join
        // different slots in a causal prefill tile, even for equal positions.
        const bool bulk_pending=bulk_locality &&
            std::none_of(requests.begin(),requests.end(),[](const AtlasRequest& r) {
                return r.active && r.next<0 && r.ids.size()<65536;
            });
        if (!bulk_pending) bulk_focus=-1;
        if (bulk_pending && bulk_focus>=0) {
            prefill_head=bulk_focus;
            // Each waiting client must make genuine progress within Control's
            // silence timeout. Give overdue slots one tile, oldest first.
            double oldest=now_s()-12.0;
            for (int j=0;j<ns;++j) {
                if (requests[j].active && requests[j].next<0 && prefill_progress[j]<oldest) {
                    prefill_head=j;
                    oldest=prefill_progress[j];
                }
            }
        }
        for (int offset = 0; offset < ns; ++offset) {
            const int slot = (prefill_head + offset) % ns;
            auto& r = requests[slot];
            if (!r.active || r.next >= 0) continue;
            const int n = (int)r.ids.size();
            const int prefill_tile=count ? active_tile : tmax;
            if (count && n - r.pos > prefill_tile && now_s() < allow_prefill_at) continue;
            const double tile_start = now_s();
            const int tile = std::min({prefill_tile, n - r.pos, 4096 - r.pos % 4096});
            if (!grow_before(slot,r.pos+tile)) continue;
            const AtlasSpan span{slot, r.pos, tile};
            // A single shared replica follows one cold prefill at a time.
            // Every other prefill reads its own primary index.
            if (bulk_pending && bulk_focus<0) bulk_focus=slot;
            if (replica && !r.reused && n>32768 && replica_owner<0) {
                if (!r.pos) {
                    replica_owner=slot;
                } else if (bulk_pending && slot==bulk_focus && e.atlas_peer) {
                    e.gdp_replica(true,r.pos+tile);
                    // A previously yielded slot has its own live primary index.
                    // Copy only that slot's valid rows before using the single
                    // shared peer replica. No peer rows from a predecessor are read.
                    for (size_t j=0;j<e.L.size();++j) {
                        auto& state=e.atlas_states[slot][j];
                        const int layer=e.L[j].dsa.atlas_layer;
                        if (!state.ikc || layer<0) continue;
                        e.atlas_peer->begin(e.st,layer,0,r.pos,state.ikc,nullptr,nullptr,r.pos);
                        e.atlas_peer->submit(nullptr,0);
                        e.atlas_peer->join(e.st);
                        state.atlas_rows=r.pos;
                    }
                    replica_owner=slot;
                }
            }
            e.atlas_peer_cold = replica_owner == slot;
            if (e.atlas_peer_cold) e.gdp_replica(true,r.pos+tile);
            static const bool layerwise=std::getenv("ATLAS_LAYER_PREFILL")!=nullptr;
            int lanes=1;
            e.atlas_tiles[0]=span;
            e.atlas_inputs[0]=r.ids.data()+r.pos;
            auto gather=[&] {
                for (int k=1;k<ns;++k) {
                    const int s=(slot+k)%ns;
                    auto& other=requests[s];
                    const int total=(int)other.ids.size();
                    if (!other.images.empty() || !other.active || other.next>=0 || other.reused || total>8192 ||
                        other.pos!=r.pos || std::min({tmax,total-other.pos,4096-other.pos%4096})!=tile ||
                        other.mapped_tokens<other.pos+tile) continue;
                    e.atlas_inputs[lanes]=other.ids.data()+other.pos;
                    e.atlas_tiles[lanes++]={s,other.pos,tile};
                }
                if (lanes>1) {
                    const size_t bytes=(size_t)(lanes-1)*tile*H*R*sizeof(float);
                    size_t free=0,capacity=0;
                    ncx_mem_info(&free,&capacity);
                    if (free<bytes+margin || cudaMalloc(&e.atlas_residuals,bytes)!=cudaSuccess) {
                        cudaGetLastError();
                        lanes=1;
                    }
                }
            };
            if (layerwise && r.images.empty() && !count && !r.reused && n<=8192 && tile>=128 && !bulk_pending) {
                gather();
                if (lanes==1 && r.pos==0 && tile>=512 && std::getenv("ATLAS_LATE_JOIN")) {
                    e.atlas_take=[&]() {
                        // Never wait for more work. STOP, EXIT and other controls
                        // stay in order and are handled at the regular tile boundary.
                        std::deque<std::string> fresh;
                        {
                            std::lock_guard<std::mutex> lock(inbox->mu);
                            while (!inbox->lines.empty() && inbox->lines.front().compare(0,5,"AGEN ")==0) {
                                fresh.push_back(std::move(inbox->lines.front()));
                                inbox->lines.pop_front();
                            }
                            if (!fresh.empty()) inbox->cv.notify_all();
                        }
                        if (!fresh.empty()) {
                            CK(cudaStreamSynchronize(e.st));
                            dispatch(fresh);
                            std::fflush(stdout);
                            gather();
                        }
                        return lanes;
                    };
                }
            }
            e.atlas_lanes=lanes;
            if(audit14) std::fprintf(stderr,"[14tile] slot=%d pos=%d rows=%d lanes=%d replica=%d forward=1\n",slot,r.pos,tile,lanes,replica_owner);
            if (!r.images.empty()) {
                e.img_emb.swap(r.images);
                e.img_count=e.img_emb.size()/H;
                e.img_next=r.img_next;
                e.img_active=true;
            }
            e.forward(r.ids.data() + r.pos, tile, &span, 1);
            if (e.img_active) {
                r.img_next=e.img_next;
                // The MTP cache reads only a shifted suffix of the same tile.
                int start=std::max(r.have_prev?r.pos:r.pos+1,n-e.mtp.W_mtp);
                e.img_next=std::count(r.ids.begin(),r.ids.begin()+std::min(start,n),10);
            }
            e.atlas_take=nullptr;
            e.atlas_lanes=1;
            if (lanes>1) std::fprintf(stderr,"[layers] lanes=%d rows=%d\n",lanes,tile);
            for (int lane=0;lane<lanes;++lane) {
            const int slot=e.atlas_tiles[lane].slot;
            auto& r=requests[slot];
            const int n=(int)r.ids.size();
            if (lane) nc_wide_read_rmsnorm(e.atlas_residuals+(size_t)(lane-1)*tile*H*R,
                e.readout,e.final_norm,e.d_final_h,tile,H,R,EPS,e.st,false,nullptr);
            if (r.draft && r.draft->cfg.use_mtp) {
                drafts.use(slot);
                mtp_prefill_chunk(e, r.ids.data(), r.pos, tile, n, r.have_prev);
            }
            if (e.img_active) {
                e.img_active=false;
                e.img_emb.swap(r.images);
                e.img_next=e.img_count=0;
            }
            r.pos += tile;
            std::printf("AP %d %d %d %.2f\n", slot, r.pos, n, (now_s() - r.admitted) * 1000);
            const bool stable_boundary = r.pos < n && r.pos % 4096 == 0 && n - r.pos <= 4096;
            if (warm && r.images.empty() && (stable_boundary || (!r.checkpoint_pos && r.pos == n))) {
                copy_prompt_state(slot, true);
                r.checkpoint_pos = r.pos;
            }
            auto& tail=tails[slot];
            if (tail.buf && n>=32768 && !r.reused && lanes==1 && r.checkpoint_pos>0 &&
                r.pos>r.checkpoint_pos && tile==2048 && r.pos-r.checkpoint_pos==tile+tail.filled &&
                r.pos-r.checkpoint_pos<=stride14) {
                const double begin14=now_s();
                CK(cudaMemcpyAsync(tail.buf+state14+tail.filled*hrow14,e.d_final_h,tile*hrow14,cudaMemcpyDeviceToHost,e.st));
                tail.filled+=tile;
                if (tail.filled==stride14 || n-r.pos<2048) {
                    transfer14(slot,true);
                    tail.anchor=r.checkpoint_pos; tail.pos=r.pos; tail.generation=serial[slot];
                }
                if (audit14) {
                    CK(cudaStreamSynchronize(e.st));
                    std::fprintf(stderr,"[14save] slot=%d pos=%d extra=%d bytes=%zu wall_us=%.2f\n",slot,r.pos,tail.pos,tile*hrow14+(tail.pos?state14:0),(now_s()-begin14)*1e6);
                }
            }
            if (r.pos == n) {
                if (replica_owner == slot) {
                    replica_owner = -1;
                    e.gdp_replica(false);
                }
                e.logits(tile - 1, 1);
                const int token = pick_single(r);
                if (r.draft) {
                    r.draft->begin(r.ids, token);
                    e.mtp_note_tokens(&token, 1);
                }
                r.decoded = now_s();
                emit(slot, token);
            }
            if (prefill_pct) {
                const double tile_cost = now_s() - tile_start;
                const double decode_budget = tile_cost * (100 - prefill_pct) / prefill_pct;
                allow_prefill_at = now_s() + std::min(0.65, decode_budget);
            }
            prefill_progress[slot]=now_s();
            if (r.pos==n && bulk_focus==slot) bulk_focus=-1;
            prefill_head=(slot+1)%ns;
            }
            if (lanes>1) {
                CK(cudaFree(e.atlas_residuals));
                e.atlas_residuals=nullptr;
            }
            std::fflush(stdout);
            break;
        }
        if (std::none_of(requests.begin(), requests.end(), [](const auto& r){ return r.active; })) {
            if (had_work) {
                e.report_gdp_heads();
                if (compact && (sample_timing || sample_team))
                    std::fprintf(stderr,"[atlas09-sample] invalid=%llu small=%llu large=%llu tie=%llu mode=%d rounds=%llu rows=%llu copy_ms=%.3f cpu_ms=%.3f\n",
                        (unsigned long long)compact->nonfinite,(unsigned long long)compact->under_cap,
                        (unsigned long long)compact->over_cap,(unsigned long long)compact->tie,group_mode,
                        (unsigned long long)grouped_batches,(unsigned long long)grouped_rows,grouped_copy_ms,grouped_sample_ms);
                if (e.atlas_dsa_groups)
                    std::fprintf(stderr, "[atlas09-dsa] groups=%llu all_sparse=%llu mixed=%llu index_groups=%llu\n",
                        (unsigned long long)e.atlas_dsa_groups,
                        (unsigned long long)e.atlas_dsa_sparse,
                        (unsigned long long)e.atlas_dsa_mixed,(unsigned long long)e.atlas_dsa_index_groups);
                size_t mapped = 0;
                for (int i = 0; i < ns; ++i) mapped += e.atlas_kv(i).mapped_bytes();
                if (compact) std::fprintf(stderr,"[atlas07-compact] fast=%llu fallback=%llu audit=%llu\n",
                (unsigned long long)compact->fast,(unsigned long long)compact->fallback,(unsigned long long)audited);
            std::printf("AI %llu %llu %llu %llu %zu %d\n",
                            (unsigned long long)(e.tier.fetch_bytes - bytes_at_idle),
                            (unsigned long long)(e.tier.ssd_reads - reads_at_idle),
                            (unsigned long long)(e.tier.hits - hits_at_idle),
                            (unsigned long long)(e.tier.misses - misses_at_idle), mapped, e.tier.nhot_active);
                std::fflush(stdout);
                bytes_at_idle = e.tier.fetch_bytes;
                reads_at_idle = e.tier.ssd_reads;
                hits_at_idle = e.tier.hits;
                misses_at_idle = e.tier.misses;
                had_work = false;
            }
            if (!warm) e.restore_hot_pool_after_kv();
            else {
                size_t free = 0, total = 0;
                ncx_mem_info(&free, &total);
                // Restore only if all tail pages can fit and preserve the admission margin.
                if (free > margin + e.pool_arena.reserved_bytes() - e.pool_arena.mapped_bytes())
                    e.restore_hot_pool_after_kv();
            }
        }
    }
    CK(cudaStreamSynchronize(e.st));
    return 0;
}
