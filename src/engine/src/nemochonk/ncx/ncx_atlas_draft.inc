// Graph captures and mutable draft state are private; draft weights and the
// base proxy dictionary stay shared. Only its contiguous context tail is copied.
struct AtlasMtpState {
    int8_t *kc = nullptr, *vc = nullptr;
    float *ks = nullptr, *vs = nullptr;
    bf16 *hidden = nullptr, *anchor = nullptr, *anchor_norm = nullptr;
    cudaGraphExec_t step = nullptr, reuse = nullptr, ab = nullptr, ba = nullptr;
    uint4* proxy_codes = nullptr;
    __half2* proxy_scales = nullptr;
    int32_t* proxy_ids = nullptr;
    int pos = 0, lo = 0, max_written = 0, prompt_used = 0, reply_cursor = 0;
    bool anchor_ready = false;
    bool have_proxy = false;
    std::vector<uint8_t> in_sub;
    std::vector<int32_t> ctx_ids, pend_rows, pend_toks;

    void exchange(Engine::Mtp& m) {
        using std::swap;
        swap(kc, m.kc_i8); swap(vc, m.vc_i8);
        swap(ks, m.ks_f32); swap(vs, m.vs_f32);
        swap(hidden, m.h_prev); swap(anchor, m.u0_anchor); swap(anchor_norm, m.x_attn_anchor);
        swap(step, m.g_step0); swap(reuse, m.g_reuse); swap(ab, m.g_chain_ab); swap(ba, m.g_chain_ba);
        swap(pos, m.mpos); swap(lo, m.mpos_lo); swap(max_written, m.ring_max_written);
        swap(anchor_ready, m.anchor_ready); swap(prompt_used, m.ctx_prompt_used); swap(reply_cursor, m.ctx_reply_cursor);
        swap(in_sub, m.in_sub); swap(ctx_ids, m.ctx_ids);
        swap(pend_rows, m.pend_rows); swap(pend_toks, m.pend_toks);
    }
};

class AtlasDrafts {
public:
    explicit AtlasDrafts(Engine& engine) : e(engine) {
        if (!e.atlas_draft_depth) return;
        auto& m = e.mtp;
        for (int i = 0; i < e.atlas_slots; ++i) {
            auto& ctx = contexts[i];
            if (i) {
                ctx.kc = e.dalloc<int8_t>((size_t)m.W_mtp * ATT_HD);
                ctx.vc = e.dalloc<int8_t>((size_t)m.W_mtp * ATT_HD);
                ctx.ks = e.dalloc<float>(m.W_mtp);
                ctx.vs = e.dalloc<float>(m.W_mtp);
                ctx.hidden = e.dalloc<bf16>(H);
                ctx.anchor = e.dalloc<bf16>(H);
                ctx.anchor_norm = e.dalloc<bf16>(H);
                ctx.in_sub = m.in_sub;
                ctx.ctx_ids = m.ctx_ids;
            }
            ctx.proxy_codes = e.dalloc<uint4>(tail);
            ctx.proxy_scales = e.dalloc<__half2>(tail);
            ctx.proxy_ids = e.dalloc<int32_t>(Engine::Mtp::PROXY_CTX);
            for (int row = 0; row < HIST_SLOTS; ++row) {
                std::vector<ncx::GdpCommitDesc> host;
                for (size_t j = 0; j < e.L.size(); ++j) {
                    const auto& l = e.L[j];
                    if (l.mixer != 1) continue;
                    const AtlasLayerState& a = e.atlas_states[i][j];
                    host.push_back({l.gdp.ver_fused + (size_t)row * GDP_FUSED, a.q, a.k, a.v,
                                    l.gdp.conv_w, l.gdp.A_log, l.gdp.dt_bias, a.ssm});
                }
                commit[i][row] = e.dalloc<ncx::GdpCommitDesc>(host.size());
                CK(cudaMemcpy(commit[i][row], host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice));
            }
        }
        original_commit = m.d_gdp_commit;
    }
    void use(int slot, int row = 0) {
        auto& m = e.mtp;
        if (slot != current) {
            auto& prev = contexts[current];
            auto& next = contexts[slot];
            auto* codes = m.d_proxy_codes + Engine::Mtp::PROXY_BASE * 48;
            auto* scales = m.d_proxy_scales + Engine::Mtp::PROXY_BASE * 48;
            auto* ids = m.d_dvocab + Engine::Mtp::PROXY_BASE;
            copy(prev.proxy_codes, codes, tail);
            copy(prev.proxy_scales, scales, tail);
            copy(prev.proxy_ids, ids, Engine::Mtp::PROXY_CTX);
            prev.have_proxy = true;
            if (next.have_proxy) {
                copy(codes, next.proxy_codes, tail);
                copy(scales, next.proxy_scales, tail);
                copy(ids, next.proxy_ids, Engine::Mtp::PROXY_CTX);
            } else {
                CK(cudaMemsetAsync(ids, 0xFF, Engine::Mtp::PROXY_CTX * sizeof(*ids), e.st));
            }
            prev.exchange(m);
            next.exchange(m);
            current = slot;
        }
        m.d_gdp_commit = commit[slot][row];
    }
    void remember_hidden(int slot, const bf16* hidden) {
        bf16* dst = slot == current ? e.mtp.h_prev : contexts[slot].hidden;
        copy(dst,hidden,H);
    }
    ~AtlasDrafts() {
        if (!original_commit) return;
        auto& m = e.mtp;
        m.d_gdp_commit = original_commit;
        // The entire runtime exits after the serving loop. All graphs and
        // allocations remain owned until Engine drains its streams.
    }
private:
    template<class T> void copy(T* dst, const T* src, size_t count) {
        CK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice, e.st));
    }
    static constexpr size_t tail = Engine::Mtp::PROXY_CTX * 48;
    Engine& e;
    int current = 0;
    ncx::GdpCommitDesc* original_commit = nullptr;
    std::array<AtlasMtpState, 4> contexts;
    ncx::GdpCommitDesc* commit[4][HIST_SLOTS] = {};
};
