// One MTP layer across multiple slots. The input residuals are disjoint
// on the first step, and later steps can skip slots after the gap cutoff.
// Preserve the proposal index in hcat_ even for non-contiguous inputs.
namespace {
struct DraftRows {
    const float *src[VerifyBatch::max_rows];
    int last[VerifyBatch::max_slots], dst[VerifyBatch::max_slots];
};

__global__ void k_draft_gather(DraftRows tab, float *out, int hw) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < hw) out[t*hw + i] = tab.src[t][i];
}

// k_hc_post_last for the final row of each lane only.
__global__ void k_draft_last(DraftRows tab, const float *res, const float *block,
                             const float *inj, float *dst, int E) {
    const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, hc = gridDim.y;
    if (i >= E) return;
    const int t = tab.last[blockIdx.z], o = tab.dst[blockIdx.z];
    const float w = 2.0f * (1.0f / (1.0f + expf(-inj[t*hc + s])));
    dst[(o*hc + s)*E + i] = res[(t*hc + s)*E + i] + block[t*E + i] * w;
}
}

bool Qwen35::mtp_draft_batch(const DraftLane *lanes, int count, bool check) {
    if (verify_banks_.empty() || count < 2 || count > VerifyBatch::max_slots || last_n_ ||
        verify_pending_.count || img_pos_ || !kvq8_ || q4_attention_lora_) return false;
    const int E = c_.n_embd, HW = c_.hcw(), il = c_.n_layer;
    const int limit = verify_budget_rows();
    const int dense = c_.idx_pool > 0 ? c_.idx_topk + c_.idx_pool - 1 : o_.n_ctx;
    const int original = slot_;
    int used = 0;
    for (int i = 0; i < count; ++i) {
        const auto &l = lanes[i];
        if (l.slot < 0 || (size_t)l.slot >= verify_banks_.size() || (used & (1 << l.slot)) ||
            l.index < 0 || l.index >= VerifyBatch::max_slots || l.rows < 1 || l.rows > NMAX ||
            !l.h || !l.toks) return false;
        used |= 1 << l.slot;
        const int pos = st_np(l.slot) + l.offset;
        if (pos < 0 || pos + l.rows > o_.n_ctx ||
            (pos + l.rows > dense && !qsa_dense_ && !qsa_on_)) return false;
    }

    // Diagnostic mode replays the same MTP KV positions. No target state
    // is advanced by either implementation. Save the serial values before
    // overwriting hcat_ (it is also the source on subsequent draft steps).
    std::vector<float> reference;
    if (check) {
        reference.resize((size_t)count * HW);
        for (int i = 0; i < count; ++i) {
            const auto &l = lanes[i];
            use_slot(l.slot);
            q4_mtp(l.h, l.toks, l.rows, n_past_ + l.offset, false, nullptr);
            G9_CK(hipMemcpyAsync(reference.data() + i*HW, mtph_.p, HW*sizeof(float), hipMemcpyDeviceToHost, st_));
        }
        G9_CK(hipStreamSynchronize(st_));
    }

    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    for (int i = 0; i < count;) {
        DraftRows tab{};
        int slots[VerifyBatch::max_rows], offsets[VerifyBatch::max_rows];
        int rows = 0, group = 0;
        while (i < count && rows + lanes[i].rows <= limit) {
            const auto &l = lanes[i++];
            use_slot(l.slot);
            q4_record_pool_positions(n_past_ + l.offset, l.rows);
            for (int j = 0; j < l.rows; ++j, ++rows) {
                slots[rows] = l.slot;
                offsets[rows] = l.offset + j;
                tab.src[rows] = l.h + j*HW;
                embed_row(f_, *emb_, l.toks[j], hrow_.data() + rows*E);
            }
            tab.last[group] = rows - 1;
            tab.dst[group++] = l.index;
        }
        // hxn_ is scratch until hc_pre; consume all sources before the scatter.
        float *input = hxn_.as<float>();
        k_draft_gather<<<dim3((HW+255)/256,rows),256,0,st_>>>(tab,input,HW);
        mtp_upload(hrow_.data(),rows);
        k_mtp_cat<256><<<dim3(c_.hc,rows),256,0,st_>>>(mtpe_.as<float>(),Vv(nx+"enorm.weight"),
            input,Vv(nx+"hnorm.weight"),cat_.as<float>(),E,c_.eps);
        const int nc = rows*c_.hc;
        for (int r = 0; r < nc; r += NMAX)
            mv(nx+"eh_proj.weight",cat_.as<float>() + r*2*E,2*E,hres_.as<float>() + r*E,std::min(NMAX,nc-r));
        HcCols cols(mv_cols_,std::max((int)NMAX,rows)), hc(hcc_,q4_hc_cv());
        hc_pre(L(il,"hc_attn_"),hres_.as<float>(),rows,true);
        q4_attn_b(il,slots,rows,offsets);
        hc_pre(L(il,"hc_ffn_"),hres_.as<float>(),rows,true,t_.as<float>());
        layer_moe(il,rows);
        k_draft_last<<<dim3((E+255)/256,c_.hc,group),256,0,st_>>>(tab,hres_.as<float>(),
            t_.as<float>(),q4_inj(),hcat(),E);
    }
    use_slot(original);
    if (check) {
        std::vector<float> got((size_t)VerifyBatch::max_slots * HW);
        G9_CK(hipMemcpyAsync(got.data(),hcat(),got.size()*sizeof(float),hipMemcpyDeviceToHost,st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int i = 0; i < count; ++i) {
            const auto &l = lanes[i];
            if (memcmp(got.data()+l.index*HW,reference.data()+i*HW,HW*sizeof(float)))
                throw std::runtime_error("Qwen4 packed MTP residual mismatch in slot " + std::to_string(l.slot));
        }
    }
    static const int hit = fprintf(stderr,"Qwen4 packed MTP drafts: %d slots, %d floats/slot, serial check %s\n",
                                    count,HW,check ? "passed" : "off");
    (void)hit;
    return true;
}
