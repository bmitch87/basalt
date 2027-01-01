#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
bool mistral5_deq_experts_mxfp4_hw(int ggml_type, const unsigned long long* ptrs, size_t mat_off, int n_exp,
                                   int64_t n_rows, int64_t n_cols, void* dst, size_t dst_stride, void* stream);
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

namespace {
void* g_tail_xq = nullptr;
size_t g_tail_xq_cap = 0;

struct MxDeqScratch {
    cudaStream_t deq_st = nullptr;
    cudaEvent_t ev_stage = nullptr;
    cudaEvent_t ev_deq[2] = {nullptr, nullptr};
    cudaEvent_t ev_gemm[2] = {nullptr, nullptr};
    uint8_t* d_w[2] = {nullptr, nullptr};
    size_t d_w_cap = 0;
    // Fallback host/device bounds when VRAM is too tight for dedicated d_w[2] slabs.
    int32_t* h_bounds = nullptr;
    int32_t* h_b_loc = nullptr;
    int32_t* d_b_loc = nullptr;
    int ne_cap = 0;
    enum { kSlots = 64 };

    void ensure_sync() {
        if (!deq_st) {
            if (cudaStreamCreateWithFlags(&deq_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_stage, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_deq[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_deq[1], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_gemm[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_gemm[1], cudaEventDisableTiming) != cudaSuccess)
                throw std::runtime_error("mistral5 prompt mx-deq: stream/event create failed");
        }
    }
    bool ensure_w(size_t each_bytes, uint64_t floor_b) {
        if (each_bytes <= d_w_cap && d_w[0] && d_w[1]) return true;
        release_w();
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const uint64_t need = 2ull * each_bytes;
        if (free_b <= floor_b || need > free_b - floor_b) return false;
        if (cudaMalloc(&d_w[0], each_bytes) != cudaSuccess ||
            cudaMalloc(&d_w[1], each_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release_w();
            return false;
        }
        d_w_cap = each_bytes;
        return true;
    }
    void release_w() {
        if (deq_st) cudaStreamSynchronize(deq_st);
        if (d_w[0]) { cudaFree(d_w[0]); d_w[0] = nullptr; }
        if (d_w[1]) { cudaFree(d_w[1]); d_w[1] = nullptr; }
        d_w_cap = 0;
    }
    void ensure_fallback(int ne) {
        if (ne > ne_cap) {
            if (h_bounds) cudaFreeHost(h_bounds);
            if (h_b_loc) cudaFreeHost(h_b_loc);
            if (d_b_loc) cudaFree(d_b_loc);
            ne_cap = ne;
            const size_t stride = (size_t) (ne_cap + 1) * sizeof(int32_t);
            if (cudaHostAlloc((void**) &h_bounds, stride, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**) &h_b_loc, stride * kSlots, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_b_loc, stride * kSlots) != cudaSuccess)
                throw std::runtime_error("mistral5 prompt mx-deq: bounds alloc failed");
        }
    }
};

MxDeqScratch g_mx_deq;
}  // namespace

void release_mx_deq_scratch() { g_mx_deq.release_w(); }

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int LT = g.n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    if (rows * g.n_used <= bk::kPlanMaxPairs) {
        bool all_mxfp4 = true;
        for (const ExpertLayer& el : m_.pack().experts)
            if (el.gu_type != 39 || el.d_type != 39) all_mxfp4 = false;
        if (!all_mxfp4) {
            const size_t need = (size_t) rows * (size_t) (LT / 32) * 36u;
            if (need > g_tail_xq_cap) {
                if (g_tail_xq) cudaFree(g_tail_xq);
                g_tail_xq_cap = need;
                if (cudaMalloc(&g_tail_xq, g_tail_xq_cap) != cudaSuccess)
                    throw std::runtime_error("mistral5 prompt tail: q8_1 alloc failed");
            }
            bk::quantize_q8_1_rows(lat, rows, LT, g_tail_xq, st);
        }
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (!lat_ready) quantize_latent(lat, rows, st);
    if (staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);

    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    if (el.gu_type != 39 || el.d_type != 39) {
        const int LT = g.n_latent, F = g.n_ff_exp, k = g.n_used;
        auto align256 = [](size_t b) { return (b + 255) & ~(size_t) 255; };
        const size_t avail = ExpertBufs::hidden_bytes(g, rows_);
        // For small tail chunks (rows * k <= kPlanMaxPairs), skip the 93 GB MXFP8 expansion and read
        // the compressed experts directly once via native_expert_grouped (saves ~100+ ms on the tail chunk).
        const int pairs = rows * k;
        if (pairs <= bk::kPlanMaxPairs && g_tail_xq && std::getenv("BASALT_M5_NO_NATIVE_TAIL") == nullptr) {
            bk::NativeExpertLayout Ll = bk::native_expert_layout(el.gu_type, el.d_type, LT, F);
            bk::native_expert_gateless(Ll, g.clamp);
            const size_t off_start = align256((size_t) pairs * sizeof(unsigned long long));
            const size_t off_ng = off_start + align256((size_t) (pairs + 2) * sizeof(int32_t));
            const size_t off_scr = off_ng + 256;
            const size_t need = off_scr + bk::native_expert_scratch_bytes(Ll, pairs);
            if (need <= avail) {
                uint8_t* base = static_cast<uint8_t*>(eb_.xq_h);
                auto* grp_ptr = reinterpret_cast<unsigned long long*>(base);
                auto* grp_start = reinterpret_cast<int32_t*>(base + off_start);
                auto* ng = reinterpret_cast<int32_t*>(base + off_ng);
                void* scr = base + off_scr;
                bk::moe_plan(ids, rows, k, NE,
                             reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                             grp_ptr, grp_start, ng, eb_.dst, eb_.tok, st);
                static const bool prof_t = std::getenv("BASALT_M5_MX_PROF") != nullptr;
                static double t_nat = 0;
                static int n_nat = 0;
                cudaEvent_t te0 = nullptr, te1 = nullptr;
                if (prof_t) { cudaEventCreate(&te0); cudaEventCreate(&te1); cudaEventRecord(te0, st); }
                bk::native_expert_grouped(Ll, grp_ptr, grp_start, ng, eb_.dst, eb_.tok,
                                          std::min(pairs, NE), pairs, g_tail_xq, scr, out, st,
                                          std::min(pairs, NE));
                if (prof_t) {
                    cudaEventRecord(te1, st);
                    cudaEventSynchronize(te1);
                    float d = 0;
                    cudaEventElapsedTime(&d, te0, te1);
                    t_nat += d;
                    ++n_nat;
                    cudaEventDestroy(te0);
                    cudaEventDestroy(te1);
                    if (l + 1 == g.n_moe) {
                        basalt::log::info("basalt mistral5", "NATIVE-TAIL PROF (%d calls, rows=%d): TOTAL=%.1fms",
                                          n_nat, rows, t_nat);
                        t_nat = 0;
                        n_nat = 0;
                    }
                }
                if (l == 0) pass_rows_ += rows;
                if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ &&
                    cudaEventRecord(pass_ev_[1], st) == cudaSuccess)
                    timed_rows_ = pass_rows_;
                if (staging_ && !hold_) {
                    cudaEventRecord(done_[l % banks_], st);
                    if (l + 1 < g.n_moe) {
                        std::string err;
                        if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
                    }
                }
                return;
            }
        }
        // Non-MXFP4 GGUF expert layer: dequantize L2-resident batches of experts into double-buffered
        // block_mxfp8 slabs on a dedicated stream overlapped with FP8 block-scaled tensor cores on `st`,
        // with zero host synchronization and full eb_.xq_h for relu2 activations.
        MxDeqScratch& ms = g_mx_deq;
        static const bool use_w4_env = [] {
            const char* s = std::getenv("BASALT_M5_MX_W4");
            return !s || std::atoi(s) != 0;
        }();
        // Default W4A8 on <=3-bit IQ quants (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S) where +0.01 PPL is negligible
        // and 4-bit staging boosts prefill +13-19%; 4-bit+ quants stay on lossless MXFP8.
        const bool use_w4 = use_w4_env &&
                            (el.gu_type == 16 || el.gu_type == 17 || el.gu_type == 18 || el.gu_type == 19 ||
                             el.gu_type == 21 || el.gu_type == 22 || el.gu_type == 29) &&
                            (el.d_type == 16 || el.d_type == 17 || el.d_type == 18 || el.d_type == 19 ||
                             el.d_type == 21 || el.d_type == 22 || el.d_type == 29);
        static const int target_nb_env = [] {
            const char* s = std::getenv("BASALT_M5_MX_NB");
            const int v = s ? std::atoi(s) : 0;
            return v >= 1 && v <= 256 ? v : 0;
        }();
        // Default nb = 12 -> 2 * 12 * 3.24 MiB = 77.7 MiB total (fits cleanly in 96 MB L2 cache).
        const int target_nb = target_nb_env ? target_nb_env : (use_w4 ? 64 : 12);
        const size_t mat_bytes = use_w4 ? (size_t) F * (size_t) (LT / 32) * 17u
                                        : (size_t) F * (size_t) (LT / 128) * 132u;
        const size_t kStride = align256(mat_bytes);
        const uint64_t floor_b = m_.tier() ? m_.tier()->free_floor() : 0;

        int dbl_nb = target_nb;
        bool use_dbl = false;
        while (dbl_nb >= 4) {
            if (ms.ensure_w(align256((size_t) dbl_nb * kStride), floor_b)) {
                use_dbl = true;
                break;
            }
            dbl_nb /= 2;
        }

        if (use_dbl) {
            ms.ensure_sync();
            bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
            cudaEventRecord(ms.ev_stage, st);
            cudaStreamWaitEvent(ms.deq_st, ms.ev_stage, 0);

            const auto launch_deq = [&](int ty, const void* const* ptrs, int e0, int nb, int r_out, int c_in,
                                        uint8_t* dst, cudaStream_t s) {
                if (use_w4) {
                    mistral5_deq_experts_mxfp4_hw(ty, reinterpret_cast<const unsigned long long*>(ptrs + e0),
                                                  0, nb, r_out, c_in, dst, kStride, s);
                } else {
                    bk::iq_dequant_experts_mxfp8(ty, reinterpret_cast<const unsigned long long*>(ptrs + e0),
                                                 0, nb, r_out, c_in, dst, kStride, s);
                }
            };

            const void* const* up_l = up_ptrs_ + (size_t) l * NE;
            const void* const* dn_l = dn_ptrs_ + (size_t) l * NE;
            const int n_batches = (NE + dbl_nb - 1) / dbl_nb;
            const int64_t max_pairs = (int64_t) rows * k;

            // Prime batch 0 up-weights on deq_st.
            launch_deq(el.gu_type, up_l, 0, std::min(dbl_nb, NE), F, LT, ms.d_w[0], ms.deq_st);
            cudaEventRecord(ms.ev_deq[0], ms.deq_st);

            for (int b = 0; b < n_batches; ++b) {
                const int e0 = b * dbl_nb;
                const int nb = std::min(dbl_nb, NE - e0);
                const int32_t* bnd = eb_.bounds + e0;

                if (use_w4) mx::plan_blocks_w4(bnd, nb, eb_.blk, st);
                else        mx::plan_blocks(bnd, nb, eb_.blk, st);

                // Overlap batch b down-dequant into d_w[1] while up(b) runs on st.
                if (b > 0) cudaStreamWaitEvent(ms.deq_st, ms.ev_gemm[1], 0);
                launch_deq(el.d_type, dn_l, e0, nb, LT, F, ms.d_w[1], ms.deq_st);
                cudaEventRecord(ms.ev_deq[1], ms.deq_st);

                cudaStreamWaitEvent(st, ms.ev_deq[0], 0);
                mx::Product up;
                up.base = ms.d_w[0];
                up.stride = kStride;
                up.w_rows = F;
                up.w_cols = LT;
                up.n = nb;
                up.act = route_act_;
                up.act_rows = rows;
                up.bounds = bnd;
                up.blk_off = eb_.blk;
                up.blocks = use_w4 ? mx::max_blocks_w4(max_pairs, nb) : mx::max_blocks(max_pairs, nb);
                up.w_mxfp4 = use_w4;
                up.ids = eb_.tok;
                up.relu2_act = eb_.xq_h;
                up.relu2_rows = max_pairs;
                up.relu2_cap = g.clamp;
                mx::run(up, st);
                cudaEventRecord(ms.ev_gemm[0], st);

                // Overlap batch b+1 up-dequant into d_w[0] while dn(b) runs on st.
                if (b + 1 < n_batches) {
                    const int e_next = (b + 1) * dbl_nb;
                    const int nb_next = std::min(dbl_nb, NE - e_next);
                    cudaStreamWaitEvent(ms.deq_st, ms.ev_gemm[0], 0);
                    launch_deq(el.gu_type, up_l, e_next, nb_next, F, LT, ms.d_w[0], ms.deq_st);
                    cudaEventRecord(ms.ev_deq[0], ms.deq_st);
                }

                cudaStreamWaitEvent(st, ms.ev_deq[1], 0);
                mx::Product dn;
                dn.base = ms.d_w[1];
                dn.stride = kStride;
                dn.w_rows = LT;
                dn.w_cols = F;
                dn.n = nb;
                dn.act = eb_.xq_h;
                dn.act_rows = max_pairs;
                dn.bounds = bnd;
                dn.blk_off = eb_.blk;
                dn.blocks = use_w4 ? mx::max_blocks_w4(max_pairs, nb) : mx::max_blocks(max_pairs, nb);
                dn.w_mxfp4 = use_w4;
                dn.dst_ids = eb_.dst;
                dn.dst = out;
                dn.ld_dst = LT;
                mx::run(dn, st);
                if (b + 1 < n_batches) cudaEventRecord(ms.ev_gemm[1], st);
            }
        } else {
            // Low-VRAM fallback: carve single w_buf + relu2_buf out of eb_.xq_h.
            const int max_nb_by_mem = (int) ((avail / 2) / kStride);
            const int nb_cap = std::max(1, std::min(target_nb, max_nb_by_mem));
            if ((size_t) nb_cap * kStride + align256(mx::act_bytes(1, F)) > avail)
                throw std::runtime_error("mistral5 prompt mx-deq: scratch exceeds hidden_bytes");

            uint8_t* w_buf = static_cast<uint8_t*>(eb_.xq_h);
            const size_t w_buf_bytes = align256((size_t) nb_cap * kStride);
            uint8_t* relu2_buf = w_buf + w_buf_bytes;
            const size_t relu2_cap = avail - w_buf_bytes;

            ms.ensure_fallback(NE);
            bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
            cudaMemcpyAsync(ms.h_bounds, eb_.bounds, (size_t) (NE + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess)
                throw std::runtime_error("mistral5 prompt mx-deq: bounds sync failed");

            int slot_i = 0;
            for (int e0 = 0; e0 < NE;) {
                if (ms.h_bounds[e0] == ms.h_bounds[e0 + 1]) { ++e0; continue; }
                int e1 = e0;
                while (e1 < NE && e1 - e0 < nb_cap) {
                    const int next_cnt = ms.h_bounds[e1 + 1] - ms.h_bounds[e0];
                    if (e1 > e0 && mx::act_bytes(next_cnt, F) > relu2_cap) break;
                    ++e1;
                }
                const int r_start = ms.h_bounds[e0];
                const int cnt = ms.h_bounds[e1] - r_start;
                const int nb = e1 - e0;
                if (cnt > 0) {
                    if (mx::act_bytes(cnt, F) > relu2_cap)
                        throw std::runtime_error("mistral5 prompt mx-deq: single expert exceeded relu2 scratch");
                    if (slot_i > 0 && slot_i % MxDeqScratch::kSlots == 0) cudaStreamSynchronize(st);
                    const int sidx = slot_i % MxDeqScratch::kSlots;
                    int32_t* h_bl = ms.h_b_loc + (size_t) sidx * (NE + 1);
                    int32_t* d_bl = ms.d_b_loc + (size_t) sidx * (NE + 1);
                    for (int j = 0; j <= nb; ++j) h_bl[j] = ms.h_bounds[e0 + j] - r_start;
                    cudaMemcpyAsync(d_bl, h_bl, (size_t) (nb + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                    if (use_w4) mx::plan_blocks_w4(d_bl, nb, eb_.blk, st);
                    else        mx::plan_blocks(d_bl, nb, eb_.blk, st);

                    if (use_w4) {
                        mistral5_deq_experts_mxfp4_hw(
                            el.gu_type, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE + e0),
                            0, nb, F, LT, w_buf, kStride, st);
                    } else {
                        bk::iq_dequant_experts_mxfp8(el.gu_type,
                                                     reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE + e0),
                                                     0, nb, F, LT, w_buf, kStride, st);
                    }

                    mx::Product up;
                    up.base = w_buf;
                    up.stride = kStride;
                    up.w_rows = F;
                    up.w_cols = LT;
                    up.n = nb;
                    up.act = route_act_;
                    up.act_rows = rows;
                    up.bounds = d_bl;
                    up.blk_off = eb_.blk;
                    up.blocks = use_w4 ? mx::max_blocks_w4(cnt, nb) : mx::max_blocks(cnt, nb);
                    up.w_mxfp4 = use_w4;
                    up.ids = eb_.tok + r_start;
                    up.relu2_act = relu2_buf;
                    up.relu2_rows = cnt;
                    up.relu2_cap = g.clamp;
                    mx::run(up, st);

                    if (use_w4) {
                        mistral5_deq_experts_mxfp4_hw(
                            el.d_type, reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE + e0),
                            0, nb, LT, F, w_buf, kStride, st);
                    } else {
                        bk::iq_dequant_experts_mxfp8(el.d_type,
                                                     reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE + e0),
                                                     0, nb, LT, F, w_buf, kStride, st);
                    }

                    mx::Product dn;
                    dn.base = w_buf;
                    dn.stride = kStride;
                    dn.w_rows = LT;
                    dn.w_cols = F;
                    dn.n = nb;
                    dn.act = relu2_buf;
                    dn.act_rows = cnt;
                    dn.bounds = d_bl;
                    dn.blk_off = eb_.blk;
                    dn.blocks = use_w4 ? mx::max_blocks_w4(cnt, nb) : mx::max_blocks(cnt, nb);
                    dn.w_mxfp4 = use_w4;
                    dn.dst_ids = eb_.dst + r_start;
                    dn.dst = out;
                    dn.ld_dst = LT;
                    mx::run(dn, st);
                    ++slot_i;
                }
                e0 = e1;
            }
        }
    } else {
        const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    }
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
