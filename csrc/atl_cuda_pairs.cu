// Second-generation anchored pair kernels (CUDA).  Same sums as ats_pair_fwd/bwd in atl_cuda.cu, organised for the GPU:
//   * sources packed as float4 (y_x, y_y, v_x, v_y): one aligned 16-byte load per candidate, contiguous per cell row
//   * no per-pair self test: the self term (dt = 0, gradient 0) is subtracted analytically in the forward pass
//   * each cell row is clipped to the search disc (cells of about r/2)
//   * two velocity tiers, so the fastest 1% of events do not widen everybody else's search radius
//   * anchors arrive sorted by cell (neighbouring threads share cache lines)
//   * the backward pass is source-centric (no atomics); the caller reduces source copies to events
#include "atl_ops.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace atl {
namespace cuda {
namespace {

struct Args2 {
  const float4* SRC;
  const float *ST, *AXY, *AT, *SC;
  const int64_t *CS, *AG;
  int64_t S, GH, GW;
  float h, tau, cut, ox, oy, c, rs, rf;
  const float* SW;     // per-source weight, or null: unweighted, no frame test
  float W, H;
};

// Theorem F1: a source counts 1/exposure while its transported position lies in the frame
__device__ __forceinline__ float src_weight(const Args2& a, int64_t k, float x, float y) {
  if (!a.SW) return 1.f;
  return (x >= -0.5f && x < a.W - 0.5f && y >= -0.5f && y < a.H - 0.5f) ? __ldg(a.SW + k) : 0.f;
}

template <bool CHECK_TAU, typename Visit>
__device__ __forceinline__ void for_each_pair2(int64_t i, const Args2& a, Visit&& visit) {
  const float xi = a.AXY[2 * i], yi = a.AXY[2 * i + 1], ti = a.AT[i];
  const int64_t g = a.AG[i];
  const float dtc = ti - a.SC[g % a.S];
  const float r2max = a.cut * a.cut * a.h * a.h, inv2h2 = 1.f / (2.f * a.h * a.h), invc = 1.f / a.c;
  for (int tier = 0; tier < 2; ++tier) {
    const float r = tier ? a.rf : a.rs;
    const int64_t base = (g * 2 + tier) * a.GH * a.GW;
    const int cy0 = max((int)floorf((yi - r - a.oy) * invc), 0);
    const int cy1 = min((int)floorf((yi + r - a.oy) * invc), (int)a.GH - 1);
    for (int cy = cy0; cy <= cy1; ++cy) {
      const float lo = a.oy + (float)cy * a.c;
      const float dy = fmaxf(fmaxf(lo - yi, yi - (lo + a.c)), 0.f);
      const float hw2 = r * r - dy * dy;
      if (hw2 < 0.f) continue;
      const float hw = sqrtf(hw2);
      const int cx0 = max((int)floorf((xi - hw - a.ox) * invc), 0);
      const int cx1 = min((int)floorf((xi + hw - a.ox) * invc), (int)a.GW - 1);
      if (cx1 < cx0) continue;
      const int64_t row = base + cy * a.GW;
      const int64_t k1 = __ldg(a.CS + row + cx1 + 1);
      for (int64_t k = __ldg(a.CS + row + cx0); k < k1; ++k) {
        float dt = 0.f;
        if (CHECK_TAU) {
          dt = ti - __ldg(a.ST + k);
          if (fabsf(dt) > a.tau) continue;
        }
        const float4 s = __ldg(a.SRC + k);
        const float rx = xi - (s.x + s.z * dtc);
        const float ry = yi - (s.y + s.w * dtc);
        const float d2 = rx * rx + ry * ry;
        if (d2 > r2max) continue;
        visit(k, rx, ry, __expf(-d2 * inv2h2));
      }
    }
  }
}

template <bool CHECK_TAU>
__global__ void k_ats2_fwd(Args2 a, const float* __restrict__ SELF, const float* __restrict__ SELFW, float* O, int64_t M) {
  const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= M) return;
  float acc = 0.f;
  for_each_pair2<CHECK_TAU>(i, a, [&](int64_t k, float rx, float ry, float kern) {
    acc += kern * src_weight(a, k, a.AXY[2 * i] - rx, a.AXY[2 * i + 1] - ry);
  });
  // the anchor's own event is one of the sources (dt = 0); remove it
  const float rx = a.AXY[2 * i] - SELF[2 * i], ry = a.AXY[2 * i + 1] - SELF[2 * i + 1];
  const float d2 = rx * rx + ry * ry;
  if (d2 <= a.cut * a.cut * a.h * a.h) acc -= (SELFW ? SELFW[i] : 1.f) * __expf(-d2 / (2.f * a.h * a.h));
  O[i] = fmaxf(acc, 0.f);
}

// Backward, source-centric: each sorted source copy gathers d/dv from the anchors of its slice that can reach it.
// |x_a - x_j - v_j (t_a - t_j)| <= cut h  implies  |x_a - y_j| <= cut h + |v_j| delta/2, so every source searches its
// own radius.  One plain write per source: no atomics.  ANC = (x, y, t, dL/dS), sorted by (slice grid, cy, cx).
__global__ void k_ats2_bwd(Args2 a, const float4* __restrict__ ANC, const int64_t* __restrict__ ACS,
                           const int32_t* __restrict__ SG, float* GS, int64_t Ns, float invh2, float half_delta) {
  const int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (k >= Ns) return;
  const float4 s = __ldg(a.SRC + k);
  const float ts = __ldg(a.ST + k);
  const int64_t g = __ldg(SG + k);
  const float cs = a.SC[g % a.S];
  const float R = a.cut * a.h, r2max = R * R, inv2h2 = 1.f / (2.f * a.h * a.h), invc = 1.f / a.c;
  const float r = R + sqrtf(s.z * s.z + s.w * s.w) * half_delta + 1e-2f;
  float gx = 0.f, gy = 0.f;
  const int cy0 = max((int)floorf((s.y - r - a.oy) * invc), 0);
  const int cy1 = min((int)floorf((s.y + r - a.oy) * invc), (int)a.GH - 1);
  for (int cy = cy0; cy <= cy1; ++cy) {
    const float lo = a.oy + (float)cy * a.c;
    const float dyc = fmaxf(fmaxf(lo - s.y, s.y - (lo + a.c)), 0.f);
    const float hw2 = r * r - dyc * dyc;
    if (hw2 < 0.f) continue;
    const float hw = sqrtf(hw2);
    const int cx0 = max((int)floorf((s.x - hw - a.ox) * invc), 0);
    const int cx1 = min((int)floorf((s.x + hw - a.ox) * invc), (int)a.GW - 1);
    if (cx1 < cx0) continue;
    const int64_t row = (g * a.GH + cy) * a.GW;
    const int64_t i1 = __ldg(ACS + row + cx1 + 1);
    for (int64_t i = __ldg(ACS + row + cx0); i < i1; ++i) {
      const float4 q = __ldg(ANC + i);
      const float dt = q.z - ts;
      if (fabsf(dt) > a.tau) continue;
      const float rx = q.x - (s.x + s.z * (q.z - cs));
      const float ry = q.y - (s.y + s.w * (q.z - cs));
      const float d2 = rx * rx + ry * ry;
      if (d2 > r2max) continue;
      const float f = q.w * __expf(-d2 * inv2h2) * dt * invh2 * src_weight(a, k, q.x - rx, q.y - ry);
      gx += f * rx;
      gy += f * ry;
    }
  }
  GS[2 * k] = gx;
  GS[2 * k + 1] = gy;
}

inline Args2 make_args2(torch::Tensor src, torch::Tensor st, torch::Tensor cs, torch::Tensor axy, torch::Tensor at,
                        torch::Tensor ag, torch::Tensor sc, int64_t S, int64_t GH, int64_t GW,
                        const std::vector<double>& p) {
  Args2 a;
  a.SRC = reinterpret_cast<const float4*>(src.data_ptr<float>());
  a.ST = st.data_ptr<float>(); a.AXY = axy.data_ptr<float>(); a.AT = at.data_ptr<float>(); a.SC = sc.data_ptr<float>();
  a.CS = cs.data_ptr<int64_t>(); a.AG = ag.data_ptr<int64_t>(); a.S = S; a.GH = GH; a.GW = GW;
  a.h = (float)p[0]; a.tau = (float)p[1]; a.cut = (float)p[2]; a.ox = (float)p[3]; a.oy = (float)p[4];
  a.c = (float)p[5]; a.rs = (float)p[6]; a.rf = (float)p[7];
  return a;
}

constexpr int kT = 128;
inline int blocks2(int64_t n) { return (int)((n + kT - 1) / kT); }

}  // namespace

torch::Tensor ats2_pair_fwd(torch::Tensor src, torch::Tensor st, torch::Tensor cs, torch::Tensor axy, torch::Tensor at,
                            torch::Tensor ag, torch::Tensor self_xy, torch::Tensor sc, int64_t S, int64_t GH,
                            int64_t GW, std::vector<double> p,
                            torch::Tensor sw, torch::Tensor selfw) {
  const c10::cuda::OptionalCUDAGuard guard(axy.device());
  const int64_t M = axy.size(0);
  auto out = torch::zeros({M}, axy.options());
  if (!M) return out;
  Args2 a = make_args2(src, st, cs, axy, at, ag, sc, S, GH, GW, p);
  const float* selfwp = nullptr;
  a.SW = nullptr;
  if (sw.numel()) { a.SW = sw.data_ptr<float>(); a.W = (float)p[8]; a.H = (float)p[9]; selfwp = selfw.data_ptr<float>(); }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (p[1] >= 1.0)   // all event times lie in [0, 1]: the lag window cannot exclude anything
    k_ats2_fwd<false><<<blocks2(M), kT, 0, stream>>>(a, self_xy.data_ptr<float>(), selfwp, out.data_ptr<float>(), M);
  else
    k_ats2_fwd<true><<<blocks2(M), kT, 0, stream>>>(a, self_xy.data_ptr<float>(), selfwp, out.data_ptr<float>(), M);
  return out;
}

torch::Tensor ats2_pair_bwd(torch::Tensor anc, torch::Tensor acs, torch::Tensor sg, torch::Tensor src, torch::Tensor st,
                            torch::Tensor sc, int64_t S, int64_t GH, int64_t GW, std::vector<double> p,
                            torch::Tensor sw) {
  const c10::cuda::OptionalCUDAGuard guard(src.device());
  const int64_t Ns = src.size(0);
  auto gs = torch::zeros({Ns, 2}, src.options());
  if (!Ns || !anc.size(0)) return gs;
  Args2 a{};
  a.SRC = reinterpret_cast<const float4*>(src.data_ptr<float>());
  a.ST = st.data_ptr<float>(); a.SC = sc.data_ptr<float>(); a.S = S; a.GH = GH; a.GW = GW;
  a.h = (float)p[0]; a.tau = (float)p[1]; a.cut = (float)p[2]; a.ox = (float)p[3]; a.oy = (float)p[4];
  a.c = (float)p[5];
  if (sw.numel()) { a.SW = sw.data_ptr<float>(); a.W = (float)p[8]; a.H = (float)p[9]; }
  k_ats2_bwd<<<blocks2(Ns), kT, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      a, reinterpret_cast<const float4*>(anc.data_ptr<float>()), acs.data_ptr<int64_t>(), sg.data_ptr<int32_t>(),
      gs.data_ptr<float>(), Ns, (float)(1.0 / (p[0] * p[0])), (float)(0.5 / (double)S));
  return gs;
}

}  // namespace cuda
}  // namespace atl
