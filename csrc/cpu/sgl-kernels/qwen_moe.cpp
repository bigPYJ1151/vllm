// Qwen-style sparse MoE block for CPU, as one op: router, softmax top-k,
// block-FP8 routed experts, and the sigmoid-gated shared expert added on top.
//
// Replaces the per-layer graph glue around fused_experts_cpu (router top-k
// softmax, the shared expert's SiLU-and-mul, gate and add) and runs the
// router and shared-expert projections as packed GEMVs. BF16 rounding follows
// the PyTorch path: the router weights and every intermediate output are
// rounded to BF16.

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "common.h"
#include "packed_linear.h"
#include "vec.h"

// Defined in csrc/cpu/sgl-kernels/moe.cpp.
void fused_experts_cpu(at::Tensor& out, at::Tensor& hidden_states,
                       at::Tensor& w1, at::Tensor& w2, at::Tensor& topk_weights,
                       at::Tensor& topk_ids, int64_t moe_comp_method,
                       const std::optional<at::Tensor>& w1_scale,
                       const std::optional<at::Tensor>& w2_scale,
                       const std::optional<at::Tensor>& w1_zero,
                       const std::optional<at::Tensor>& w2_zero,
                       const std::optional<at::Tensor>& a1_scale,
                       const std::optional<std::vector<int64_t>> block_size,
                       const std::optional<at::Tensor>& w1_bias,
                       const std::optional<at::Tensor>& w2_bias,
                       const std::optional<double>& alpha,
                       const std::optional<double>& limit, bool is_vnni,
                       int64_t act_method);

namespace {

using packed_linear::load_bf16x16;
using packed_linear::project;
using packed_linear::store_bf16x16;
using fVec = at::vec::Vectorized<float>;

constexpr int64_t kFp8W8A16 = 2;
constexpr int64_t kSiluAndMul = 0;

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<at::BFloat16>(v));
}

inline __m512 round_bf16(__m512 v) {
  return CVT_BF16_TO_FP32((__m256i)_mm512_cvtneps_pbh(v));
}

inline fVec sigmoid(const fVec& x) {
  return fVec(1.f) / (fVec(1.f) + x.neg().exp());
}

// Top-k of each logits row, weighted by a softmax over the selected logits.
void softmax_topk(const at::BFloat16* logits, int64_t tokens,
                  int64_t num_experts, int64_t top_k, float* topk_weights,
                  int32_t* topk_ids) {
  at::parallel_for(0, tokens, 1, [&](int64_t begin, int64_t end) {
    std::vector<int32_t> order(num_experts);
    for (int64_t t = begin; t < end; ++t) {
      const at::BFloat16* row = logits + t * num_experts;
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                        [&](int32_t a, int32_t b) {
                          const float va = static_cast<float>(row[a]);
                          const float vb = static_cast<float>(row[b]);
                          return va > vb || (va == vb && a < b);
                        });
      float* weights = topk_weights + t * top_k;
      const float max_logit = static_cast<float>(row[order[0]]);
      float sum = 0.f;
      for (int64_t i = 0; i < top_k; ++i) {
        weights[i] = std::exp(static_cast<float>(row[order[i]]) - max_logit);
        sum += weights[i];
      }
      for (int64_t i = 0; i < top_k; ++i) {
        weights[i] = round_bf16(weights[i] / sum);
        topk_ids[t * top_k + i] = order[i];
      }
    }
  });
}

// act[t, :] = silu(gate_up[t, :I]) * gate_up[t, I:].
void silu_and_mul(const at::BFloat16* gate_up, at::BFloat16* act,
                  int64_t tokens, int64_t inter) {
  const int64_t chunks = inter / 16;
  at::parallel_for(0, tokens * chunks, 64, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / chunks;
      const int64_t c = task % chunks * 16;
      const fVec g(load_bf16x16(gate_up + t * 2 * inter + c));
      const fVec u(load_bf16x16(gate_up + t * 2 * inter + inter + c));
      store_bf16x16(act + t * inter + c, __m512(g * sigmoid(g) * u));
    }
  });
}

// out[t, :] += sigmoid(x[t, :] . gate_weight) * shared[t, :].
void add_gated(const at::BFloat16* x, const at::BFloat16* gate_weight,
               const at::BFloat16* shared, at::BFloat16* out, int64_t tokens,
               int64_t hidden) {
  at::parallel_for(0, tokens, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      __m512 dot = _mm512_setzero_ps();
      for (int64_t c = 0; c < hidden; c += 16) {
        dot = _mm512_fmadd_ps(load_bf16x16(x + t * hidden + c),
                              load_bf16x16(gate_weight + c), dot);
      }
      const float logit = round_bf16(_mm512_reduce_add_ps(dot));
      const __m512 gate =
          _mm512_set1_ps(round_bf16(1.f / (1.f + std::exp(-logit))));
      for (int64_t c = 0; c < hidden; c += 16) {
        const int64_t offset = t * hidden + c;
        const __m512 gated =
            round_bf16(_mm512_mul_ps(load_bf16x16(shared + offset), gate));
        store_bf16x16(out + offset,
                      _mm512_add_ps(load_bf16x16(out + offset), gated));
      }
    }
  });
}

}  // namespace

// x: [T, H]. router_weight, shared_gate_up ([2I, H]) and shared_down ([H, I])
// are packed by convert_weight_packed; shared_gate is the plain [1, H] gate.
// w13, w2 and their scales are the block-FP8 experts as prepared for
// fused_experts_cpu. Returns [T, H] (a partial sum under tensor parallelism).
at::Tensor qwen_moe_cpu(const at::Tensor& x, const at::Tensor& router_weight,
                        at::Tensor& w13, at::Tensor& w2,
                        const at::Tensor& w13_scale, const at::Tensor& w2_scale,
                        std::vector<int64_t> block_size, int64_t top_k,
                        const std::optional<at::Tensor>& shared_gate_up,
                        const std::optional<at::Tensor>& shared_down,
                        const std::optional<at::Tensor>& shared_gate) {
  CHECK_INPUT(x);
  CHECK_DIM(2, x);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "qwen_moe_cpu: expects BF16");
  const int64_t tokens = x.size(0);
  const int64_t hidden = x.size(1);
  TORCH_CHECK(hidden % 16 == 0, "qwen_moe_cpu: hidden size must be 16-aligned");
  const bool has_shared = shared_gate_up.has_value();
  TORCH_CHECK(has_shared == shared_down.has_value() &&
                  has_shared == shared_gate.has_value(),
              "qwen_moe_cpu: pass all shared-expert weights or none");
  if (tokens == 0) {
    return at::empty_like(x);
  }

  const at::Tensor logits = project(x, router_weight);
  const int64_t num_experts = logits.size(1);
  at::Tensor topk_weights =
      at::empty({tokens, top_k}, x.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({tokens, top_k}, x.options().dtype(at::kInt));
  softmax_topk(logits.data_ptr<at::BFloat16>(), tokens, num_experts, top_k,
               topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>());

  at::Tensor out = at::empty_like(x);
  at::Tensor hidden_states = x;
  fused_experts_cpu(out, hidden_states, w13, w2, topk_weights, topk_ids,
                    kFp8W8A16, w13_scale, w2_scale, std::nullopt, std::nullopt,
                    std::nullopt, block_size, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, /*is_vnni=*/true, kSiluAndMul);
  if (!has_shared) {
    return out;
  }

  const at::Tensor gate_up = project(x, shared_gate_up.value());
  const int64_t inter = gate_up.size(1) / 2;
  TORCH_CHECK(inter % 16 == 0,
              "qwen_moe_cpu: shared expert size must be 16-aligned");
  at::Tensor act = at::empty({tokens, inter}, x.options());
  silu_and_mul(gate_up.data_ptr<at::BFloat16>(), act.data_ptr<at::BFloat16>(),
               tokens, inter);
  const at::Tensor shared = project(act, shared_down.value());
  CHECK_EQ(shared_gate.value().numel(), hidden);
  add_gated(x.data_ptr<at::BFloat16>(),
            shared_gate.value().data_ptr<at::BFloat16>(),
            shared.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
            tokens, hidden);
  return out;
}
