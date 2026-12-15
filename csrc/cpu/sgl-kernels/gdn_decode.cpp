// Decode step of a Qwen-style Gated DeltaNet layer for CPU, as one op.
//
// Replaces the Python glue between the projections and out_proj for pure
// decode or uniform speculative-verify batches: split the projection outputs,
// update the causal-conv state, run the gated delta rule (resuming from and
// recording per-token states when verifying drafts), then the gated RMSNorm
// with z. Matches the PyTorch path in
// vllm/model_executor/layers/mamba/ops/cpu/gdn_attention.py followed by
// RMSNormGated (norm before a SiLU or sigmoid gate, FP32 math).

#include <cmath>

#include "common.h"
#include "vec.h"

// Defined in csrc/cpu/sgl-kernels/conv.cpp and fla.cpp.
at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x, const at::Tensor& conv_states,
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    bool silu_activation, const std::optional<at::Tensor>& num_accepted_tokens,
    const std::optional<at::Tensor>& conv_state_indices, int64_t pad_slot_id,
    bool is_weight_packed);
at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices, const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel, double softplus_beta,
    double softplus_threshold);
at::Tensor fused_sigmoid_gating_delta_rule_update_spec_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& spec_state_indices, const at::Tensor& num_accepted_tokens,
    const at::Tensor& cu_seqlens, bool use_qk_l2norm_in_kernel,
    double softplus_beta, double softplus_threshold);

namespace {

using fVec = at::vec::Vectorized<float>;

inline __m512 load_bf16x16(const at::BFloat16* p) {
  return CVT_BF16_TO_FP32(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

// out[t, h, :] = rmsnorm(x[t, h, :]) * weight * gate(z[t, h, :]) in FP32,
// with gate = sigmoid or SiLU.
void gated_rms_norm(const at::BFloat16* x, const at::BFloat16* z,
                    int64_t z_stride, const at::BFloat16* weight,
                    at::BFloat16* out, int64_t tokens, int64_t heads,
                    int64_t head_dim, float eps, bool sigmoid_gate) {
  at::parallel_for(0, tokens * heads, 0, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / heads;
      const int64_t offset = task % heads * head_dim;
      const at::BFloat16* xr = x + task * head_dim;
      const at::BFloat16* zr = z + t * z_stride + offset;
      at::BFloat16* outr = out + task * head_dim;
      __m512 sum_sq = _mm512_setzero_ps();
      for (int64_t d = 0; d < head_dim; d += 16) {
        const __m512 v = load_bf16x16(xr + d);
        sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
      }
      const __m512 rrms = _mm512_set1_ps(
          1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / head_dim + eps));
      for (int64_t d = 0; d < head_dim; d += 16) {
        const fVec zv(load_bf16x16(zr + d));
        const fVec sigmoid = fVec(1.f) / (fVec(1.f) + zv.neg().exp());
        const __m512 gate = __m512(sigmoid_gate ? sigmoid : zv * sigmoid);
        const __m512 y =
            _mm512_mul_ps(_mm512_mul_ps(load_bf16x16(xr + d), rrms),
                          load_bf16x16(weight + d));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(outr + d),
            (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(y, gate)));
      }
    }
  });
}

}  // namespace

// mixed_qkvz: [T, conv_dim + Hv * V] (q, k, v, z); ba: [T, 2 * Hv] (b, a).
// conv_states: the (slots, state_len, dim) cache; ssm_state: the
// (slots, Hv, V, K) cache, which the kernels read as (slots, Hv, K, V).
// Non-speculative: state_indices [T], cu_seqlens [T + 1], one token per row.
// Speculative: state_indices [R, S], num_accepted_tokens [R] and cu_seqlens
// [R + 1] with every row T / R tokens long. out: [T, Hv * V].
void gdn_decode_cpu(const at::Tensor& mixed_qkvz, const at::Tensor& ba,
                    const at::Tensor& conv_states,
                    const at::Tensor& conv_weight,
                    const std::optional<at::Tensor>& conv_bias,
                    const at::Tensor& A_log, const at::Tensor& dt_bias,
                    at::Tensor& ssm_state, const at::Tensor& state_indices,
                    const std::optional<at::Tensor>& num_accepted_tokens,
                    const at::Tensor& cu_seqlens, const at::Tensor& norm_weight,
                    double eps, bool sigmoid_gate, int64_t num_k_heads,
                    int64_t head_k_dim, at::Tensor& out) {
  CHECK_DIM(2, mixed_qkvz);
  CHECK_DIM(2, out);
  CHECK_CONTIGUOUS(out);
  TORCH_CHECK(mixed_qkvz.scalar_type() == at::kBFloat16 &&
                  norm_weight.scalar_type() == at::kBFloat16,
              "gdn_decode_cpu: expects BF16 activations and norm weight");
  const int64_t tokens = mixed_qkvz.size(0);
  const int64_t num_v_heads = A_log.size(0);
  const int64_t head_v_dim = norm_weight.size(0);
  const int64_t key_dim = num_k_heads * head_k_dim;
  const int64_t value_dim = num_v_heads * head_v_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  CHECK_EQ(mixed_qkvz.size(1), conv_dim + value_dim);
  CHECK_EQ(ba.size(1), 2 * num_v_heads);
  CHECK_EQ(out.size(0), tokens);
  CHECK_EQ(out.size(1), value_dim);
  TORCH_CHECK(head_v_dim % 16 == 0,
              "gdn_decode_cpu: head_v_dim must be a multiple of 16");

  const bool spec = num_accepted_tokens.has_value();
  const int64_t rows = cu_seqlens.size(0) - 1;
  at::Tensor x = mixed_qkvz.narrow(1, 0, conv_dim).contiguous();
  if (spec) {
    x = x.view({rows, tokens / rows, conv_dim});
  }
  const at::Tensor conv_indices =
      spec ? state_indices.select(1, 0).contiguous() : state_indices;
  const at::Tensor conv_out =
      causal_conv1d_update_cpu(x, conv_states.transpose(1, 2), conv_weight,
                               conv_bias,
                               /*silu_activation=*/true, num_accepted_tokens,
                               conv_indices, /*pad_slot_id=*/-1,
                               /*is_weight_packed=*/true)
          .view({tokens, conv_dim});

  const at::Tensor q = conv_out.narrow(1, 0, key_dim)
                           .contiguous()
                           .view({tokens, num_k_heads, head_k_dim});
  const at::Tensor k = conv_out.narrow(1, key_dim, key_dim)
                           .contiguous()
                           .view({tokens, num_k_heads, head_k_dim});
  const at::Tensor v = conv_out.narrow(1, 2 * key_dim, value_dim)
                           .contiguous()
                           .view({tokens, num_v_heads, head_v_dim});
  at::Tensor state =
      ssm_state.view({ssm_state.size(0), num_v_heads, head_k_dim, head_v_dim});
  const at::Tensor b = ba.narrow(1, 0, num_v_heads).contiguous();
  const at::Tensor a = ba.narrow(1, num_v_heads, num_v_heads).contiguous();

  const at::Tensor core =
      spec ? fused_sigmoid_gating_delta_rule_update_spec_cpu(
                 A_log, dt_bias, q, k, v, a, b, state, state_indices,
                 num_accepted_tokens.value(), cu_seqlens,
                 /*use_qk_l2norm_in_kernel=*/true, 1.0, 20.0)
           : fused_sigmoid_gating_delta_rule_update_cpu(
                 A_log, dt_bias, q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                 a, b, state, state_indices, cu_seqlens,
                 /*use_qk_l2norm_in_kernel=*/true, 1.0, 20.0);
  const at::Tensor core_flat = core.contiguous();

  gated_rms_norm(core_flat.data_ptr<at::BFloat16>(),
                 mixed_qkvz.data_ptr<at::BFloat16>() + conv_dim,
                 mixed_qkvz.stride(0), norm_weight.data_ptr<at::BFloat16>(),
                 out.data_ptr<at::BFloat16>(), tokens, num_v_heads, head_v_dim,
                 static_cast<float>(eps), sigmoid_gate);
}
