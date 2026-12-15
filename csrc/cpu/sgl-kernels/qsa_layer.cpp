// Qwen4Exp QSA (query-sparse attention) layer core for CPU, as one op.
//
// Runs everything between the projections and the output gate of
// vllm/models/qwen4_exp/cpu/qsa.py: update the indexer's raw-key cache and
// compressed-key cache (pooled groups, Gemma RMSNorm and M-RoPE), write the
// main K/V cache, then run dense attention while every request fits in the
// token budget, or select the top compressed blocks and run sparse attention.
// Gemma RMSNorm (FP32, one rounding) and the neox RoPE (each BF16 multiply and
// add rounded, as in eager PyTorch) follow the PyTorch path.

#include <cmath>
#include <string>
#include <vector>

#include "common.h"
#include "vec.h"

// Defined in csrc/cpu/sgl-kernels/qsa.cpp, paged_mqa_logits.cpp, topk.cpp and
// csrc/cpu/cpu_attn.cpp.
std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_compress_groups_cpu(
    const at::Tensor& raw_keys, const std::optional<at::Tensor>& raw_positions,
    const at::Tensor& compressor_state_cache,
    const at::Tensor& compressor_state_block_table,
    const at::Tensor& token_to_req, const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions, const at::Tensor& compressed_slots,
    int64_t compress_ratio, const std::optional<at::Tensor>& rope_cache);
void qsa_store_cache_rows_cpu(at::Tensor& cache, const at::Tensor& slot_mapping,
                              const at::Tensor& rows);
at::Tensor paged_mqa_logits_cpu(at::Tensor& q, at::Tensor& kvcache,
                                const std::optional<at::Tensor>& weight,
                                at::Tensor& seq_lens, at::Tensor& page_table,
                                int64_t block_size, int64_t max_seq_len,
                                bool has_k_scale, double score_scale,
                                const std::optional<at::Tensor>& token_to_req);
void topk_transform_512_cpu(at::Tensor& scores, at::Tensor& seq_lens,
                            const std::optional<at::Tensor>& page_tables,
                            const std::optional<at::Tensor>& out_page_indices,
                            int64_t page_size,
                            const std::optional<at::Tensor>& out_raw_indices);
void qsa_sparse_attention_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output);
void cpu_attn_reshape_and_cache(const at::Tensor& key, const at::Tensor& value,
                                at::Tensor& key_cache, at::Tensor& value_cache,
                                const at::Tensor& slot_mapping,
                                const std::string& isa, const double k_scale,
                                const double v_scale,
                                const std::string& kv_cache_dtype);
void cpu_attention_with_kv_cache(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, at::Tensor& output,
    const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
    const double scale, const bool causal,
    const std::optional<at::Tensor>& alibi_slopes,
    const int64_t sliding_window_left, const at::Tensor& block_table,
    const double softcap, const at::Tensor& scheduler_metadata,
    const std::optional<at::Tensor>& s_aux,
    const std::optional<at::Tensor>& dynamic_causal, const double k_scale,
    const double v_scale, const std::string& kv_cache_dtype);

namespace {

// Logits rows of one block-selection call stay within this many bytes.
constexpr int64_t kLogitsWorkspaceBytes = 128 * 1024 * 1024;

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<at::BFloat16>(v));
}

// Rotary settings shared by the indexer's queries and compressed keys.
struct Rope {
  const at::BFloat16* cos_sin;  // [positions, rotary_dim]: cos then sin
  int64_t rotary_dim;
  int64_t sections[3];  // M-RoPE T/H/W sections; all zero for 1D RoPE
  bool interleaved;     // M-RoPE channels interleave T/H/W instead of
                        // taking consecutive sections
};

// The position axis (0: T, 1: H, 2: W) of rotary channel c.
inline int64_t rope_axis(const Rope& rope, int64_t c) {
  if (rope.sections[1] == 0 && rope.sections[2] == 0) {
    return 0;
  }
  if (rope.interleaved) {
    if (c % 3 == 1 && c < 3 * rope.sections[1]) {
      return 1;
    }
    return c % 3 == 2 && c < 3 * rope.sections[2] ? 2 : 0;
  }
  if (c < rope.sections[0]) {
    return 0;
  }
  return c < rope.sections[0] + rope.sections[1] ? 1 : 2;
}

// x[r, h, :] = rope(gemma_rms_norm(x[r, h, :])) in place for each row r with
// positions pos[r] = (t, h, w). Gemma RMSNorm runs in FP32 with one rounding;
// the neox rotation rounds every BF16 multiply and add, like eager PyTorch.
void norm_rope(at::BFloat16* x, int64_t rows, int64_t heads, int64_t head_dim,
               const at::BFloat16* norm_weight, float eps,
               const int64_t* positions, int64_t pos_row_stride,
               int64_t pos_axis_stride, const Rope& rope) {
  const int64_t half = rope.rotary_dim / 2;
  at::parallel_for(0, rows * heads, 16, [&](int64_t begin, int64_t end) {
    std::vector<float> normed(head_dim);
    for (int64_t task = begin; task < end; ++task) {
      const int64_t r = task / heads;
      at::BFloat16* v = x + task * head_dim;
      float sum_sq = 0.f;
      for (int64_t d = 0; d < head_dim; ++d) {
        const float f = static_cast<float>(v[d]);
        sum_sq += f * f;
      }
      const float rrms = 1.f / std::sqrt(sum_sq / head_dim + eps);
      for (int64_t d = 0; d < head_dim; ++d) {
        normed[d] = round_bf16(static_cast<float>(v[d]) * rrms *
                               (static_cast<float>(norm_weight[d]) + 1.f));
      }
      for (int64_t c = 0; c < half; ++c) {
        const int64_t p = positions[r * pos_row_stride +
                                    rope_axis(rope, c) * pos_axis_stride];
        const at::BFloat16* cs = rope.cos_sin + p * rope.rotary_dim;
        const float cos = static_cast<float>(cs[c]);
        const float sin = static_cast<float>(cs[half + c]);
        const float x1 = normed[c];
        const float x2 = normed[half + c];
        v[c] = static_cast<at::BFloat16>(round_bf16(x1 * cos) -
                                         round_bf16(x2 * sin));
        v[half + c] = static_cast<at::BFloat16>(round_bf16(x2 * cos) +
                                                round_bf16(x1 * sin));
      }
      for (int64_t d = rope.rotary_dim; d < head_dim; ++d) {
        v[d] = static_cast<at::BFloat16>(normed[d]);
      }
    }
  });
}

// Top `block_topk` compressed blocks of every query row, in order of the
// indexer's per-block scores, or -1 where there are none.
void select_blocks(const at::Tensor& q, at::Tensor& k_cache,
                   at::Tensor& page_table, const at::Tensor& token_to_req,
                   at::Tensor& seq_lens, at::Tensor& visible_blocks,
                   int64_t compress_ratio, at::Tensor& out) {
  const int64_t rows = q.size(0);
  if (rows == 0) {
    return;
  }
  const int64_t page_size = k_cache.size(1);
  const int64_t capacity = page_table.size(1) * page_size;
  const int64_t max_seq = seq_lens.numel() ? seq_lens.max().item<int64_t>() : 0;
  const int64_t columns = std::min(capacity, max_seq / compress_ratio);
  if (columns <= 0) {
    out.fill_(-1);
    return;
  }
  at::Tensor kv_2d = k_cache.as_strided(
      {k_cache.size(0), page_size * k_cache.size(3)}, {k_cache.stride(0), 1});
  const at::Tensor req_ids = token_to_req.contiguous();
  const double score_scale = 1.0 / std::sqrt(static_cast<double>(q.size(2)));
  const int64_t rows_per_chunk =
      std::max<int64_t>(1, kLogitsWorkspaceBytes / (columns * 4));
  for (int64_t start = 0; start < rows; start += rows_per_chunk) {
    const int64_t count = std::min(rows_per_chunk, rows - start);
    at::Tensor q_chunk = q.narrow(0, start, count);
    at::Tensor visible = visible_blocks.narrow(0, start, count);
    at::Tensor logits = paged_mqa_logits_cpu(
        q_chunk, kv_2d, std::nullopt, visible, page_table, page_size, columns,
        /*has_k_scale=*/false, score_scale, req_ids.narrow(0, start, count));
    topk_transform_512_cpu(logits, visible, std::nullopt, std::nullopt, 0,
                           out.narrow(0, start, count));
  }
}

}  // namespace

// index_qk: [T, (Hi + 1) * Di], the indexer projection (queries, then one key).
// positions: [T] or [1 | 3, T] RoPE positions. query/output: [T, Hq, D],
// key/value: [T, Hkv, D]. raw_*: the raw-key metadata and caches (key cache
// [blocks, ring, 1, Di]; rope_position_cache [blocks, ring, 1, 3] int64 for
// M-RoPE). comp_*: the compressed-key metadata and cache. main_*: the main
// attention metadata and the AMX K/V cache. Dense attention runs when
// scheduler_metadata is given and max_seq_len <= token_topk.
void qsa_forward_cpu(
    const at::Tensor& index_qk, const at::Tensor& positions,
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    at::Tensor& output, int64_t num_tokens, int64_t num_index_heads,
    const at::Tensor& q_norm_weight, const at::Tensor& k_norm_weight,
    double norm_eps, const at::Tensor& cos_sin_cache, int64_t rotary_dim,
    std::vector<int64_t> mrope_section, bool mrope_interleaved,
    at::Tensor& raw_key_cache,
    const std::optional<at::Tensor>& rope_position_cache,
    const at::Tensor& raw_block_table, const at::Tensor& raw_token_to_req,
    const at::Tensor& raw_query_start_loc,
    const at::Tensor& raw_logical_positions, const at::Tensor& raw_slot_mapping,
    at::Tensor& comp_key_cache, const at::Tensor& comp_slot_mapping,
    at::Tensor& comp_block_table, const at::Tensor& comp_token_to_req,
    const at::Tensor& comp_logical_positions, at::Tensor& comp_seq_lens,
    at::Tensor& comp_visible_blocks, int64_t compress_ratio, int64_t token_topk,
    at::Tensor& kv_cache, const at::Tensor& slot_mapping,
    const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
    const at::Tensor& block_table,
    const std::optional<at::Tensor>& scheduler_metadata, int64_t max_seq_len,
    double scale, const std::string& kv_cache_dtype,
    at::Tensor& block_indices_buffer) {
  CHECK_DIM(2, index_qk);
  TORCH_CHECK(index_qk.scalar_type() == at::kBFloat16 &&
                  cos_sin_cache.scalar_type() == at::kBFloat16,
              "qsa_forward_cpu: expects BF16 projections and RoPE cache");
  TORCH_CHECK(mrope_section.empty() || mrope_section.size() == 3,
              "qsa_forward_cpu: M-RoPE needs three sections");
  const int64_t n = num_tokens;
  if (n < output.size(0)) {
    output.narrow(0, n, output.size(0) - n).zero_();
  }
  if (n == 0) {
    return;
  }
  const int64_t head_dim = raw_key_cache.size(3);
  const at::Tensor qk = index_qk.narrow(0, 0, n);
  const at::Tensor token_k =
      qk.narrow(1, num_index_heads * head_dim, head_dim).view({n, 1, head_dim});
  Rope rope{cos_sin_cache.data_ptr<at::BFloat16>(),
            rotary_dim,
            {0, 0, 0},
            mrope_interleaved};
  for (size_t i = 0; i < mrope_section.size(); ++i) {
    rope.sections[i] = mrope_section[i];
  }
  // Per-token (t, h, w) positions as [n, 1, 3] rows; 1D RoPE repeats t.
  at::Tensor pos = positions.dim() == 1 ? positions.unsqueeze(0) : positions;
  pos = pos.narrow(1, 0, n).expand({3, n}).transpose(0, 1).to(at::kLong);
  const at::Tensor position_rows = pos.contiguous().view({n, 1, 3});

  // Indexer caches: pool completed groups into compressed keys, then store the
  // raw keys (and their positions) of this chunk.
  auto [pooled, first_positions, compressed_slots] = qsa_compress_groups_cpu(
      token_k.contiguous(),
      rope_position_cache.has_value() ? std::optional<at::Tensor>(position_rows)
                                      : std::nullopt,
      raw_key_cache, raw_block_table, raw_token_to_req, raw_query_start_loc,
      raw_logical_positions, comp_slot_mapping, compress_ratio,
      rope_position_cache);
  const int64_t groups = compressed_slots.size(0);
  if (groups > 0) {
    at::Tensor keys = pooled.view({groups, head_dim}).clone();
    const at::Tensor first = first_positions.contiguous();
    norm_rope(keys.data_ptr<at::BFloat16>(), groups, 1, head_dim,
              k_norm_weight.data_ptr<at::BFloat16>(),
              static_cast<float>(norm_eps), first.data_ptr<int64_t>(),
              first.stride(0), mrope_section.empty() ? 0 : 1, rope);
    qsa_store_cache_rows_cpu(comp_key_cache, compressed_slots,
                             keys.to(comp_key_cache.scalar_type()));
  }
  qsa_store_cache_rows_cpu(raw_key_cache, raw_slot_mapping.narrow(0, 0, n),
                           token_k);
  if (rope_position_cache.has_value()) {
    at::Tensor rope_cache = rope_position_cache.value();
    qsa_store_cache_rows_cpu(rope_cache, raw_slot_mapping.narrow(0, 0, n),
                             position_rows);
  }

  // Main K/V cache: AMX layout, keys then values per block.
  const int64_t num_blocks = kv_cache.size(0);
  const int64_t kv_heads = kv_cache.size(1);
  const int64_t block_size = kv_cache.size(2);
  auto kv =
      kv_cache.view({num_blocks, kv_heads, block_size * 2, -1}).chunk(2, 2);
  at::Tensor key_cache = kv[0];
  at::Tensor value_cache = kv[1];
  cpu_attn_reshape_and_cache(
      key.narrow(0, 0, n), value.narrow(0, 0, n), key_cache, value_cache,
      slot_mapping.narrow(0, 0, n).to(at::kLong).contiguous(), "amx", 1.0, 1.0,
      kv_cache_dtype);

  at::Tensor out = output.narrow(0, 0, n);
  if (scheduler_metadata.has_value() && max_seq_len <= token_topk) {
    cpu_attention_with_kv_cache(query.narrow(0, 0, n), key_cache, value_cache,
                                out, query_start_loc, seq_lens, scale,
                                /*causal=*/true, std::nullopt, -1, block_table,
                                0.0, scheduler_metadata.value(), std::nullopt,
                                std::nullopt, 1.0, 1.0, kv_cache_dtype);
    return;
  }

  // Sparse attention over the top compressed blocks.
  at::Tensor q = qk.narrow(1, 0, num_index_heads * head_dim)
                     .clone(at::MemoryFormat::Contiguous)
                     .view({n, num_index_heads, head_dim});
  norm_rope(q.data_ptr<at::BFloat16>(), n, num_index_heads, head_dim,
            q_norm_weight.data_ptr<at::BFloat16>(),
            static_cast<float>(norm_eps), position_rows.data_ptr<int64_t>(), 3,
            mrope_section.empty() ? 0 : 1, rope);
  q = q.to(comp_key_cache.scalar_type());
  at::Tensor blocks = block_indices_buffer.narrow(0, 0, n);
  at::Tensor visible = comp_visible_blocks.narrow(0, 0, n).contiguous();
  select_blocks(q, comp_key_cache, comp_block_table,
                comp_token_to_req.narrow(0, 0, n), comp_seq_lens, visible,
                compress_ratio, blocks);
  qsa_sparse_attention_cpu(
      query.narrow(0, 0, n), key_cache, value_cache, blocks, block_table,
      comp_token_to_req.narrow(0, 0, n), comp_logical_positions.narrow(0, 0, n),
      comp_seq_lens, compress_ratio, scale, out);
}
