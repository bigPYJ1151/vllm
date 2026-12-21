// Qwen4Exp decode megakernel for CPU.
//
// Runs the decoder layers of a single-token decode step inside one OpenMP
// region. Every operation is a micro-kernel that a team thread runs on its
// static share of the work; phases are separated by a spin barrier and the
// tensor-parallel all-reduce runs in-region through the per-thread shared
// memory contexts. Micro-kernel arithmetic follows the standalone ops
// (hc_gated_residual_mix_cpu, gdn_forward_cpu, qwen_moe_cpu).

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "packed_linear.h"
#include "vec.h"

// Defined in csrc/cpu/shm.cpp.
void* shm_thread_contexts(int64_t handle, int64_t& thread_num);
void shm_allreduce_f32_thread(void* contexts, int thread_id, float* data,
                              int64_t elem_num);
void shm_allreduce_bf16_thread(void* contexts, int thread_id,
                               c10::BFloat16* data, int64_t elem_num);

namespace {

using bf16 = at::BFloat16;
using fVec = at::vec::Vectorized<float>;
using packed_linear::load_bf16x16;
using packed_linear::store_bf16x16;

constexpr int64_t kBlockN = block_size_n();
static const bool kUpPrefetch = std::getenv("QWEN4_DECODE_NO_UP_PF") == nullptr;

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Decode rows per step.
constexpr int64_t kMaxRows = 16;

inline fVec sigmoid(const fVec& x) {
  const fVec one(1.f);
  return one / (one + x.neg().exp());
}

inline fVec load_fvec(const bf16* p) { return fVec(load_bf16x16(p)); }

inline void store_fvec(bf16* p, const fVec& v) { store_bf16x16(p, __m512(v)); }

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<bf16>(v));
}

inline __m512 round_bf16(__m512 v) {
  return CVT_BF16_TO_FP32((__m256i)_mm512_cvtneps_pbh(v));
}

inline float softplus(float x, double threshold) {
  if (x > threshold) {
    return x;
  }
  if (x < -threshold) {
    return std::exp(x);
  }
  return std::log1p(std::exp(x));
}

// [begin, end) of thread `tid`'s contiguous share of `total` items.
inline std::pair<int64_t, int64_t> share(int64_t total, int tid, int nthr) {
  return {total * tid / nthr, total * (tid + 1) / nthr};
}

// ---------------------------------------------------------------------------
// Team synchronization
// ---------------------------------------------------------------------------

// A thread's static plan of future weight reads, in the order of the phases
// that read them: its share of every streaming phase of every layer.
struct PrefetchPlan {
  struct Range {
    const char* p;
    int64_t bytes, stride, reps;
    int32_t ssm_layer;  // >= 0: relative to this layer's recurrent-state slot
  };
  std::vector<Range> ranges;
  std::vector<int64_t> phase_first;  // first range of each phase (+ sentinel)
  std::vector<int64_t> phase_end;    // bytes of the phases up to and incl. it
  std::vector<int64_t> layer_phase;  // first phase of each layer

  void add(const void* p, int64_t bytes, int64_t stride = 0, int64_t reps = 1,
           int32_t ssm_layer = -1) {
    const char* c = static_cast<const char*>(p);
    phase_end.back() += bytes * reps;
    if (!ranges.empty() && reps == 1 && ssm_layer < 0 &&
        static_cast<int64_t>(ranges.size()) > phase_first.back()) {
      Range& last = ranges.back();
      if (last.reps == 1 && last.ssm_layer < 0 && last.p + last.bytes == c) {
        last.bytes += bytes;
        return;
      }
    }
    ranges.push_back({c, bytes, stride, reps, ssm_layer});
  }

  void begin_phase() {
    phase_first.push_back(ranges.size());
    phase_end.push_back(phase_end.empty() ? 0 : phase_end.back());
  }
};

// Walks a PrefetchPlan while the thread waits at barriers, staying at most
// kAhead bytes past the data of the phases already begun.
class Prefetcher {
 public:
  int64_t kAhead = 1 << 20;

  void start(const PrefetchPlan* plan, int64_t first_phase,
             const int64_t* ssm_offsets) {
    static const int64_t ahead_kb = [] {
      const char* v = std::getenv("QWEN4_DECODE_AHEAD_KB");
      return v ? std::atoll(v) : 512;
    }();
    kAhead = ahead_kb * 1024;
    plan_ = ahead_kb > 0 ? plan : nullptr;
    ssm_offsets_ = ssm_offsets;
    phase_ = first_phase;
    cursor_ = plan->phase_first[first_phase];
    rep_ = offset_ = 0;
    issued_ = consumed_ = first_phase > 0 ? plan->phase_end[first_phase - 1] : 0;
  }

  // The next phase of the plan starts reading its data now.
  void begin_phase() {
    if (plan_ == nullptr) {
      return;
    }
    consumed_ = plan_->phase_end[phase_];
    const int64_t next_first = plan_->phase_first[phase_ + 1];
    if (cursor_ < next_first) {
      cursor_ = next_first;
      rep_ = offset_ = 0;
      issued_ = consumed_;
    }
    ++phase_;
  }

  // Issues up to `lines` cache-line prefetches; false when there is nothing
  // to do now.
  bool step(int lines) {
    if (plan_ == nullptr) {
      return false;
    }
    const int64_t n = plan_->ranges.size();
    while (lines > 0) {
      if (cursor_ >= n || issued_ >= consumed_ + kAhead) {
        return false;
      }
      const PrefetchPlan::Range& r = plan_->ranges[cursor_];
      const char* base = r.p + rep_ * r.stride +
                         (r.ssm_layer >= 0 ? ssm_offsets_[r.ssm_layer] : 0);
      for (; lines > 0 && offset_ < r.bytes; --lines, offset_ += 64) {
        _mm_prefetch(base + offset_, _MM_HINT_T1);
      }
      if (offset_ >= r.bytes) {
        issued_ += r.bytes;
        offset_ = 0;
        if (++rep_ == r.reps) {
          rep_ = 0;
          ++cursor_;
        }
      }
    }
    return true;
  }

 private:
  const PrefetchPlan* plan_ = nullptr;
  const int64_t* ssm_offsets_ = nullptr;
  int64_t phase_ = 0, cursor_ = 0;
  int64_t rep_ = 0, offset_ = 0, issued_ = 0, consumed_ = 0;
};

struct alignas(64) Flag {
  std::atomic<uint32_t> value{0};
};

// Combining-tree barrier: each thread waits for its (up to) four children,
// then signals its parent; the root releases everyone through one flag.
class TeamBarrier {
 public:
  explicit TeamBarrier(int nthr, int fanin = 4)
      : nthr_(nthr), fanin_(fanin), arrived_(nthr) {}

  void reset() {
    for (Flag& f : arrived_) {
      f.value.store(0, std::memory_order_relaxed);
    }
    release_.value.store(0, std::memory_order_relaxed);
  }

  // Optional TSC trace: arrival of every thread at every barrier.
  uint64_t* trace = nullptr;
  int64_t trace_cap = 0;

  void wait(int tid, uint32_t& epoch, Prefetcher& pf) {
    const uint32_t e = ++epoch;
    if (trace != nullptr && e < trace_cap) {
      trace[tid * trace_cap + e] = __rdtsc();
    }
    const int last = std::min(fanin_ * tid + fanin_, nthr_ - 1);
    for (int c = fanin_ * tid + 1; c <= last; ++c) {
      while (arrived_[c].value.load(std::memory_order_acquire) != e) {
        if (!pf.step(kPrefetchLines)) {
          _mm_pause();
        }
      }
    }
    if (tid == 0) {
      release_.value.store(e, std::memory_order_release);
      return;
    }
    arrived_[tid].value.store(e, std::memory_order_release);
    while (release_.value.load(std::memory_order_acquire) != e) {
      if (!pf.step(kPrefetchLines)) {
        _mm_pause();
      }
    }
  }

  static constexpr int kPrefetchLines = 4;

 private:
  int nthr_, fanin_;
  std::vector<Flag> arrived_;
  Flag release_;
};

// A thread's remaining range of work items, [begin, end) packed in 64 bits:
// the owner takes items from the front, idle threads steal from the back.
struct alignas(64) WorkRange {
  std::atomic<uint64_t> value{0};
};

struct Team {
  int tid;
  int nthr;
  TeamBarrier* barrier;
  WorkRange* work;
  uint32_t epoch = 0;
  Prefetcher pf;
  void sync() { barrier->wait(tid, epoch, pf); }
};

inline uint64_t pack_range(int64_t b, int64_t e) {
  return static_cast<uint64_t>(b) | static_cast<uint64_t>(e) << 32;
}

// Runs items [0, total) in chunks: each thread first works through its own
// share, then steals chunks from the back of other threads' shares, which they
// are least likely to have prefetched. process(i0, i1) runs one chunk.
template <typename F>
void run_stealing(Team& team, WorkRange* ranges, int64_t total, int64_t chunk,
                  F&& process) {
  auto bound = [&](int t) {
    return t == team.nthr ? total : total * t / team.nthr / chunk * chunk;
  };
  WorkRange& mine = ranges[team.tid];
  mine.value.store(pack_range(bound(team.tid), bound(team.tid + 1)),
                   std::memory_order_release);
  for (;;) {
    uint64_t v = mine.value.load(std::memory_order_acquire);
    const int64_t b = v & 0xffffffff, e = v >> 32;
    if (b >= e) {
      break;
    }
    const int64_t nb = std::min(b + chunk, e);
    if (mine.value.compare_exchange_weak(v, pack_range(nb, e),
                                         std::memory_order_acq_rel)) {
      process(b, nb);
    }
  }
  for (int i = 1; i < team.nthr; ++i) {
    WorkRange& other = ranges[(team.tid + i) % team.nthr];
    for (;;) {
      uint64_t v = other.value.load(std::memory_order_acquire);
      const int64_t b = v & 0xffffffff, e = v >> 32;
      if (b >= e) {
        break;
      }
      const int64_t ne = e - 1;
      if (other.value.compare_exchange_weak(v, pack_range(b, ne),
                                            std::memory_order_acq_rel)) {
        process(ne, e);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// AMX tiles for multi-row steps: 0 and 1 accumulate [M][16] FP32, 2 holds
// [M][32] BF16 inputs, 3 and 4 hold [16 pairs][16 columns][2] weights.
// ---------------------------------------------------------------------------

constexpr int64_t kAmxMinRows = 4;

struct TileConfig {
  uint8_t palette_id = 1;
  uint8_t start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

inline void configure_tiles(int64_t M) {
  alignas(64) TileConfig cfg;
  for (int i = 0; i < 5; ++i) {
    cfg.colsb[i] = 64;
    cfg.rows[i] = i == 3 || i == 4 ? 16 : static_cast<uint8_t>(M);
  }
  _tile_loadconfig(&cfg);
}

// ---------------------------------------------------------------------------
// GEMV of up to kMaxRows rows over weights packed by convert_weight_packed
// ---------------------------------------------------------------------------

// The work of out = x @ w.T, over the K pairs [pair_begin, pair_end), split
// into units of 16 output columns times one K split; each thread runs a
// contiguous range of units.
struct Gemv {
  const bf16* w = nullptr;
  int64_t n = 0, k = 0;
  int64_t groups = 0;  // n / 16
  int64_t splits = 1;
  int64_t split_pairs = 0;
  int64_t pair_begin = 0, pair_end = 0;

  Gemv() = default;
  // Units are at most kUnitBytes of weights so that the last ones of a phase,
  // often read cold by a single thread, finish quickly.
  static constexpr int64_t kUnitBytes = 16 * 1024;

  Gemv(const at::Tensor& packed, int nthr, int64_t min_units_per_thread = 4,
       int64_t k_begin = 0, int64_t k_end = -1)
      : w(packed.data_ptr<bf16>()),
        n(packed.size(0)),
        k(packed.size(1)),
        groups(n / 16),
        pair_begin(k_begin / 2),
        pair_end((k_end < 0 ? k : k_end) / 2) {
    TORCH_CHECK(n % 16 == 0 && k % 32 == 0 && k_begin % 32 == 0 &&
                    pair_begin < pair_end && 2 * pair_end <= k,
                "Gemv: unsupported shape");
    const int64_t pairs = pair_end - pair_begin;
    const int64_t want =
        std::max(at::divup(nthr * min_units_per_thread, groups),
                 at::divup(32 * pairs * (int64_t)sizeof(bf16), kUnitBytes));
    // K splits stay multiples of 16 elements and at least 128 long.
    splits = std::clamp<int64_t>(want, 1, std::max<int64_t>(1, pairs / 64));
    split_pairs = at::divup(at::divup(pairs, splits), 8) * 8;
    splits = at::divup(pairs, split_pairs);
  }

  // K pairs [p0, p1) of a split.
  std::pair<int64_t, int64_t> split_range(int64_t split) const {
    const int64_t p0 = pair_begin + split * split_pairs;
    return {p0, std::min(pair_end, p0 + split_pairs)};
  }

  int64_t units() const { return splits * groups; }

  // R rows of x (row stride ldx) times K pairs [p0, p1) of 16 (or 32 when
  // both) columns whose pair p starts at wp + p * wstride.
  template <int R>
  static void dot_rows(const bf16* x, int64_t ldx, const bf16* wp,
                       int64_t wstride, int64_t p0, int64_t p1, bool both,
                       __m512* acc0, __m512* acc1) {
    for (int r = 0; r < R; ++r) {
      acc0[r] = _mm512_setzero_ps();
      acc1[r] = _mm512_setzero_ps();
    }
    for (int64_t pair = p0; pair < p1; ++pair) {
      const bf16* w = wp + pair * wstride;
      const __m512bh w0 = (__m512bh)_mm512_loadu_si512(w);
      const __m512bh w1 =
          both ? (__m512bh)_mm512_loadu_si512(w + 32) : w0;
      for (int r = 0; r < R; ++r) {
        int32_t xv;
        std::memcpy(&xv, x + r * ldx + 2 * pair, sizeof(xv));
        const __m512bh xb = (__m512bh)_mm512_set1_epi32(xv);
        acc0[r] = _mm512_dpbf16_ps(acc0[r], xb, w0);
        if (both) {
          acc1[r] = _mm512_dpbf16_ps(acc1[r], xb, w1);
        }
      }
    }
  }

  // dot_rows for M <= kMaxRows rows; with AMX (tiles configured for M rows)
  // from kAmxMinRows rows on.
  static void dot_m(const bf16* x, int64_t ldx, int64_t M, const bf16* wp,
                    int64_t wstride, int64_t p0, int64_t p1, bool both,
                    __m512* acc0, __m512* acc1) {
    int64_t tail = p0;
    if (M >= kAmxMinRows) {
      _tile_zero(0);
      _tile_zero(1);
      for (; tail + 16 <= p1; tail += 16) {
        _tile_loadd(2, x + 2 * tail, ldx * sizeof(bf16));
        _tile_loadd(3, wp + tail * wstride, wstride * sizeof(bf16));
        _tile_dpbf16ps(0, 2, 3);
        if (both) {
          _tile_loadd(4, wp + tail * wstride + 32, wstride * sizeof(bf16));
          _tile_dpbf16ps(1, 2, 4);
        }
      }
      alignas(64) float c[2][kMaxRows][16];
      _tile_stored(0, c[0], 64);
      _tile_stored(1, c[1], 64);
      for (int64_t r = 0; r < M; ++r) {
        acc0[r] = _mm512_load_ps(c[0][r]);
        acc1[r] = _mm512_load_ps(c[1][r]);
      }
      if (tail == p1) {
        return;
      }
    }
    for (int64_t r0 = 0; r0 < M; r0 += 8) {
      __m512 t0[8], t1[8];
      const int rows = static_cast<int>(std::min<int64_t>(8, M - r0));
      const bf16* xr = x + r0 * ldx;
      switch (rows) {
#define QWEN4_DOT_ROWS(R)                                                  \
  case R:                                                                  \
    dot_rows<R>(xr, ldx, wp, wstride, tail, p1, both, t0, t1);             \
    break;
        QWEN4_DOT_ROWS(1) QWEN4_DOT_ROWS(2) QWEN4_DOT_ROWS(3)
        QWEN4_DOT_ROWS(4) QWEN4_DOT_ROWS(5) QWEN4_DOT_ROWS(6)
        QWEN4_DOT_ROWS(7) QWEN4_DOT_ROWS(8)
#undef QWEN4_DOT_ROWS
      }
      for (int r = 0; r < rows; ++r) {
        if (tail == p0) {
          acc0[r0 + r] = t0[r];
          acc1[r0 + r] = t1[r];
        } else {
          acc0[r0 + r] = _mm512_add_ps(acc0[r0 + r], t0[r]);
          acc1[r0 + r] = _mm512_add_ps(acc1[r0 + r], t1[r]);
        }
      }
    }
  }

  // Units [u0, u1) for the M rows of x (row stride ldx): bf16 columns into
  // out (row stride ldo) when unsplit, else FP32 partial sums [splits][M][n].
  void run(const bf16* x, int64_t ldx, int64_t M, int64_t u0, int64_t u1,
           bf16* out, int64_t ldo, float* partial) const {
    for (int64_t u = u0; u < u1;) {
      const int64_t split = u / groups;
      const int64_t g = u % groups;
      const int64_t block = g / 2;
      int64_t block_n;
      const bf16* wb = packed_linear::packed_block(w, n, k, block, block_n);
      const bool both = g % 2 == 0 && block_n == kBlockN && u + 1 < u1;
      const int64_t col_off = both ? 0 : (g % 2) * 16;
      const auto [p0, p1] = split_range(split);
      const int64_t col = g * 16;
      __m512 acc0[kMaxRows], acc1[kMaxRows];
      dot_m(x, ldx, M, wb + col_off * 2, block_n * 2, p0, p1, both, acc0, acc1);
      for (int64_t row = 0; row < M; ++row) {
        if (splits == 1) {
          store_bf16x16(out + row * ldo + col, acc0[row]);
          if (both) {
            store_bf16x16(out + row * ldo + col + 16, acc1[row]);
          }
        } else {
          float* pr = partial + (split * M + row) * n + col;
          _mm512_storeu_ps(pr, acc0[row]);
          if (both) {
            _mm512_storeu_ps(pr + 16, acc1[row]);
          }
        }
      }
      u += both ? 2 : 1;
    }
  }

  // Adds thread tid's share of the weights to its prefetch plan.
  void add_share(PrefetchPlan& plan, int tid, int nthr) const {
    const int64_t u0 = units() * tid / nthr / 2 * 2;
    const int64_t u1 = tid + 1 == nthr ? units() : units() * (tid + 1) / nthr / 2 * 2;
    int64_t last = -1;
    for (int64_t u = u0; u < u1; ++u) {
      const int64_t split = u / groups;
      const int64_t block = u % groups / 2;
      if (split * groups + block == last) {
        continue;
      }
      last = split * groups + block;
      int64_t block_n;
      const bf16* wb = packed_linear::packed_block(w, n, k, block, block_n);
      const auto [p0, p1] = split_range(split);
      plan.add(wb + p0 * block_n * 2, (p1 - p0) * block_n * 2 * sizeof(bf16));
    }
  }

  void run_share(const bf16* x, int64_t ldx, int64_t M, Team& team, bf16* out,
                 int64_t ldo, float* partial) const {
    run_stealing(team, team.work, units(), 2, [&](int64_t u0, int64_t u1) {
      run(x, ldx, M, u0, u1, out, ldo, partial);
    });
  }

  // Sum of the K splits for 16 columns at col of row `row` of M.
  __m512 reduce16(const float* partial, int64_t M, int64_t row,
                  int64_t col) const {
    const float* p = partial + row * n + col;
    __m512 sum = _mm512_loadu_ps(p);
    for (int64_t s = 1; s < splits; ++s) {
      sum = _mm512_add_ps(sum, _mm512_loadu_ps(p + s * M * n));
    }
    return sum;
  }

  // Reduces the K splits of all M rows into out (row stride ldo), when split.
  void finish_share(Team& team, int64_t M, const float* partial, bf16* out,
                    int64_t ldo) const {
    if (splits == 1) {
      return;
    }
    for (int64_t c = team.tid; c < M * groups; c += team.nthr) {
      const int64_t row = c / groups, col = c % groups * 16;
      store_bf16x16(out + row * ldo + col, reduce16(partial, M, row, col));
    }
    team.sync();
  }
};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

// Gated-residual HyperConnection: combine of the pending block output, grouped
// GemmaRMSNorm, low-rank down (+ injection) and up projections, gated mean.
struct HcWeights {
  at::Tensor norm, down, up;
  int64_t num_injection = 0;
  Gemv down_gemv;
};

struct GdnWeights {
  at::Tensor in_proj;      // packed [qkvz + ba, H]
  at::Tensor conv_weight;  // [4][conv_dim] FP32 taps
  at::Tensor conv_bias;    // [conv_dim] BF16 or undefined
  at::Tensor A_log, dt_bias, norm_weight;
  at::Tensor out_proj;  // packed [H, value_dim]
  float norm_eps = 1e-6f;
  bool sigmoid_gate = false;
  int64_t num_k_heads = 0, head_k_dim = 0, num_v_heads = 0, head_v_dim = 0;
  Gemv in_gemv, out_gemv;
  int64_t key_dim() const { return num_k_heads * head_k_dim; }
  int64_t value_dim() const { return num_v_heads * head_v_dim; }
  int64_t conv_dim() const { return 2 * key_dim() + value_dim(); }
};

struct MoeWeights {
  // packed [router (E) | shared gate_up (2I) | shared gate (1, padded to 16)]
  at::Tensor merged;
  at::Tensor w13, w2, w13_scale, w2_scale;  // MXFP4 experts
  at::Tensor shared_down;                   // packed [H, I]
  int64_t num_experts = 0, top_k = 0, shared_inter = 0, expert_inter = 0;
  Gemv merged_gemv;
};

struct GdnCache {
  at::Tensor conv;  // (slots, 3, conv_dim) BF16
  at::Tensor ssm;   // (slots, Hv, Dk, Dv) FP32
};

// Rotary embedding of the QSA heads: neox style over the first rotary_dim
// channels, M-RoPE when sections are set.
struct Rope {
  const bf16* cos_sin = nullptr;  // [positions, rotary_dim]: cos then sin
  int64_t rotary_dim = 0;
  int64_t sections[3] = {0, 0, 0};
  bool interleaved = false;

  // The position axis (0: T, 1: H, 2: W) of rotary channel c.
  int64_t axis(int64_t c) const {
    if (sections[1] == 0 && sections[2] == 0) {
      return 0;
    }
    if (interleaved) {
      if (c % 3 == 1 && c < 3 * sections[1]) {
        return 1;
      }
      return c % 3 == 2 && c < 3 * sections[2] ? 2 : 0;
    }
    if (c < sections[0]) {
      return 0;
    }
    return c < sections[0] + sections[1] ? 1 : 2;
  }
};

// Query-sparse attention (QSA) layer; decode steps within the indexer's token
// budget attend densely over the paged AMX K/V cache, longer ones over the
// indexer's top-k compressed blocks plus the open group.
struct QsaWeights {
  // packed [q and gate (Hq * 2D) | k (D) | v (D) | indexer q (Hi * Di) |
  //         indexer k (Di), H]
  at::Tensor qkv;
  at::Tensor o_proj;  // packed [H, Hq * D]
  at::Tensor q_norm, k_norm, index_q_norm, index_k_norm, cos_sin;
  float norm_eps = 1e-6f, scale = 1.f;
  int64_t num_heads = 0, head_dim = 0, index_heads = 0, index_dim = 0;
  int64_t compress_ratio = 1, token_topk = 0;
  Rope rope;
  Gemv qkv_gemv, o_gemv;
  int64_t q_size() const { return num_heads * head_dim; }
  int64_t index_q_offset() const { return 2 * q_size() + 2 * head_dim; }
  int64_t index_k_offset() const {
    return index_q_offset() + index_heads * index_dim;
  }
  int64_t block_topk() const { return token_topk / compress_ratio; }
};

struct QsaCache {
  at::Tensor kv;          // (blocks, 1, block_size, 2 * D): keys then values
  at::Tensor raw_key;     // (state blocks, ring, 1, Di) BF16
  at::Tensor raw_pos;     // (state blocks, ring, 1, 3) int64, or undefined
  at::Tensor compressed;  // (blocks, page, 1, Di) BF16 or FP8
};

struct Layer {
  HcWeights attn_hc, mlp_hc;
  bool is_qsa = false;
  GdnWeights gdn;
  GdnCache cache;
  QsaWeights qsa;
  QsaCache qsa_cache;
  MoeWeights moe;
};

// Per-layer step metadata, one row of kMetaCols int64 per layer.
// GDN: [state slot]. QSA: see QsaStep.
constexpr int64_t kMetaCols = 12;

struct QsaStep {
  int64_t kv_slot, seq_len, raw_slot, state_block, compressed_slot, position;
  int64_t rope_pos[3];
  int64_t block_table;             // index into the step's block tables
  int64_t compressed_block_table;  // likewise, for the compressed keys
  bool sparse(const QsaWeights& q) const { return seq_len > q.token_topk; }
};

// A 16-token group of the K/V cache and the tokens of it to attend to.
struct KvUnit {
  int32_t group;
  uint32_t mask;
};

// Indexer block selection of the sparse QSA rows of a step.
struct IndexScratch {
  struct Candidate {
    float score;
    int32_t index;
    // Higher scores first, then lower indices.
    bool operator<(const Candidate& o) const {
      return score > o.score || (score == o.score && index < o.index);
    }
  };
  int64_t per_thread = 0, topk = 0, unit_cap = 0;
  std::vector<Candidate> candidates;  // [nthr][per_thread] scored blocks
  std::vector<Candidate> kept;        // [kMaxRows][nthr][topk] best of them
  std::vector<int64_t> num_kept;      // [kMaxRows][nthr]
  std::vector<KvUnit> units;          // [kMaxRows][unit_cap]
  int64_t num_units[kMaxRows] = {};
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

struct Engine {
  int nthr = 0;
  int64_t hidden = 0, hc_count = 0, lowrank = 0;
  // The HyperConnection streams [hc_first, hc_first + hc_local) of this rank;
  // the others are reduced across ranks.
  int64_t hc_first = 0, hc_local = 0;
  bool hc_sharded() const { return hc_local < hc_count; }
  float eps = 1e-6f;
  void* shm = nullptr;  // per-thread all-reduce contexts, or null for TP=1
  std::vector<Layer> layers;
  std::unique_ptr<TeamBarrier> barrier;
  std::unique_ptr<WorkRange[]> work;
  std::mutex mutex;

  // Scratch, sized by finalize().
  at::Tensor f32_scratch, bf16_scratch;
  std::vector<at::Tensor> thread_scratch;  // per-thread BF16 activations
  at::Tensor trace;                        // [nthr, cap] TSC, when enabled
  std::vector<PrefetchPlan> plans;         // per thread, built on first use
  IndexScratch index;                      // sized by the QSA layers
};

std::vector<std::unique_ptr<Engine>>& engines() {
  static std::vector<std::unique_ptr<Engine>> instances;
  return instances;
}

Engine& get_engine(int64_t handle) {
  TORCH_CHECK(handle >= 0 && handle < (int64_t)engines().size(),
              "qwen4_decode: invalid handle");
  return *engines()[handle];
}

// Step activations of up to kMaxRows rows, row r of each buffer at
// r * its row stride (kLd* below, or W / H).
constexpr int64_t kLdHcDown = 1024;  // hc_down, hc_act, hc_down_f32
constexpr int64_t kLdMixed = 16384;
constexpr int64_t kLdConv = 8192;  // conv_out, core
constexpr int64_t kLdExpert = 8192;
constexpr int64_t kLdShared = 4096;
constexpr int64_t kLdInjection = 64;
constexpr int64_t kLdAttnQ = 4096;
constexpr int64_t kLdIndexQ = 2048;
constexpr int64_t kLdQkScale = 256;

struct Scratch {
  // BF16
  bf16* normed;      // [M][W]; GDN: [M][value_dim] gated norm output
  bf16* gate;        // [M][W]
  bf16* hc_down;     // [M][kLdHcDown]: down_n columns
  bf16* hc_act;      // [M][kLdHcDown]: lowrank columns
  bf16* block_in;    // [M][H]
  bf16* mixed;       // [M][kLdMixed]: GDN qkvz + ba, QSA qkv
  bf16* conv_out;    // [M][kLdConv]: conv_dim columns
  bf16* core;        // [M][kLdConv]: value_dim or Hq * D columns
  bf16* block_out;   // [M][H] attention output (all-reduced)
  bf16* expert_act;  // [M][kLdExpert]: [top_k][expert_inter] SiLU(gate) * up
  bf16* shared_act;  // [M][kLdShared]: shared_inter columns
  bf16* injection;   // [M][hc_count]
  bf16* attn_q;      // [M][kLdAttnQ]: normalized and rotated QSA queries
  bf16* index_q;     // [M][kLdIndexQ]: likewise for the indexer
  // FP32
  float* hc_partial;      // [splits][M][down_n]
  float* hc_down_f32;     // [M][down_n] partial sums when the streams are sharded
  float* block_in_f32;    // [M][H] likewise
  float* gemv_partial;    // [splits][M][n] for GDN and QSA projections
  float* merged_partial;  // [splits][M][merged_n]
  float* qk_scale;        // [M][kLdQkScale]: 2 * Hk
  float* attn_partial;    // [nthr][M][Hq * (D + 2)] split-KV partials
  float* route_weights;   // [M][16]
  int32_t* route_ids;     // [M][16]
};

constexpr int64_t kMaxSplitBuffer = 1 << 20;

Scratch carve(Engine& e) {
  Scratch s;
  bf16* b = e.bf16_scratch.data_ptr<bf16>();
  auto take_b = [&](int64_t ld) {
    bf16* p = b;
    b += at::divup(kMaxRows * ld, 32) * 32;
    return p;
  };
  float* f = e.f32_scratch.data_ptr<float>();
  auto take_f = [&](int64_t n) {
    float* p = f;
    f += at::divup(n, 16) * 16;
    return p;
  };
  const int64_t W = e.hc_count * e.hidden;
  s.normed = take_b(W);
  s.gate = take_b(W);
  s.hc_down = take_b(kLdHcDown);
  s.hc_act = take_b(kLdHcDown);
  s.block_in = take_b(e.hidden);
  s.mixed = take_b(kLdMixed);
  s.conv_out = take_b(kLdConv);
  s.core = take_b(kLdConv);
  s.block_out = take_b(e.hidden);
  s.expert_act = take_b(kLdExpert);
  s.shared_act = take_b(kLdShared);
  s.injection = take_b(kLdInjection);
  s.attn_q = take_b(kLdAttnQ);
  s.index_q = take_b(kLdIndexQ);
  s.hc_partial = take_f(kMaxSplitBuffer);
  s.gemv_partial = take_f(kMaxSplitBuffer);
  s.merged_partial = take_f(kMaxSplitBuffer);
  s.qk_scale = take_f(kMaxRows * kLdQkScale);
  s.attn_partial = take_f(kMaxSplitBuffer);
  s.hc_down_f32 = take_f(kMaxRows * kLdHcDown);
  s.block_in_f32 = take_f(kMaxRows * e.hidden);
  s.route_weights = take_f(kMaxRows * 16);
  s.route_ids = reinterpret_cast<int32_t*>(take_f(kMaxRows * 16));
  return s;
}

int64_t f32_scratch_size(int64_t H) {
  return 4 * kMaxSplitBuffer +
         kMaxRows * (kLdQkScale + kLdHcDown + H + 2 * 16) + 8 * 16;
}

int64_t bf16_scratch_size(int64_t W, int64_t H) {
  return kMaxRows * (2 * W + 2 * kLdHcDown + 2 * H + kLdMixed + 2 * kLdConv +
                     kLdExpert + kLdShared + kLdInjection + kLdAttnQ +
                     kLdIndexQ) +
         32 * 16;
}

// ---------------------------------------------------------------------------
// All-reduce of one row across tensor-parallel ranks
// ---------------------------------------------------------------------------

void all_reduce(Team& team, const Engine& e, bf16* data, int64_t n) {
  if (e.shm != nullptr) {
    shm_allreduce_bf16_thread(e.shm, team.tid, data, n);
    team.sync();
  }
}

// Elements [begin, end) of an n-element all-reduce that thread tid reduces
// (shm_cc_thread's partition): a thread that produced exactly these elements
// can reduce them without waiting for the team.
template <typename T>
std::pair<int64_t, int64_t> reduce_share(int64_t n, int tid, int nthr) {
  constexpr int64_t unit = 256 / sizeof(T);
  const int64_t per = at::divup(at::divup(n, unit), (int64_t)nthr) * unit;
  return {std::min(n, tid * per), std::min(n, (tid + 1) * per)};
}

// This rank's units of 16 up-projection rows: the rows of its own streams.
std::pair<int64_t, int64_t> hc_up_share(const Engine& e, int tid, int nthr) {
  const int64_t first = e.hc_first * e.hidden / 16;
  auto [u0, u1] = share(e.hc_local * e.hidden / 16, tid, nthr);
  return {first + u0, first + u1};
}

// ---------------------------------------------------------------------------
// HyperConnection micro-kernel (single row)
// ---------------------------------------------------------------------------

// M rows of hidden -> combined (the new multi-stream state; may not alias
// hidden), block_in and the new injection. block/injection are the pending
// combine. Row strides: W (hidden, combined), H (block, block_in), hc_count
// (injections).
void hc_mix(Team& team, const Engine& e, const HcWeights& hc, const Scratch& s,
            int64_t M, const bf16* hidden, const bf16* block,
            const bf16* injection, bf16* combined, bf16* block_in,
            bf16* new_injection) {
  const int tid = team.tid, nthr = team.nthr;
  const int64_t streams = e.hc_count, H = e.hidden, W = streams * H;
  const int64_t s0 = e.hc_first, s1 = e.hc_first + e.hc_local;
  const Gemv& down = hc.down_gemv;
  const int64_t down_n = down.n, lowrank = e.lowrank;
  const bf16* norm_weight = hc.norm.data_ptr<bf16>();
  const bool per_stream_weight = hc.norm.numel() == W;
  const bf16* up_w = hc.up.data_ptr<bf16>();
  team.pf.begin_phase();

  auto combined_at = [&](int64_t r, int64_t st, int64_t c, __m512 scale) {
    const int64_t offset = r * W + st * H + c;
    if (block == nullptr) {
      return load_bf16x16(hidden + offset);
    }
    return round_bf16(_mm512_fmadd_ps(load_bf16x16(block + r * H + c), scale,
                                      load_bf16x16(hidden + offset)));
  };
  __m512 scale[kMaxRows][8];
  float rrms[kMaxRows][8];
  auto stream_rms = [&](int64_t r, int64_t st) {
    scale[r][st] = _mm512_set1_ps(
        injection == nullptr
            ? 1.f
            : 2.f * sigmoid(static_cast<float>(injection[r * streams + st]) /
                            streams));
    __m512 sum_sq = _mm512_setzero_ps();
    for (int64_t c = 0; c < H; c += 16) {
      const __m512 v = combined_at(r, st, c, scale[r][st]);
      sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
    }
    rrms[r][st] = 1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / H + e.eps);
  };
  auto normed_at = [&](int64_t r, int64_t el) {
    const int64_t st = el / H;
    const int64_t c = el % H;
    const __m512 y = _mm512_mul_ps(combined_at(r, st, c, scale[r][st]),
                                   _mm512_set1_ps(rrms[r][st]));
    const bf16* wt = norm_weight + (per_stream_weight ? el : c);
    return _mm512_fmadd_ps(y, load_bf16x16(wt), y);
  };
  auto store_rows = [&](int64_t r, int64_t el) {
    if (block != nullptr) {
      const int64_t st = el / H;
      store_bf16x16(combined + r * W + el,
                    combined_at(r, st, el % H, scale[r][st]));
    }
    store_bf16x16(s.normed + r * W + el, normed_at(r, el));
  };

  // One row: every thread needs the norms to normalize its down-projection
  // inputs on the fly. More rows: one (row, stream) per task, and the down
  // projection reads the normalized streams.
  const bool staged = M > 1;
  if (staged) {
    for (int64_t task = tid; task < M * e.hc_local; task += nthr) {
      const int64_t r = task / e.hc_local, st = s0 + task % e.hc_local;
      stream_rms(r, st);
      for (int64_t c = 0; c < H; c += 16) {
        store_rows(r, st * H + c);
      }
    }
    team.sync();
  } else {
    for (int64_t st = s0; st < s1; ++st) {
      stream_rms(0, st);
    }
    auto [v0, v1] = share(e.hc_local * H / 16, tid, nthr);
    for (int64_t i = v0; i < v1; ++i) {
      store_rows(0, s0 * H + i * 16);
    }
  }

  // Down projection, with this thread's up-projection weights prefetched
  // into L2.
  auto [u0, u1] = hc_up_share(e, tid, nthr);
  const char* pf = reinterpret_cast<const char*>(up_w + u0 / 2 * kBlockN * lowrank);
  const char* pf_end = reinterpret_cast<const char*>(
      up_w + std::min(W, at::divup(u1, 2) * kBlockN) * lowrank);
  {
    const int64_t split_units = down_n / 16;
    const int64_t x_ld = 2 * down.split_pairs + 32;
    bf16* x_buffer = e.thread_scratch[tid].data_ptr<bf16>();
    int64_t x_split = -1, e0 = 0;
    run_stealing(team, team.work, down.units(), 2, [&](int64_t lo, int64_t hi) {
      for (int64_t u = lo; u < hi;) {
        const int64_t split = u / split_units;
        const int64_t g = u % split_units;
        const auto [p0, p1] = down.split_range(split);
        if (!staged && x_split != split) {
          // Normalize whole 16-element groups around the (unaligned) split.
          e0 = 2 * p0 / 16 * 16;
          for (int64_t r = 0; r < M; ++r) {
            for (int64_t el = e0; el < 2 * p1; el += 16) {
              store_bf16x16(x_buffer + r * x_ld + el - e0, normed_at(r, el));
            }
          }
          x_split = split;
        }
        const int64_t block = g / 2;
        int64_t block_n;
        const bf16* wb =
            packed_linear::packed_block(down.w, down_n, W, block, block_n);
        const bool both = g % 2 == 0 && block_n == kBlockN && u + 1 < hi &&
                          (u + 1) / split_units == split;
        const int64_t col_off = both ? 0 : (g % 2) * 16;
        const int64_t col = g * 16;
        // dot_m reads x[2 * pair]; the on-the-fly buffer starts at e0.
        const bf16* x = staged ? s.normed : x_buffer - e0;
        __m512 acc0[kMaxRows], acc1[kMaxRows];
        Gemv::dot_m(x, staged ? W : x_ld, M, wb + col_off * 2, block_n * 2, p0,
                    p1, both, acc0, acc1);
        for (int64_t r = 0; r < M; ++r) {
          float* pr = s.hc_partial + (split * M + r) * down_n + col;
          _mm512_storeu_ps(pr, acc0[r]);
          if (both) {
            _mm512_storeu_ps(pr + 16, acc1[r]);
          }
        }
        if (kUpPrefetch) {
          for (int64_t i = 0; i < 2 * (p1 - p0) && pf < pf_end; ++i, pf += 64) {
            _mm_prefetch(pf, _MM_HINT_T1);
          }
        }
        u += both ? 2 : 1;
      }
    });
  }
  team.sync();

  {
    const fVec inv_count(1.f / streams);
    auto finish = [&](int64_t r, int64_t col, __m512 sum) {
      bf16* hd = s.hc_down + r * kLdHcDown;
      store_bf16x16(hd + col, sum);
      if (col < lowrank) {
        const fVec xv = load_fvec(hd + col) * inv_count;
        store_fvec(s.hc_act + r * kLdHcDown + col, xv * sigmoid(xv));
      }
    };
    if (e.hc_sharded()) {
      // Partial sums over this rank's streams ([M][down_n]), reduced across
      // ranks.
      auto [c0, c1] = reduce_share<float>(M * down_n, tid, nthr);
      for (int64_t c = c0; c < c1; c += 16) {
        _mm512_storeu_ps(s.hc_down_f32 + c,
                         down.reduce16(s.hc_partial, M, c / down_n, c % down_n));
      }
      shm_allreduce_f32_thread(e.shm, tid, s.hc_down_f32, M * down_n);
      for (int64_t c = c0; c < c1; c += 16) {
        finish(c / down_n, c % down_n, _mm512_loadu_ps(s.hc_down_f32 + c));
      }
    } else {
      const int64_t groups = down_n / 16;
      for (int64_t chunk = tid; chunk < M * groups; chunk += nthr) {
        const int64_t r = chunk / groups, col = chunk % groups * 16;
        finish(r, col, down.reduce16(s.hc_partial, M, r, col));
      }
    }
  }
  team.sync();

  for (int64_t u = u0; u < u1;) {
    const int64_t b = u / 2;
    const bool both = u % 2 == 0 && u + 1 < u1;
    const bf16* wp = up_w + b * kBlockN * lowrank + (both ? 0 : u % 2 * 32);
    team.pf.step(lowrank / 2);
    __m512 acc0[kMaxRows], acc1[kMaxRows];
    Gemv::dot_m(s.hc_act, kLdHcDown, M, wp, kBlockN * 2, 0, lowrank / 2, both,
                acc0, acc1);
    for (int64_t r = 0; r < M; ++r) {
      bf16* gr = s.gate + r * W + u * 16;
      store_bf16x16(gr, acc0[r]);
      if (both) {
        store_bf16x16(gr + 16, acc1[r]);
      }
    }
    u += both ? 2 : 1;
  }
  team.sync();

  auto stream_sum = [&](int64_t r, int64_t c) {
    fVec acc(0.f);
    for (int64_t st = s0; st < s1; ++st) {
      const int64_t offset = r * W + st * H + c;
      acc = at::vec::fmadd(load_fvec(s.normed + offset),
                           sigmoid(load_fvec(s.gate + offset)), acc);
    }
    return acc;
  };
  const fVec inv_streams(1.f / streams);
  if (e.hc_sharded()) {
    auto [c0, c1] = reduce_share<float>(M * H, tid, nthr);
    for (int64_t c = c0; c < c1; c += 16) {
      stream_sum(c / H, c % H).store(s.block_in_f32 + c);
    }
    shm_allreduce_f32_thread(e.shm, tid, s.block_in_f32, M * H);
    for (int64_t c = c0; c < c1; c += 16) {
      store_fvec(block_in + c, fVec::loadu(s.block_in_f32 + c) * inv_streams);
    }
  } else {
    for (int64_t chunk = tid; chunk < M * H / 16; chunk += nthr) {
      const int64_t r = chunk / (H / 16), c = chunk % (H / 16) * 16;
      store_fvec(block_in + r * H + c, stream_sum(r, c) * inv_streams);
    }
  }
  if (tid == 0) {
    for (int64_t r = 0; r < M; ++r) {
      for (int64_t i = 0; i < hc.num_injection; ++i) {
        new_injection[r * streams + i] = s.hc_down[r * kLdHcDown + lowrank + i];
      }
    }
  }
  team.sync();
}

// ---------------------------------------------------------------------------
// Gated DeltaNet (one decode token per row)
// ---------------------------------------------------------------------------

// M rows of x (stride H) -> out (stride H); row r's state slot is
// meta[r * kMetaCols].
void gdn_decode(Team& team, const Engine& e, const GdnWeights& g,
                const GdnCache& cache, const Scratch& s, int64_t M,
                const int64_t* meta, const bf16* x, bf16* out) {
  const int tid = team.tid, nthr = team.nthr;
  const int64_t H = e.hidden;
  const int64_t conv_dim = g.conv_dim(), Hk = g.num_k_heads,
                Dk = g.head_k_dim, Hv = g.num_v_heads, Dv = g.head_v_dim;
  auto slot = [&](int64_t r) { return meta[r * kMetaCols]; };

  // 1. in_proj: [qkv | z | b | a]. Meanwhile queue the recurrent state of
  //    this thread's step-3 tasks and its out_proj weights.
  team.pf.begin_phase();
  g.in_gemv.run_share(x, H, M, team, s.mixed, kLdMixed, s.gemv_partial);
  team.sync();
  g.in_gemv.finish_share(team, M, s.gemv_partial, s.mixed, kLdMixed);

  // 2. Causal conv update + SiLU, one (row, 128-channel group) per task; q
  //    and k groups also get their L2-norm scale.
  const int64_t state_stride = cache.conv.stride(1);
  const float* taps = g.conv_weight.data_ptr<float>();
  const bf16* bias = g.conv_bias.defined() ? g.conv_bias.data_ptr<bf16>() : nullptr;
  const int64_t group = 128, groups = conv_dim / group;
  for (int64_t task = tid; task < M * groups; task += nthr) {
    const int64_t r = task / groups, t = task % groups;
    bf16* conv_state =
        cache.conv.data_ptr<bf16>() + slot(r) * cache.conv.stride(0);
    const bf16* mixed = s.mixed + r * kLdMixed;
    bf16* conv_out = s.conv_out + r * kLdConv;
    for (int64_t c = t * group; c < (t + 1) * group; c += 16) {
      team.pf.step(2);
      const __m512 x0 = load_bf16x16(conv_state + c);
      const __m512 x1 = load_bf16x16(conv_state + state_stride + c);
      const __m512 x2 = load_bf16x16(conv_state + 2 * state_stride + c);
      const __m512 x3 = load_bf16x16(mixed + c);
      __m512 acc = bias ? load_bf16x16(bias + c) : _mm512_setzero_ps();
      acc = _mm512_fmadd_ps(x1, _mm512_loadu_ps(taps + conv_dim + c), acc);
      acc = _mm512_fmadd_ps(x0, _mm512_loadu_ps(taps + c), acc);
      acc = _mm512_fmadd_ps(x3, _mm512_loadu_ps(taps + 3 * conv_dim + c), acc);
      acc = _mm512_fmadd_ps(x2, _mm512_loadu_ps(taps + 2 * conv_dim + c), acc);
      store_fvec(conv_out + c, fast_silu(fVec(acc)));
      std::memcpy(conv_state + c, conv_state + state_stride + c, 32);
      std::memcpy(conv_state + state_stride + c,
                  conv_state + 2 * state_stride + c, 32);
      std::memcpy(conv_state + 2 * state_stride + c, mixed + c, 32);
    }
    const int64_t head = t * group / Dk;
    if (head < 2 * Hk) {
      const bf16* p = conv_out + head * Dk;
      fVec sum(0.f);
      for (int64_t d = 0; d < Dk; d += 32) {
        auto [v0, v1] = load_float_vec2(p + d);
        sum += v0 * v0;
        sum += v1 * v1;
      }
      s.qk_scale[r * kLdQkScale + head] =
          1.f / std::sqrt(vec_reduce_sum(sum) + 1e-5f);
    }
  }
  team.sync();

  // 3. Gated delta rule, one (row, v head, 32 value columns) per task.
  team.pf.begin_phase();
  const float* A_log = g.A_log.data_ptr<float>();
  const bf16* dt_bias = g.dt_bias.data_ptr<bf16>();
  const fVec scale_vec(1 / std::sqrt(static_cast<double>(Dk)));
  const int64_t chunks = Dv / 32;
  run_stealing(team, team.work, M * Hv * chunks, 1, [&](int64_t task, int64_t) {
    const int64_t r = task / (Hv * chunks);
    const int64_t h = task / chunks % Hv;
    const int64_t dv = task % chunks * 32;
    const int64_t kh = h / (Hv / Hk);
    const bf16* conv_out = s.conv_out + r * kLdConv;
    const bf16* b_ptr = s.mixed + r * kLdMixed + conv_dim + g.value_dim();
    const bf16* a_ptr = b_ptr + Hv;
    const float* qk_scale = s.qk_scale + r * kLdQkScale;
    const bf16* q = conv_out + kh * Dk;
    const bf16* k = conv_out + Hk * Dk + kh * Dk;
    const bf16* v = conv_out + 2 * Hk * Dk + h * Dv;
    const float q_scale = qk_scale[kh];
    const float k_scale = qk_scale[Hk + kh];
    const float g_val =
        -std::exp(A_log[h]) *
        softplus(float(a_ptr[h]) + float(dt_bias[h]), 20.0);
    const fVec ge(std::exp(g_val));
    const fVec beta(1 / (1 + std::exp(-b_ptr[h])));
    float* st = cache.ssm.data_ptr<float>() + slot(r) * cache.ssm.stride(0) +
                h * Dk * Dv + dv;
    fVec kv0(0.f), kv1(0.f);
    for (int64_t di = 0; di < Dk; ++di) {
      const fVec kv(k[di] * k_scale);
      auto [s0, s1] = load_float_vec2(st + di * Dv);
      kv0 = kv0 + s0 * ge * kv;
      kv1 = kv1 + s1 * ge * kv;
    }
    auto [v0, v1] = load_float_vec2(v + dv);
    const fVec dt0 = (v0 - kv0) * beta;
    const fVec dt1 = (v1 - kv1) * beta;
    fVec o0(0.f), o1(0.f);
    for (int64_t di = 0; di < Dk; ++di) {
      team.pf.step(1);
      const fVec qv(q[di] * q_scale);
      const fVec kv(k[di] * k_scale);
      auto [s0, s1] = load_float_vec2(st + di * Dv);
      s0 = s0 * ge + kv * dt0;
      s1 = s1 * ge + kv * dt1;
      o0 = o0 + s0 * qv * scale_vec;
      o1 = o1 + s1 * qv * scale_vec;
      s0.store(st + di * Dv);
      s1.store(st + di * Dv + 16);
    }
    at::vec::convert_from_float<bf16>(o0, o1).store(s.core + r * kLdConv +
                                                    h * Dv + dv);
  });
  team.sync();

  // 4. Gated RMSNorm with z, one (row, v head) per task, then out_proj.
  const int64_t value_dim = g.value_dim();
  const bf16* nw = g.norm_weight.data_ptr<bf16>();
  for (int64_t task = tid; task < M * Hv; task += nthr) {
    const int64_t r = task / Hv, h = task % Hv;
    team.pf.step(8);
    const bf16* xr = s.core + r * kLdConv + h * Dv;
    const bf16* zr = s.mixed + r * kLdMixed + conv_dim + h * Dv;
    __m512 sum_sq = _mm512_setzero_ps();
    for (int64_t d = 0; d < Dv; d += 16) {
      const __m512 v = load_bf16x16(xr + d);
      sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
    }
    const __m512 rrms = _mm512_set1_ps(
        1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / Dv + g.norm_eps));
    for (int64_t d = 0; d < Dv; d += 16) {
      const fVec zv(load_bf16x16(zr + d));
      const fVec sg = fVec(1.f) / (fVec(1.f) + zv.neg().exp());
      const __m512 gate = __m512(g.sigmoid_gate ? sg : zv * sg);
      const __m512 y =
          _mm512_mul_ps(_mm512_mul_ps(load_bf16x16(xr + d), rrms),
                        load_bf16x16(nw + d));
      store_bf16x16(s.normed + r * value_dim + h * Dv + d,
                    _mm512_mul_ps(y, gate));
    }
  }
  team.sync();
  team.pf.begin_phase();
  g.out_gemv.run_share(s.normed, value_dim, M, team, out, H, s.gemv_partial);
  team.sync();
  g.out_gemv.finish_share(team, M, s.gemv_partial, out, H);
}

// ---------------------------------------------------------------------------
// Query-sparse attention (single decode token, dense over the K/V cache)
// ---------------------------------------------------------------------------

constexpr int64_t kMaxQsaHeads = 8;

// out = rope(gemma_rms_norm(x)) for one head: Gemma RMSNorm in FP32 with one
// rounding, then the neox rotation rounding every BF16 multiply and add, like
// the eager PyTorch path.
void norm_rope_head(const bf16* x, int64_t dim, const bf16* weight, float eps,
                    const int64_t* pos, const Rope& rope, bf16* out) {
  float sum_sq = 0.f;
  for (int64_t d = 0; d < dim; ++d) {
    const float f = static_cast<float>(x[d]);
    sum_sq += f * f;
  }
  const float rrms = 1.f / std::sqrt(sum_sq / dim + eps);
  alignas(64) float normed[512];
  for (int64_t d = 0; d < dim; ++d) {
    normed[d] = round_bf16(static_cast<float>(x[d]) * rrms *
                           (static_cast<float>(weight[d]) + 1.f));
  }
  const int64_t half = rope.rotary_dim / 2;
  for (int64_t c = 0; c < half; ++c) {
    const bf16* cs = rope.cos_sin + pos[rope.axis(c)] * rope.rotary_dim;
    const float cos = static_cast<float>(cs[c]);
    const float sin = static_cast<float>(cs[half + c]);
    const float x1 = normed[c];
    const float x2 = normed[half + c];
    out[c] = static_cast<bf16>(round_bf16(x1 * cos) - round_bf16(x2 * sin));
    out[half + c] =
        static_cast<bf16>(round_bf16(x2 * cos) + round_bf16(x1 * sin));
  }
  for (int64_t d = rope.rotary_dim; d < dim; ++d) {
    out[d] = static_cast<bf16>(normed[d]);
  }
}

// Indexer caches of one decode token: pool a completed group of raw keys into
// a normalized, rotated compressed key, then store the raw key (and its
// positions) in the ring of recent keys.
void qsa_update_index_caches(const QsaWeights& q, const QsaCache& cache,
                             const QsaStep& st, const bf16* key) {
  const int64_t Di = q.index_dim, ratio = q.compress_ratio;
  const at::Tensor& raw = cache.raw_key;
  const int64_t ring = raw.size(1);
  auto raw_row = [&](int64_t block, int64_t offset) {
    return raw.data_ptr<bf16>() + block * raw.stride(0) + offset * raw.stride(1);
  };
  const bool has_pos = cache.raw_pos.defined();
  auto pos_row = [&](int64_t block, int64_t offset) {
    const at::Tensor& rp = cache.raw_pos;
    return rp.data_ptr<int64_t>() + block * rp.stride(0) + offset * rp.stride(1);
  };
  const int64_t p = st.position;
  if (st.compressed_slot >= 0 && p >= ratio - 1) {
    alignas(64) bf16 pooled[512];
    alignas(64) bf16 rotated[512];
    for (int64_t d = 0; d < Di; ++d) {
      float acc = 0.f;
      for (int64_t g = 0; g < ratio - 1; ++g) {
        const int64_t pos = p - (ratio - 1 - g);
        acc += static_cast<float>(raw_row(st.state_block, pos % ring)[d]);
      }
      acc += static_cast<float>(key[d]);
      pooled[d] = static_cast<bf16>(acc * (1.f / ratio));
    }
    const int64_t first = p - ratio + 1;
    int64_t first_pos[3] = {first, first, first};
    if (has_pos) {
      const int64_t* src = pos_row(st.state_block, first % ring);
      std::copy(src, src + 3, first_pos);
    }
    norm_rope_head(pooled, Di, q.index_k_norm.data_ptr<bf16>(), q.norm_eps,
                   first_pos, q.rope, rotated);
    const at::Tensor& comp = cache.compressed;
    const int64_t page = comp.size(1);
    const int64_t offset = (st.compressed_slot / page) * comp.stride(0) +
                           (st.compressed_slot % page) * comp.stride(1);
    if (comp.scalar_type() == at::kBFloat16) {
      std::copy(rotated, rotated + Di, comp.data_ptr<bf16>() + offset);
    } else {
      auto* dst = comp.data_ptr<c10::Float8_e4m3fn>() + offset;
      for (int64_t d = 0; d < Di; ++d) {
        dst[d] = c10::Float8_e4m3fn(static_cast<float>(rotated[d]));
      }
    }
  }
  const int64_t block = st.raw_slot / ring, offset = st.raw_slot % ring;
  std::copy(key, key + Di, raw_row(block, offset));
  if (has_pos) {
    std::copy(st.rope_pos, st.rope_pos + 3, pos_row(block, offset));
  }
}

// Indexer score of one compressed key: the sum over heads of relu(q . k),
// accumulated like paged_mqa_logits_cpu.
inline float index_score(const __m512bh (*qh)[4], int64_t heads,
                         const __m512bh k[4]) {
  float sum = 0.f;
  for (int64_t h = 0; h < heads; ++h) {
    __m512 acc0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[0], qh[h][0]);
    __m512 acc1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[1], qh[h][1]);
    acc0 = _mm512_dpbf16_ps(acc0, k[2], qh[h][2]);
    acc1 = _mm512_dpbf16_ps(acc1, k[3], qh[h][3]);
    sum += std::max(_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)), 0.f);
  }
  return sum;
}

// Scores this thread's share of the visible compressed blocks of row r and
// keeps its best block_topk of them (see IndexScratch::Candidate).
void index_score_share(Team& team, Engine& e, const QsaWeights& q,
                       const QsaCache& cache, const bf16* index_q, int64_t r,
                       const int32_t* comp_table, int64_t comp_pages,
                       int64_t visible) {
  IndexScratch& ix = e.index;
  const at::Tensor& comp = cache.compressed;
  const int64_t page = comp.size(1);
  const bool fp8 = comp.scalar_type() != at::kBFloat16;
  const char* base = static_cast<const char*>(comp.data_ptr());
  const int64_t row_bytes = comp.stride(1) * comp.element_size();
  const int64_t page_bytes = comp.stride(0) * comp.element_size();
  __m512bh qh[8][4];
  for (int64_t h = 0; h < q.index_heads; ++h) {
    for (int i = 0; i < 4; ++i) {
      qh[h][i] = (__m512bh)_mm512_loadu_si512(index_q + h * 128 + i * 32);
    }
  }
  const float score_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  auto [c0, c1] = share(visible, team.tid, team.nthr);
  IndexScratch::Candidate* cand = ix.candidates.data() + team.tid * ix.per_thread;
  int64_t n = 0;
  for (int64_t c = c0; c < c1; ++c) {
    team.pf.step(1);
    const int64_t lp = c / page;
    const int64_t pp = lp < comp_pages ? comp_table[lp] : -1;
    if (pp < 0 || pp >= comp.size(0)) {
      continue;  // -inf: never selected
    }
    const char* row = base + pp * page_bytes + (c % page) * row_bytes;
    __m512bh k[4];
    for (int i = 0; i < 4; ++i) {
      k[i] = fp8 ? CVT_FP8_TO_BF16(_mm256_loadu_si256(
                       reinterpret_cast<const __m256i*>(row + i * 32)))
                 : (__m512bh)_mm512_loadu_si512(row + i * 64);
    }
    const float score = index_score(qh, q.index_heads, k) * score_scale;
    if (std::isfinite(score)) {
      cand[n++] = {score, static_cast<int32_t>(c)};
    }
  }
  const int64_t keep = std::min(n, q.block_topk());
  std::nth_element(cand, cand + keep, cand + n);
  const int64_t slot = r * team.nthr + team.tid;
  std::copy(cand, cand + keep, ix.kept.begin() + slot * ix.topk);
  ix.num_kept[slot] = keep;
}

// Merges the threads' candidates of row r into its top-k blocks and turns
// them, in ascending order, plus the open group's tokens, into K/V units.
void index_select_units(Engine& e, const QsaWeights& q, const QsaStep& st,
                        int64_t r) {
  IndexScratch& ix = e.index;
  const int64_t ratio = q.compress_ratio;
  IndexScratch::Candidate* cand = ix.kept.data() + r * e.nthr * ix.topk;
  int64_t n = 0;
  for (int t = 0; t < e.nthr; ++t) {
    const int64_t k = ix.num_kept[r * e.nthr + t];
    std::copy(cand + t * ix.topk, cand + t * ix.topk + k, cand + n);
    n += k;
  }
  const int64_t keep = std::min(n, q.block_topk());
  std::nth_element(cand, cand + keep, cand + n);
  std::sort(cand, cand + keep,
            [](const auto& a, const auto& b) { return a.index < b.index; });
  KvUnit* units = ix.units.data() + r * ix.unit_cap;
  int64_t num = 0;
  auto add_token = [&](int64_t t) {
    const int32_t g = static_cast<int32_t>(t / 16);
    if (num == 0 || units[num - 1].group != g) {
      units[num++] = {g, 0u};
    }
    units[num - 1].mask |= 1u << (t % 16);
  };
  for (int64_t i = 0; i < keep; ++i) {
    const int64_t b = cand[i].index;
    for (int64_t o = 0; o < ratio; ++o) {
      if (b * ratio + o < st.seq_len) {
        add_token(b * ratio + o);
      }
    }
  }
  const int64_t tail = (st.position + 1) / ratio * ratio;
  const int64_t tail_end =
      std::min({st.position + 1, tail + ratio - 1, st.seq_len});
  for (int64_t t = tail; t < tail_end; ++t) {
    add_token(t);
  }
  ix.num_units[r] = num;
}

// M rows of x (stride H) -> out (stride H); row r's step is meta row r.
void qsa_decode(Team& team, Engine& e, const QsaWeights& q,
                const QsaCache& cache, const Scratch& s, int64_t M,
                const int64_t* meta,
                const std::vector<std::pair<const int32_t*, int64_t>>& tables,
                const bf16* x, bf16* out) {
  const int tid = team.tid, nthr = team.nthr;
  const int64_t H = e.hidden, Hq = q.num_heads, D = q.head_dim;
  auto step = [&](int64_t r) -> const QsaStep& {
    return *reinterpret_cast<const QsaStep*>(meta + r * kMetaCols);
  };

  // 1. [q and gate | k | v | indexer q | indexer k] projection.
  team.pf.begin_phase();
  q.qkv_gemv.run_share(x, H, M, team, s.mixed, kLdMixed, s.gemv_partial);
  team.sync();
  q.qkv_gemv.finish_share(team, M, s.gemv_partial, s.mixed, kLdMixed);

  // 2. Per row: norm and rotate the queries (one head per task); norm,
  //    rotate and store the key and value; update the indexer caches; norm
  //    and rotate the indexer queries of sparse rows.
  const at::Tensor& kv = cache.kv;
  const int64_t B = kv.size(2);
  bf16* kv_base = kv.data_ptr<bf16>();
  const int64_t row_tasks = Hq + 2 + q.index_heads;
  bool any_sparse = false;
  for (int64_t r = 0; r < M; ++r) {
    any_sparse |= step(r).sparse(q);
  }
  for (int64_t task = tid; task < M * row_tasks; task += nthr) {
    const int64_t r = task / row_tasks, t = task % row_tasks;
    const QsaStep& st = step(r);
    const bf16* mixed = s.mixed + r * kLdMixed;
    const bf16* k_raw = mixed + 2 * q.q_size();
    if (t >= Hq + 2) {
      if (!st.sparse(q)) {
        continue;
      }
      const int64_t h = t - Hq - 2;
      bf16* qi = s.index_q + r * kLdIndexQ + h * q.index_dim;
      norm_rope_head(mixed + q.index_q_offset() + h * q.index_dim, q.index_dim,
                     q.index_q_norm.data_ptr<bf16>(), q.norm_eps, st.rope_pos,
                     q.rope, qi);
      if (cache.compressed.scalar_type() != at::kBFloat16) {
        for (int64_t d = 0; d < q.index_dim; ++d) {
          qi[d] = static_cast<bf16>(static_cast<float>(
              c10::Float8_e4m3fn(static_cast<float>(qi[d]))));
        }
      }
    } else if (t < Hq) {
      norm_rope_head(mixed + t * 2 * D, D, q.q_norm.data_ptr<bf16>(),
                     q.norm_eps, st.rope_pos, q.rope,
                     s.attn_q + r * kLdAttnQ + t * D);
    } else if (t == Hq) {
      alignas(64) bf16 key[512];
      norm_rope_head(k_raw, D, q.k_norm.data_ptr<bf16>(), q.norm_eps,
                     st.rope_pos, q.rope, key);
      const int64_t off = st.kv_slot % B;
      bf16* kb = kv_base + st.kv_slot / B * kv.stride(0);
      // AMX layout: keys as [16-token group][D / 2][16 tokens][2], values as
      // [D / 16][B / 2][16][2].
      int32_t* kd = reinterpret_cast<int32_t*>(kb) + off / 16 * (8 * D) + off % 16;
      const int32_t* ks = reinterpret_cast<const int32_t*>(key);
      for (int64_t j = 0; j < D / 2; ++j) {
        kd[j * 16] = ks[j];
      }
      const bf16* v = k_raw + D;
      bf16* vd = kb + B * D + off / 2 * 32 + off % 2;
      for (int64_t i = 0; i < D / 16; ++i) {
        for (int64_t j = 0; j < 16; ++j) {
          vd[i * B * 16 + j * 2] = v[i * 16 + j];
        }
      }
    } else {
      qsa_update_index_caches(q, cache, st, mixed + q.index_k_offset());
    }
  }
  team.sync();

  // Sparse rows: score their visible compressed blocks, then select each
  // row's top-k (one row per thread).
  if (any_sparse) {
    for (int64_t r = 0; r < M; ++r) {
      const QsaStep& st = step(r);
      if (!st.sparse(q)) {
        continue;
      }
      const auto& comp = tables[st.compressed_block_table];
      const int64_t visible = std::min(
          {(st.position + 1) / q.compress_ratio, st.seq_len / q.compress_ratio,
           comp.second * cache.compressed.size(1)});
      index_score_share(team, e, q, cache, s.index_q + r * kLdIndexQ, r,
                        comp.first, comp.second, visible);
    }
    team.sync();
    for (int64_t r = tid; r < M; r += nthr) {
      if (step(r).sparse(q)) {
        index_select_units(e, q, step(r), r);
      }
    }
    team.sync();
  }

  // 3. Split-KV attention: the 16-token units of all rows (all of a row's
  //    groups when dense) are split evenly over the threads; each runs online
  //    softmax over its range, for all heads, into per-row partials.
  const int64_t part_size = Hq * (D + 2);
  {
    int64_t unit_end[kMaxRows];
    int64_t total = 0;
    for (int64_t r = 0; r < M; ++r) {
      const QsaStep& st = step(r);
      total += st.sparse(q) ? e.index.num_units[r]
                            : at::divup(st.seq_len, (int64_t)16);
      unit_end[r] = total;
    }
    auto [g0, g1] = share(total, tid, nthr);
    for (int64_t r = 0; r < M; ++r) {
      float* part = s.attn_partial + (tid * M + r) * part_size;
      std::fill(part, part + Hq, -std::numeric_limits<float>::infinity());
      std::fill(part + Hq, part + part_size, 0.f);
    }
    const __m512 scale = _mm512_set1_ps(q.scale);
    int64_t r = 0;
    for (int64_t gu = g0; gu < g1; ++gu) {
      while (gu >= unit_end[r]) {
        ++r;
      }
      const QsaStep& st = step(r);
      const bool sparse = st.sparse(q);
      const int64_t u = gu - (r == 0 ? 0 : unit_end[r - 1]);
      const KvUnit* units = e.index.units.data() + r * e.index.unit_cap;
      const int32_t* block_table = tables[st.block_table].first;
      float* part = s.attn_partial + (tid * M + r) * part_size;
      float* m = part;
      float* l = part + Hq;
      float* acc = part + 2 * Hq;
      const int32_t* qw = reinterpret_cast<const int32_t*>(s.attn_q + r * kLdAttnQ);
      const int64_t g = sparse ? units[u].group : u;
      const int64_t t0 = g * 16;
      const uint32_t lanes =
          sparse ? units[u].mask
                 : (1u << std::min<int64_t>(16, st.seq_len - t0)) - 1;
      const int64_t off0 = t0 % B;
      const bf16* kb = kv_base + block_table[t0 / B] * kv.stride(0);
      const int32_t* kp = reinterpret_cast<const int32_t*>(kb) + off0 / 16 * (8 * D);
      __m512 sc[kMaxQsaHeads];
      for (int64_t h = 0; h < Hq; ++h) {
        sc[h] = _mm512_setzero_ps();
      }
      for (int64_t j = 0; j < D / 2; ++j) {
        const __m512bh kv16 = (__m512bh)_mm512_loadu_si512(kp + j * 16);
        for (int64_t h = 0; h < Hq; ++h) {
          sc[h] = _mm512_dpbf16_ps(
              sc[h], (__m512bh)_mm512_set1_epi32(qw[h * D / 2 + j]), kv16);
        }
      }
      const __mmask16 valid = static_cast<__mmask16>(lanes);
      alignas(64) int32_t p_pairs[kMaxQsaHeads][8];
      float corr[kMaxQsaHeads];
      for (int64_t h = 0; h < Hq; ++h) {
        const __m512 sv = _mm512_mask_mov_ps(
            _mm512_set1_ps(-std::numeric_limits<float>::infinity()), valid,
            _mm512_mul_ps(sc[h], scale));
        const float new_m = std::max(m[h], _mm512_reduce_max_ps(sv));
        corr[h] = std::exp(m[h] - new_m);
        m[h] = new_m;
        const __m512 pv = _mm512_maskz_mov_ps(
            valid, __m512(fVec(_mm512_sub_ps(sv, _mm512_set1_ps(new_m))).exp_u20()));
        l[h] = l[h] * corr[h] + _mm512_reduce_add_ps(pv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_pairs[h]),
                            (__m256i)_mm512_cvtneps_pbh(pv));
      }
      // Values of the other tokens may be stale: mask them.
      const int64_t pairs = (32 - __builtin_clz(lanes) + 1) / 2;
      const bf16* vb = kb + B * D + off0 / 2 * 32;
      for (int64_t i = 0; i < D / 16; ++i) {
        __m512 a[kMaxQsaHeads];
        for (int64_t h = 0; h < Hq; ++h) {
          a[h] = _mm512_mul_ps(_mm512_loadu_ps(acc + h * D + i * 16),
                               _mm512_set1_ps(corr[h]));
        }
        for (int64_t sp = 0; sp < pairs; ++sp) {
          const uint32_t pair = (lanes >> (2 * sp)) & 3u;
          if (pair == 0) {
            continue;
          }
          __m512i vv = _mm512_loadu_si512(vb + i * B * 16 + sp * 32);
          if (pair != 3u) {
            vv = _mm512_maskz_mov_epi16(pair == 1u ? 0x55555555u : 0xAAAAAAAAu, vv);
          }
          for (int64_t h = 0; h < Hq; ++h) {
            a[h] = _mm512_dpbf16_ps(a[h], (__m512bh)_mm512_set1_epi32(p_pairs[h][sp]),
                                    (__m512bh)vv);
          }
        }
        for (int64_t h = 0; h < Hq; ++h) {
          _mm512_storeu_ps(acc + h * D + i * 16, a[h]);
        }
      }
    }
  }
  team.sync();

  // 4. Combine the partials, then apply the sigmoid output gate.
  const int64_t chunks = Hq * D / 16;
  for (int64_t task = tid; task < M * chunks; task += nthr) {
    const int64_t r = task / chunks;
    const int64_t h = task % chunks / (D / 16);
    const int64_t c = task % (D / 16) * 16;
    auto part_of = [&](int t) {
      return s.attn_partial + (t * M + r) * part_size;
    };
    float max_m = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < nthr; ++t) {
      max_m = std::max(max_m, part_of(t)[h]);
    }
    float sum = 0.f;
    __m512 acc = _mm512_setzero_ps();
    for (int t = 0; t < nthr; ++t) {
      const float* part = part_of(t);
      if (part[Hq + h] == 0.f) {
        continue;
      }
      const float w = std::exp(part[h] - max_m);
      sum += part[Hq + h] * w;
      acc = _mm512_fmadd_ps(_mm512_loadu_ps(part + 2 * Hq + h * D + c),
                            _mm512_set1_ps(w), acc);
    }
    const __m512 o = round_bf16(_mm512_div_ps(acc, _mm512_set1_ps(sum)));
    const fVec gate(load_bf16x16(s.mixed + r * kLdMixed + h * 2 * D + D + c));
    const __m512 sg = round_bf16(__m512(sigmoid(gate)));
    store_bf16x16(s.core + r * kLdConv + h * D + c, _mm512_mul_ps(o, sg));
  }
  team.sync();

  // 5. o_proj.
  team.pf.begin_phase();
  q.o_gemv.run_share(s.core, kLdConv, M, team, out, H, s.gemv_partial);
  team.sync();
  q.o_gemv.finish_share(team, M, s.gemv_partial, out, H);
}

// ---------------------------------------------------------------------------
// Sparse MoE block with MXFP4 routed experts
// ---------------------------------------------------------------------------

// M rows of x (stride H) -> out (stride H).
void moe_decode(Team& team, const Engine& e, const MoeWeights& m,
                const Scratch& s, int64_t M, const bf16* x, bf16* out) {
  const int tid = team.tid, nthr = team.nthr;
  const int64_t H = e.hidden, E = m.num_experts, top_k = m.top_k;
  const int64_t I = m.expert_inter, SI = m.shared_inter;
  const Gemv& mg = m.merged_gemv;

  // 1. Router logits, shared gate_up and shared gate logit in one GEMV.
  team.pf.begin_phase();
  mg.run_share(x, H, M, team, nullptr, 0, s.merged_partial);
  team.sync();

  // 2. Top-k routing, one row per thread.
  for (int64_t r = tid; r < M; r += nthr) {
    alignas(64) bf16 logits[512];
    for (int64_t c = 0; c < E; c += 16) {
      store_bf16x16(logits + c, mg.reduce16(s.merged_partial, M, r, c));
    }
    int32_t order[512];
    std::iota(order, order + E, 0);
    std::partial_sort(order, order + top_k, order + E, [&](int32_t a, int32_t b) {
      const float va = static_cast<float>(logits[a]);
      const float vb = static_cast<float>(logits[b]);
      return va > vb || (va == vb && a < b);
    });
    const float max_logit = static_cast<float>(logits[order[0]]);
    float* weights = s.route_weights + r * 16;
    float sum = 0.f;
    for (int64_t i = 0; i < top_k; ++i) {
      weights[i] = std::exp(static_cast<float>(logits[order[i]]) - max_logit);
      sum += weights[i];
    }
    for (int64_t i = 0; i < top_k; ++i) {
      weights[i] = round_bf16(weights[i] / sum);
      s.route_ids[r * 16 + i] = order[i];
    }
  }
  team.sync();

  // 3. SiLU(gate) * up of every routed expert, one (row, expert, 32 columns)
  //    per task, plus the shared expert's activation as extra tasks.
  const int64_t inter_blocks = I / kBlockN;
  const int64_t w13_row = get_row_size<uint8_t>(H);
  const int64_t w2_row = get_row_size<uint8_t>(I);
  const int64_t block_k = 32;
  const uint8_t* w13 = m.w13.data_ptr<uint8_t>();
  const uint8_t* w2 = m.w2.data_ptr<uint8_t>();
  const uint8_t* w13_scale = m.w13_scale.data_ptr<uint8_t>();
  const uint8_t* w2_scale = m.w2_scale.data_ptr<uint8_t>();
  const int64_t expert_tasks = M * top_k * inter_blocks;
  const int64_t shared_groups = SI / 16;
  run_stealing(team, team.work, expert_tasks + M * shared_groups, 1,
               [&](int64_t task, int64_t) {
    if (task < expert_tasks) {
      const int64_t r = task / (top_k * inter_blocks);
      const int64_t pair = task / inter_blocks % top_k;
      const int64_t b = task % inter_blocks;
      const int64_t expert = s.route_ids[r * 16 + pair];
      alignas(64) bf16 gu[2][kBlockN];
      for (int half = 0; half < 2; ++half) {
        const int64_t row = expert * 2 * I + half * I + b * kBlockN;
        team.pf.step(32);
        tinygemm_kernel<bf16>(x + r * H, w13 + row * w13_row, gu[half], nullptr,
                              nullptr, nullptr, w13_scale + row * (H / block_k),
                              1, kBlockN, H, H, kBlockN, kBlockN, false, block_k);
      }
      bf16* act = s.expert_act + r * kLdExpert + pair * I + b * kBlockN;
      for (int64_t c = 0; c < kBlockN; c += 16) {
        const fVec gv(load_bf16x16(gu[0] + c));
        const fVec uv(load_bf16x16(gu[1] + c));
        store_bf16x16(act + c, __m512(fast_silu(gv) * uv));
      }
    } else {
      const int64_t r = (task - expert_tasks) / shared_groups;
      const int64_t c = (task - expert_tasks) % shared_groups * 16;
      const fVec gv(round_bf16(mg.reduce16(s.merged_partial, M, r, E + c)));
      const fVec uv(round_bf16(mg.reduce16(s.merged_partial, M, r, E + SI + c)));
      store_bf16x16(s.shared_act + r * kLdShared + c,
                    __m512(gv * sigmoid(gv) * uv));
    }
  });
  team.sync();

  // 4. Down projections per 32 output columns: weighted routed experts plus
  //    the sigmoid-gated shared expert.
  __m512 shared_gate[kMaxRows];
  for (int64_t r = 0; r < M; ++r) {
    const float gate_logit = round_bf16(
        _mm512_cvtss_f32(mg.reduce16(s.merged_partial, M, r, E + 2 * SI)));
    shared_gate[r] =
        _mm512_set1_ps(round_bf16(1.f / (1.f + std::exp(-gate_logit))));
  }
  const bf16* sd = m.shared_down.data_ptr<bf16>();
  team.pf.begin_phase();
  run_stealing(team, team.work, H / kBlockN * M, 1, [&](int64_t task, int64_t) {
    const int64_t ob = task / M, r = task % M;
    team.pf.step(32);
    // Shared expert down projection for these 32 columns.
    __m512 sh0, sh1;
    Gemv::dot_rows<1>(s.shared_act + r * kLdShared, 0, sd + ob * kBlockN * SI,
                      kBlockN * 2, 0, SI / 2, true, &sh0, &sh1);
    alignas(64) bf16 expert_out[kBlockN];
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int64_t i = 0; i < top_k; ++i) {
      const int64_t expert = s.route_ids[r * 16 + i];
      tinygemm_kernel<bf16>(
          s.expert_act + r * kLdExpert + i * I,
          w2 + (expert * H + ob * kBlockN) * w2_row, expert_out, nullptr,
          nullptr, nullptr,
          w2_scale + (expert * H + ob * kBlockN) * (I / block_k), 1, kBlockN,
          I, I, kBlockN, kBlockN, false, block_k);
      const __m512 wt = _mm512_set1_ps(s.route_weights[r * 16 + i]);
      acc0 = _mm512_add_ps(
          acc0, round_bf16(_mm512_mul_ps(load_bf16x16(expert_out), wt)));
      acc1 = _mm512_add_ps(
          acc1, round_bf16(_mm512_mul_ps(load_bf16x16(expert_out + 16), wt)));
    }
    bf16* o = out + r * H + ob * kBlockN;
    store_bf16x16(o, _mm512_add_ps(round_bf16(acc0),
                                   round_bf16(_mm512_mul_ps(
                                       round_bf16(sh0), shared_gate[r]))));
    store_bf16x16(o + 16, _mm512_add_ps(round_bf16(acc1),
                                        round_bf16(_mm512_mul_ps(
                                            round_bf16(sh1), shared_gate[r]))));
  });
  team.sync();
}

// Each thread's share of every streaming phase, in execution order; must
// match the begin_phase() calls of the micro-kernels.
void build_plans(Engine& e) {
  e.plans.assign(e.nthr, PrefetchPlan());
  for (int tid = 0; tid < e.nthr; ++tid) {
    PrefetchPlan& plan = e.plans[tid];
    auto add_hc = [&](const HcWeights& hc) {
      plan.begin_phase();
      hc.down_gemv.add_share(plan, tid, e.nthr);
      auto [u0, u1] = hc_up_share(e, tid, e.nthr);
      const bf16* up = hc.up.data_ptr<bf16>();
      plan.add(up + u0 / 2 * kBlockN * e.lowrank,
               (at::divup(u1, 2) - u0 / 2) * kBlockN * e.lowrank * sizeof(bf16));
    };
    for (int32_t l = 0; l < static_cast<int32_t>(e.layers.size()); ++l) {
      const Layer& layer = e.layers[l];
      plan.layer_phase.push_back(plan.phase_first.size());
      add_hc(layer.attn_hc);
      if (layer.is_qsa) {
        plan.begin_phase();
        layer.qsa.qkv_gemv.add_share(plan, tid, e.nthr);
        plan.begin_phase();
        layer.qsa.o_gemv.add_share(plan, tid, e.nthr);
      } else {
        const GdnWeights& g = layer.gdn;
        plan.begin_phase();
        g.in_gemv.add_share(plan, tid, e.nthr);
        plan.begin_phase();
        const float* ssm = layer.cache.ssm.data_ptr<float>();
        const int64_t chunks = g.head_v_dim / 32;
        // Row 0's share of the recurrence (see run_stealing).
        const int64_t tasks = g.num_v_heads * chunks;
        for (int64_t task = tasks * tid / e.nthr;
             task < tasks * (tid + 1) / e.nthr; ++task) {
          plan.add(ssm + (task / chunks * g.head_k_dim * g.head_v_dim +
                          task % chunks * 32),
                   32 * sizeof(float), g.head_v_dim * sizeof(float),
                   g.head_k_dim, l);
        }
        plan.begin_phase();
        g.out_gemv.add_share(plan, tid, e.nthr);
      }
      add_hc(layer.mlp_hc);
      plan.begin_phase();
      layer.moe.merged_gemv.add_share(plan, tid, e.nthr);
      plan.begin_phase();
      const int64_t SI = layer.moe.shared_inter;
      const int64_t blocks = e.hidden / kBlockN;
      for (int64_t ob = blocks * tid / e.nthr; ob < blocks * (tid + 1) / e.nthr;
           ++ob) {
        plan.add(layer.moe.shared_down.data_ptr<bf16>() + ob * kBlockN * SI,
                 kBlockN * SI * sizeof(bf16));
      }
    }
    plan.begin_phase();  // sentinel
  }
}

// ---------------------------------------------------------------------------
// Decoder layers
// ---------------------------------------------------------------------------

// Runs layers [l0, l1) on M decode rows. hidden ([2][M][W]: the state, then
// room for the ping-pong copy), block ([M][H]) and injection ([M][hc_count])
// carry the multi-stream state and the pending combine in and out. meta is
// [layers][M][kMetaCols].
void run_layers(Engine& e, int64_t M, bf16* hidden, bf16* block,
                bf16* injection, bool has_pending, const int64_t* meta,
                const std::vector<std::pair<const int32_t*, int64_t>>& block_tables,
                int64_t l0, int64_t l1) {
  const int64_t W = e.hc_count * e.hidden, H = e.hidden;
  const Scratch s = carve(e);
  if (e.plans.empty()) {
    build_plans(e);
  }
  // Layers of different KV cache groups have different state slots; the
  // prefetch plans cover row 0's.
  std::vector<int64_t> ssm_offsets(e.layers.size(), 0);
  for (int64_t l = l0; l < l1; ++l) {
    if (!e.layers[l].is_qsa) {
      ssm_offsets[l] = meta[l * M * kMetaCols] *
                       e.layers[l].cache.ssm.stride(0) * sizeof(float);
    }
  }
  e.barrier->reset();
  if (e.trace.defined()) {
    e.barrier->trace = reinterpret_cast<uint64_t*>(e.trace.data_ptr<int64_t>());
    e.barrier->trace_cap = e.trace.size(1);
  }
#pragma omp parallel num_threads(e.nthr)
  {
    Team team{omp_get_thread_num(), e.nthr, e.barrier.get(), e.work.get()};
    team.pf.start(&e.plans[team.tid], e.plans[team.tid].layer_phase[l0],
                  ssm_offsets.data());
    if (M >= kAmxMinRows) {
      configure_tiles(M);
    }
    if (e.trace.defined()) {
      e.barrier->trace[team.tid * e.barrier->trace_cap] = __rdtsc();
    }
    bf16* cur = hidden;
    bf16* next = hidden + M * W;
    bool pending = has_pending;
    for (int64_t l = l0; l < l1; ++l) {
      const Layer& layer = e.layers[l];
      hc_mix(team, e, layer.attn_hc, s, M, cur, pending ? block : nullptr,
             pending ? injection : nullptr, next, s.block_in, s.injection);
      if (pending) {
        std::swap(cur, next);
      }
      const int64_t* m = meta + l * M * kMetaCols;
      if (layer.is_qsa) {
        qsa_decode(team, e, layer.qsa, layer.qsa_cache, s, M, m, block_tables,
                   s.block_in, s.block_out);
      } else {
        gdn_decode(team, e, layer.gdn, layer.cache, s, M, m, s.block_in,
                   s.block_out);
      }
      all_reduce(team, e, s.block_out, M * H);
      hc_mix(team, e, layer.mlp_hc, s, M, cur, s.block_out, s.injection, next,
             s.block_in, injection);
      std::swap(cur, next);
      moe_decode(team, e, layer.moe, s, M, s.block_in, block);
      all_reduce(team, e, block, M * H);
      pending = true;
    }
    if (e.hc_sharded()) {
      // Gather the streams of all ranks: zero the others, then sum.
      const int64_t c_first = e.hc_first * H;
      const int64_t c_last = c_first + e.hc_local * H;
      auto [c0, c1] = reduce_share<bf16>(M * W, team.tid, team.nthr);
      for (int64_t c = c0; c < c1; ++c) {
        if (c % W < c_first || c % W >= c_last) {
          cur[c] = bf16(0.f);
        }
      }
      shm_allreduce_bf16_thread(e.shm, team.tid, cur, M * W);
      team.sync();
    }
    if (team.tid == 0 && cur != hidden) {
      std::memcpy(hidden, cur, M * W * sizeof(bf16));
    }
    if (M >= kAmxMinRows) {
      _tile_release();
    }
  }
}

// The HyperConnections and the MoE block of a decoder layer.
// hc: [attn_norm, attn_down, attn_up, mlp_norm, mlp_down, mlp_up], down/up
// packed by convert_weight_packed.
// moe: [merged (packed [router | shared gate_up | shared gate pad 16, H]),
//       w13, w2, w13_scale, w2_scale, shared_down (packed)].
Layer make_layer(const Engine& e, const std::vector<at::Tensor>& hc,
                 const std::vector<at::Tensor>& moe, int64_t num_experts,
                 int64_t top_k) {
  TORCH_CHECK(hc.size() == 6 && moe.size() == 6);
  Layer layer;
  auto make_hc = [&](int i, int64_t num_injection) {
    HcWeights w;
    w.norm = hc[i].contiguous();
    w.down = hc[i + 1];
    w.up = hc[i + 2];
    w.num_injection = num_injection;
    w.down_gemv = Gemv(w.down, e.nthr, 4, e.hc_first * e.hidden,
                       (e.hc_first + e.hc_local) * e.hidden);
    // hc_gated_residual_mix_cpu's K split.
    const int64_t pairs = e.hc_local * e.hidden / 2;
    const int64_t blocks = at::divup(w.down.size(0), (int64_t)kBlockN);
    w.down_gemv.split_pairs =
        at::divup(pairs, packed_linear::num_k_splits(blocks, pairs, 256));
    w.down_gemv.splits = at::divup(pairs, w.down_gemv.split_pairs);
    TORCH_CHECK(w.down_gemv.split_pairs <= 2048);
    TORCH_CHECK(w.down_gemv.splits * kMaxRows * w.down.size(0) <= kMaxSplitBuffer);
    return w;
  };
  layer.attn_hc = make_hc(0, e.hc_count);
  layer.mlp_hc = make_hc(3, e.hc_count);

  MoeWeights& m = layer.moe;
  m.merged = moe[0];
  m.w13 = moe[1];
  m.w2 = moe[2];
  m.w13_scale = moe[3];
  m.w2_scale = moe[4];
  m.shared_down = moe[5];
  TORCH_CHECK(m.w13.scalar_type() == at::kByte, "qwen4_decode: MXFP4 experts");
  m.num_experts = num_experts;
  m.top_k = top_k;
  m.expert_inter = m.w13.size(1) / 2;
  m.shared_inter = m.shared_down.size(1);
  TORCH_CHECK(m.merged.size(0) == at::divup(num_experts + 2 * m.shared_inter + 1, 16) * 16);
  TORCH_CHECK(top_k <= 16 && num_experts <= 512);
  m.merged_gemv = Gemv(m.merged, e.nthr);
  TORCH_CHECK(m.merged_gemv.splits > 1 &&
              top_k * m.expert_inter <= kLdExpert && m.shared_inter <= kLdShared);
  return layer;
}

void add_layer(Engine& e, Layer&& layer) {
  std::lock_guard<std::mutex> guard(e.mutex);
  e.layers.push_back(std::move(layer));
  e.plans.clear();
}

}  // namespace

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

// The HyperConnection streams are split evenly over hc_ranks ranks (1: every
// rank runs all of them).
int64_t qwen4_decode_create(int64_t shm_handle, int64_t hidden,
                            int64_t hc_count, int64_t lowrank, double eps,
                            int64_t hc_rank, int64_t hc_ranks) {
  TORCH_CHECK(hc_ranks >= 1 && hc_count % hc_ranks == 0 && hc_rank >= 0 &&
              hc_rank < hc_ranks && (hc_ranks == 1 || shm_handle >= 0));
  auto e = std::make_unique<Engine>();
  e->nthr = at::get_num_threads();
  e->hidden = hidden;
  e->hc_count = hc_count;
  e->hc_local = hc_count / hc_ranks;
  e->hc_first = hc_rank * e->hc_local;
  e->lowrank = lowrank;
  e->eps = static_cast<float>(eps);
  if (shm_handle >= 0) {
    int64_t thread_num = 0;
    e->shm = shm_thread_contexts(shm_handle, thread_num);
    TORCH_CHECK(thread_num == e->nthr,
                "qwen4_decode: the all-reduce uses ", thread_num,
                " threads but the OpenMP team has ", e->nthr);
  }
  const char* fanin = std::getenv("QWEN4_DECODE_FANIN");
  e->barrier = std::make_unique<TeamBarrier>(
      e->nthr, fanin ? std::atoi(fanin) : e->nthr);
  e->work = std::make_unique<WorkRange[]>(e->nthr);
  e->f32_scratch = at::empty({f32_scratch_size(hidden)}, at::kFloat);
  e->bf16_scratch =
      at::empty({bf16_scratch_size(hc_count * hidden, hidden)}, at::kBFloat16);
  for (int i = 0; i < e->nthr; ++i) {
    e->thread_scratch.push_back(at::empty({kMaxRows * 8192}, at::kBFloat16));
  }
  engines().push_back(std::move(e));
  return static_cast<int64_t>(engines().size()) - 1;
}

// gdn: [in_proj (packed [qkvz | ba, H]), conv_weight ([conv_dim, 4]),
//       conv_bias (or empty), A_log, dt_bias, norm_weight, out_proj (packed)].
// cache: [conv_cache (slots, 3, conv_dim), ssm_cache (slots, Hv, Dk, Dv)].
void qwen4_decode_add_gdn_layer(int64_t handle, const std::vector<at::Tensor>& hc,
                                const std::vector<at::Tensor>& gdn,
                                const std::vector<at::Tensor>& moe,
                                const std::vector<at::Tensor>& cache,
                                int64_t num_k_heads, int64_t head_k_dim,
                                double norm_eps, bool sigmoid_gate,
                                int64_t num_experts, int64_t top_k) {
  Engine& e = get_engine(handle);
  TORCH_CHECK(gdn.size() == 7 && cache.size() == 2);
  Layer layer = make_layer(e, hc, moe, num_experts, top_k);
  GdnWeights& g = layer.gdn;
  g.in_proj = gdn[0];
  g.conv_weight = gdn[1].to(at::kFloat).t().contiguous();
  g.conv_bias = gdn[2].numel() > 0 ? gdn[2].contiguous() : at::Tensor();
  g.A_log = gdn[3].to(at::kFloat).contiguous();
  g.dt_bias = gdn[4].contiguous();
  g.norm_weight = gdn[5].contiguous();
  g.out_proj = gdn[6];
  g.norm_eps = static_cast<float>(norm_eps);
  g.sigmoid_gate = sigmoid_gate;
  g.num_k_heads = num_k_heads;
  g.head_k_dim = head_k_dim;
  g.num_v_heads = g.A_log.size(0);
  g.head_v_dim = g.norm_weight.size(0);
  TORCH_CHECK(g.dt_bias.scalar_type() == at::kBFloat16);
  TORCH_CHECK(g.head_v_dim % 32 == 0 && g.head_k_dim % 32 == 0);
  TORCH_CHECK(g.conv_weight.size(0) == 4 &&
              g.conv_weight.size(1) == g.conv_dim());
  TORCH_CHECK(g.in_proj.size(0) ==
              g.conv_dim() + g.value_dim() + 2 * g.num_v_heads);
  g.in_gemv = Gemv(g.in_proj, e.nthr);
  g.out_gemv = Gemv(g.out_proj, e.nthr);
  TORCH_CHECK(g.value_dim() <= kLdConv && g.conv_dim() <= kLdConv &&
              g.in_proj.size(0) <= kLdMixed && 2 * g.num_k_heads <= kLdQkScale &&
              g.value_dim() <= e.hc_count * e.hidden);

  layer.cache.conv = cache[0];
  layer.cache.ssm = cache[1];
  TORCH_CHECK(layer.cache.conv.size(1) == 3 &&
              layer.cache.conv.stride(2) == 1 &&
              layer.cache.conv.size(2) == g.conv_dim());
  TORCH_CHECK(layer.cache.ssm.scalar_type() == at::kFloat);
  add_layer(e, std::move(layer));
}

// qsa: [qkv (packed [q and gate | k | v | indexer q | indexer k, H]),
//       o_proj (packed), q_norm, k_norm, index_k_norm, cos_sin_cache,
//       index_q_norm].
// cache: [kv_cache (blocks, 1, block_size, 2 * D), raw_key_cache,
//         rope_position_cache (or empty), compressed_key_cache].
// rope: [rotary_dim, mrope sections (3, zeros for 1D), interleaved].
void qwen4_decode_add_qsa_layer(int64_t handle, const std::vector<at::Tensor>& hc,
                                const std::vector<at::Tensor>& qsa,
                                const std::vector<at::Tensor>& moe,
                                const std::vector<at::Tensor>& cache,
                                int64_t num_heads, int64_t head_dim,
                                int64_t index_heads, int64_t index_dim,
                                int64_t compress_ratio, int64_t token_topk,
                                double norm_eps, const std::vector<int64_t>& rope,
                                int64_t num_experts, int64_t top_k) {
  Engine& e = get_engine(handle);
  TORCH_CHECK(qsa.size() == 7 && cache.size() == 4 && rope.size() == 5);
  Layer layer = make_layer(e, hc, moe, num_experts, top_k);
  layer.is_qsa = true;
  QsaWeights& q = layer.qsa;
  q.qkv = qsa[0];
  q.o_proj = qsa[1];
  q.q_norm = qsa[2].contiguous();
  q.k_norm = qsa[3].contiguous();
  q.index_k_norm = qsa[4].contiguous();
  q.index_q_norm = qsa[6].contiguous();
  q.norm_eps = static_cast<float>(norm_eps);
  q.num_heads = num_heads;
  q.head_dim = head_dim;
  q.index_heads = index_heads;
  q.index_dim = index_dim;
  q.compress_ratio = compress_ratio;
  q.token_topk = token_topk;
  q.scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  q.cos_sin = qsa[5];
  const at::Tensor& cos_sin = q.cos_sin;
  TORCH_CHECK(cos_sin.scalar_type() == at::kBFloat16 && cos_sin.is_contiguous() &&
              cos_sin.size(1) == rope[0]);
  q.rope.cos_sin = cos_sin.data_ptr<bf16>();
  q.rope.rotary_dim = rope[0];
  for (int i = 0; i < 3; ++i) {
    q.rope.sections[i] = rope[1 + i];
  }
  q.rope.interleaved = rope[4] != 0;
  TORCH_CHECK(num_heads <= kMaxQsaHeads && head_dim % 32 == 0 &&
              head_dim <= 512 && index_dim <= 512 && rope[0] <= head_dim &&
              rope[0] <= index_dim && compress_ratio >= 1 && index_dim == 128 &&
              index_heads <= 8 && token_topk > 0 && token_topk % compress_ratio == 0);
  TORCH_CHECK(q.qkv.size(0) == q.index_k_offset() + index_dim &&
              q.o_proj.size(1) == q.q_size() && q.q_size() <= 8192);
  TORCH_CHECK(e.nthr * kMaxRows * num_heads * (head_dim + 2) <= kMaxSplitBuffer &&
              q.q_size() <= kLdConv &&
              index_heads * index_dim <= kLdIndexQ &&
              q.qkv.size(0) <= kLdMixed);
  q.qkv_gemv = Gemv(q.qkv, e.nthr);
  q.o_gemv = Gemv(q.o_proj, e.nthr);

  QsaCache& c = layer.qsa_cache;
  c.kv = cache[0];
  c.raw_key = cache[1];
  c.raw_pos = cache[2].numel() > 0 ? cache[2] : at::Tensor();
  c.compressed = cache[3];
  TORCH_CHECK(c.kv.scalar_type() == at::kBFloat16 && c.kv.dim() == 4 &&
              c.kv.size(1) == 1 && c.kv.size(3) == 2 * head_dim &&
              c.kv.size(2) % 16 == 0 && c.kv.stride(2) == 2 * head_dim &&
              c.kv.stride(3) == 1,
              "qwen4_decode: QSA needs one BF16 K/V head per rank");
  TORCH_CHECK(c.raw_key.scalar_type() == at::kBFloat16 &&
              c.raw_key.size(3) == index_dim && c.raw_key.stride(3) == 1 &&
              c.raw_key.size(1) >= compress_ratio);
  TORCH_CHECK(!c.raw_pos.defined() ||
              (c.raw_pos.scalar_type() == at::kLong && c.raw_pos.size(3) == 3 &&
               c.raw_pos.size(1) == c.raw_key.size(1) && c.raw_pos.stride(3) == 1));
  TORCH_CHECK((c.compressed.scalar_type() == at::kBFloat16 ||
               c.compressed.scalar_type() == at::kFloat8_e4m3fn) &&
              c.compressed.size(3) == index_dim && c.compressed.stride(3) == 1);
  IndexScratch& ix = e.index;
  const int64_t capacity = c.compressed.size(0) * c.compressed.size(1);
  ix.per_thread = std::max(ix.per_thread, at::divup(capacity, (int64_t)e.nthr));
  ix.topk = std::max(ix.topk, q.block_topk());
  ix.unit_cap = std::max(ix.unit_cap, (q.block_topk() + 1) * compress_ratio);
  ix.candidates.resize(e.nthr * ix.per_thread);
  ix.kept.resize(kMaxRows * e.nthr * ix.topk);
  ix.num_kept.resize(kMaxRows * e.nthr);
  ix.units.resize(kMaxRows * ix.unit_cap);
  add_layer(e, std::move(layer));
}

// M <= kMaxRows decode rows. hidden: [2, M, W] (the state in and out, then
// scratch); block: [M, H] pending block output in and out; injection:
// [M, hc_count] in and out; meta: the step metadata of every layer and row
// ([layers, M, kMetaCols] int64, see QsaStep); block_tables: the K/V block
// table rows the QSA metadata refers to.
void qwen4_decode_forward(int64_t handle, at::Tensor& hidden, at::Tensor& block,
                          at::Tensor& injection, bool has_pending,
                          const at::Tensor& meta,
                          const std::vector<at::Tensor>& block_tables,
                          int64_t first_layer, int64_t end_layer) {
  Engine& e = get_engine(handle);
  const int64_t W = e.hc_count * e.hidden;
  const int64_t M = block.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxRows && block.dim() == 2);
  TORCH_CHECK(hidden.is_contiguous() && hidden.numel() == 2 * M * W);
  TORCH_CHECK(block.is_contiguous() && block.numel() == M * e.hidden);
  TORCH_CHECK(injection.is_contiguous() && injection.numel() == M * e.hc_count);
  TORCH_CHECK(omp_get_max_threads() == e.nthr,
              "qwen4_decode: OpenMP team size changed");
  TORCH_CHECK(0 <= first_layer && first_layer < end_layer &&
              end_layer <= (int64_t)e.layers.size());
  TORCH_CHECK(meta.scalar_type() == at::kLong && meta.is_contiguous() &&
              meta.numel() == (int64_t)e.layers.size() * M * kMetaCols);
  const int64_t* m = meta.data_ptr<int64_t>();
  std::vector<std::pair<const int32_t*, int64_t>> tables;
  for (const at::Tensor& t : block_tables) {
    TORCH_CHECK(t.scalar_type() == at::kInt && t.dim() == 1 && t.stride(0) == 1);
    tables.emplace_back(t.data_ptr<int32_t>(), t.size(0));
  }
  for (int64_t l = first_layer; l < end_layer; ++l) {
    const Layer& layer = e.layers[l];
    for (int64_t r = 0; r < M; ++r) {
      const int64_t* row = m + (l * M + r) * kMetaCols;
      if (!layer.is_qsa) {
        TORCH_CHECK(row[0] >= 0 && row[0] < layer.cache.ssm.size(0) &&
                    row[0] < layer.cache.conv.size(0));
        continue;
      }
      const QsaStep& st = *reinterpret_cast<const QsaStep*>(row);
      const QsaCache& c = layer.qsa_cache;
      const int64_t B = c.kv.size(2);
      TORCH_CHECK(st.block_table >= 0 && st.block_table < (int64_t)tables.size());
      const at::Tensor& bt = block_tables[st.block_table];
      TORCH_CHECK(st.seq_len >= 1 && at::divup(st.seq_len, B) <= bt.size(0) &&
                  st.kv_slot >= 0 && st.kv_slot < c.kv.size(0) * B &&
                  st.kv_slot / B == bt.data_ptr<int32_t>()[(st.seq_len - 1) / B] &&
                  st.kv_slot % B == (st.seq_len - 1) % B,
                  "qwen4_decode: QSA K/V slot does not match the block table");
      TORCH_CHECK(!st.sparse(layer.qsa) ||
                  (st.compressed_block_table >= 0 &&
                   st.compressed_block_table < (int64_t)tables.size() &&
                   st.seq_len / layer.qsa.compress_ratio <=
                       e.index.per_thread * e.nthr),
                  "qwen4_decode: sparse QSA step without its compressed blocks");
      TORCH_CHECK(st.raw_slot >= 0 &&
                  st.raw_slot < c.raw_key.size(0) * c.raw_key.size(1) &&
                  st.state_block >= 0 && st.state_block < c.raw_key.size(0) &&
                  st.compressed_slot < c.compressed.size(0) * c.compressed.size(1));
    }
  }
  run_layers(e, M, hidden.data_ptr<bf16>(), block.data_ptr<bf16>(),
             injection.data_ptr<bf16>(), has_pending, m, tables, first_layer,
             end_layer);
}

// Enables per-barrier TSC tracing into a [nthr, cap] int64 tensor (column 0
// is region entry, column i the arrival at barrier i).
at::Tensor qwen4_decode_enable_trace(int64_t handle, int64_t cap) {
  Engine& e = get_engine(handle);
  e.trace = at::zeros({e.nthr, cap}, at::kLong);
  return e.trace;
}

// Upper bound for the weight streaming: every thread reads its contiguous
// share of each weight tensor of every layer once, with no synchronization.
// Returns GB/s.
double qwen4_decode_stream_bench(int64_t handle, int64_t iters, int64_t mode) {
  // mode 0: plain loads; 1: GEMV kernels, static shares; 2: 1 + a barrier
  // after every tensor.
  Engine& e = get_engine(handle);
  std::vector<const Gemv*> gemvs;
  int64_t bytes = 0;
  for (const Layer& l : e.layers) {
    for (const Gemv* g : {&l.attn_hc.down_gemv, &l.gdn.in_gemv, &l.gdn.out_gemv,
                          &l.mlp_hc.down_gemv, &l.moe.merged_gemv}) {
      gemvs.push_back(g);
      bytes += g->n * g->k * sizeof(bf16);
    }
  }
  std::vector<double> sink(e.nthr * 8);
  at::Tensor x = at::ones({16384}, at::kBFloat16);
  e.barrier->reset();
  const auto start = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(e.nthr)
  {
    Team team{omp_get_thread_num(), e.nthr, e.barrier.get(), e.work.get()};
    alignas(64) float partial[65536];
    alignas(64) bf16 out[16384];
    __m512 acc = _mm512_setzero_ps();
    for (int64_t it = 0; it < iters; ++it) {
      for (const Gemv* g : gemvs) {
        if (mode == 0) {
          const int64_t lines = g->n * g->k * 2 / 64;
          auto [l0, l1] = share(lines, team.tid, team.nthr);
          const char* p = reinterpret_cast<const char*>(g->w);
          for (int64_t i = l0; i < l1; ++i) {
            acc = _mm512_add_ps(acc, _mm512_loadu_ps(reinterpret_cast<const float*>(
                                         p + i * 64)));
          }
        } else {
          auto [u0, u1] = share(g->units(), team.tid, team.nthr);
          g->run(x.data_ptr<bf16>(), 0, 1, u0, u1, out, 0, partial);
          if (mode == 2) {
            team.sync();
          }
        }
      }
    }
    sink[team.tid * 8] += _mm512_reduce_add_ps(acc) + partial[0] + float(out[0]);
  }
  const auto end = std::chrono::steady_clock::now();
  return bytes * iters / std::chrono::duration<double>(end - start).count() /
         1e9;
}

// Cost of `iters` team barriers in one region, in nanoseconds per barrier.
double qwen4_decode_barrier_bench(int64_t handle, int64_t iters) {
  Engine& e = get_engine(handle);
  e.barrier->reset();
  const auto start = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(e.nthr)
  {
    Team team{omp_get_thread_num(), e.nthr, e.barrier.get(), e.work.get()};
    for (int64_t i = 0; i < iters; ++i) {
      team.sync();
    }
  }
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(end - start).count() / iters;
}
