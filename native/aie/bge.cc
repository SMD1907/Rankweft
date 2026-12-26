// Modified from Gufo qwen3aud.cc for BGE-M3 on 577 to 1024 tokens. See NOTICE.
// Fused QKV, post-residual normalization and bounded attention exponents.
// Copyright (c) 2026 gufo contributors under MIT (LICENSE.gufo).
//===- mm_bfp_mixed.cc ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Gufo's adaptation receives A and B prepacked as BFP16 and stores BF16 C.
// Each call updates one 32-row stripe of a 128 x 128 output tile.
#include <aie_api/aie.hpp>
#include <algorithm>
#include <bit>


template <typename T, unsigned N, aie_dm_resource R>
using InBufStream = aie::block_vector_restrict_input_buffer_stream<T, N, R>;
template <typename T, unsigned N, aie_dm_resource R>
using OutBufStream = aie::block_vector_output_buffer_stream<T, N, R>;

// Per-core L1 C tile is (m, n); the L1 A sub-tile is (m/rho, k). The kernel
// is invoked rho times per (A-sub-tile, B-tile) pair and rotates over the
// rho C stripes (m/rho rows each) via g_counter.
constexpr int rho = 4;
constexpr int m = 128;
constexpr int k = 64;
constexpr int n = 128;
constexpr int m_a = m / rho;

// aie::mmul sub-tile shape (the only shape supported for bfp16ebs8 on
// AIE2P): per MAC, an r x s A panel times an s x t B panel accumulates
// into r x t of C.
constexpr int r = 8; // MAC rows (A/C)
constexpr int s = 8; // MAC reduction step (k-columns per MAC)
constexpr int t = 8; // MAC columns (B/C)

static_assert(m * rho == 512 && k == 64 && n == 128 && rho == 4);

extern "C" {

static int g_counter = 0;

void matmul_vectorized_different_datatypes(const bfp16ebs8 *__restrict pA_in,
                                           bfp16ebs8 *__restrict pB_in,
                                           bfloat16 *__restrict pC_curtile) {
  event0();
  // Round-to-nearest-even (Peano defaults to floor on converts).
  aie::set_rounding(aie::rounding_mode::conv_even);
  bfloat16 *__restrict pC_tile = pC_curtile + g_counter * (m_a * n);
  g_counter = (g_counter == rho - 1) ? 0 : g_counter + 1;

  using AStream = InBufStream<bfp16ebs8, r * s, aie_dm_resource::a>;
  using BStream = InBufStream<bfp16ebs8, s * t, aie_dm_resource::b>;
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  using MMUL = aie::mmul<r, s, t, bfp16ebs8>;

  const bfp16ebs8 *pA_base = pA_in;
  CPtr const pC_base = (CPtr)pC_tile;

  for (int br = 0; br < m_a / (2 * r); br++) {
    // Persistent sliding B stream per block row.
    BStream b_stream(pB_in);
    {
      // C layout: r x t row-major sub-blocks over the (m, n) tile; the
      // +r*n offsets below step to the second r-row half (rows r..2r-1)
      // of the 2r-row block.
      CPtr pC = pC_base + br * (2 * r * n);

      aie::vector<bfloat16, r * t> c0 = aie::load_v<r * t>(pC);
      aie::vector<bfloat16, r * t> c1 = aie::load_v<r * t>(pC + r * t);
      for (int blk = 0; blk < n / (2 * t); blk++) {
        CPtr pCb = pC + blk * (2 * r * t);
        CPtr pNext = (blk < n / (2 * t) - 1) ? pCb + 2 * r * t : pCb;

        MMUL acc0((aie::accum<accfloat, r * t>(c0)));
        MMUL acc1((aie::accum<accfloat, r * t>(c1)));
        MMUL acc2(
            (aie::accum<accfloat, r * t>(aie::load_v<r * t>(pCb + r * n))));
        MMUL acc3((aie::accum<accfloat, r * t>(
            aie::load_v<r * t>(pCb + r * t + r * n))));

        // Prefetch next block's first C pair while this block computes.
        c0 = aie::load_v<r * t>(pNext);
        c1 = aie::load_v<r * t>(pNext + r * t);

        // Fresh A stream per block: re-reads this block row's band (fills
        // constant-fold before pops 0 and 8).
        AStream a_stream(pA_base);
        a_stream.seek(br * (2 * k / s));

        // One k-step: 2 A pops + 2 B pops + 4 8x8x8 MACs. On fill steps
        // (B pops 0 and 8 of each 16-pop stream buffer) the B pops come
        // first so the fifo_ld_fill emits ahead of the A-stream ops.
        auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
          aie::block_vector<bfp16ebs8, r * s> A0, A1; // r x s A panels
          aie::block_vector<bfp16ebs8, s * t> B0, B1; // s x t B panels
          if constexpr (BFILL) {
            B0 = b_stream.pop();
            B1 = b_stream.pop();
            A0 = a_stream.pop();
            A1 = a_stream.pop();
          } else {
            A0 = a_stream.pop();
            A1 = a_stream.pop();
            B0 = b_stream.pop();
            B1 = b_stream.pop();
          }
          acc0.mac(A0, aie::op_transpose(B0));
          acc1.mac(A0, aie::op_transpose(B1));
          acc2.mac(A1, aie::op_transpose(B0));
          acc3.mac(A1, aie::op_transpose(B1));
        };
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();

        aie::store_v(pCb, acc0.template to_vector<bfloat16>());
        aie::store_v(pCb + r * t, acc1.template to_vector<bfloat16>());
        aie::store_v(pCb + r * n, acc2.template to_vector<bfloat16>());
        aie::store_v(pCb + r * t + r * n, acc3.template to_vector<bfloat16>());
      }
    }
  }

  event1();
}
}

// ---- The other phases. Program memory is 16 KB a core: what runs rarely is
// compiled for size.
#define SMALL __attribute__((noinline, minsize))
#define FAST __attribute__((noinline))

namespace {

using Acc = aie::accum<accfloat, 64>;
using Bf = aie::vector<bfloat16, 64>;
using Block = aie::block_vector<bfp16ebs8, 64>;
using Bank = aie_dm_resource;
using InA = InBufStream<bfp16ebs8, 64, Bank::a>;
using InB = InBufStream<bfp16ebs8, 64, Bank::b>;
using Out = OutBufStream<bfp16ebs8, 64, Bank::a>;
using Mm = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8>;
constexpr int kH = 1024;
constexpr float kEps = 1e-5f;
constexpr int kChunk = 576;     // of 16 rows x 64 columns

int phase_at, activate, qkv, steps, step_at;
int slot, part;  // of the rows of a C object; this core's row
int attn_at;     // of the keys and values, positions
// The plan has an initial code and eight repeated phase codes.
int32_t plan[16];
constexpr int kLayerPhases = 8;
// The weights of a norm; or the biases of the core's queries, keys and values
// [3][4 heads][64], or of a tile's 128 columns, each block's 8 repeated.
alignas(64) bfloat16 vectors[1024];
// The norm uses this as beta. Other phases stage up to two output chunks.
alignas(64) bfloat16 staging[2 * kChunk];

inline Acc Wide(Bf v) {
  Acc a;
  a.from_vector(v);
  return a;
}
inline Acc Wide(const float* p) {
  Acc a;
  a.from_vector(aie::load_v<64>(p));
  return a;
}
inline Bf ToBf(Acc a) { return a.template to_vector<bfloat16>(); }
inline Block ToBlock(Acc a) { return a.template to_vector<bfp16ebs8>(); }
inline Bf Splat(float v) { return aie::broadcast<bfloat16, 64>(v); }

// Powers of two in two steps, as the processor's own exp2 is off by up to 8%
// (its tanh as well). Fixed: a number with 7 bits for the fraction, which are
// then a bf16's exponent and mantissa.
using Fixed = aie::vector<int16, 64>;
inline Fixed Every(int v) { return aie::broadcast<int16, 64>(int16(v)); }
inline Acc Every(float v) {
  Acc a;
  a.from_vector(aie::broadcast<float, 64>(v));
  return a;
}
// Of v + Magic<Bits>(), v with `Bits` bits for the fraction, or the end of the range.
template<int Bits>
constexpr float Magic() { return float(3 << (22 - Bits)); }
template<int Bits>
inline __attribute__((always_inline)) Fixed ToFixed(Acc v) {
  aie::accum<acc32, 64> zero;
  zero.from_vector(aie::broadcast<int32, 64>(std::bit_cast<int32>(Magic<Bits>())));
  return aie::sub(v.template cast_to<acc32>(), zero).template to_vector<int16>(0);
}
// 3 * 2^e to about 0.3% of it: 2^(m - 1) = (m * m + 2) / 3 for m from 1 to 2.
inline __attribute__((always_inline)) Bf Exp2(Fixed e) {
  const Fixed fraction = aie::bit_and(e, Every(0x7F));
  const Bf m = aie::add(fraction, Every(0x3F80)).template cast_to<bfloat16>();
  const Bf p = ToBf(aie::mac(Wide(Splat(2.0f)), m, m));
  return aie::add(p.template cast_to<int16>(), aie::sub(e, fraction)).template cast_to<bfloat16>();
}

// 64 values to linear elements p on, within a row: where the C object's
// untiling to rows of 128 in DDR reads them from.
FAST void Put(bfloat16* __restrict tile, int p, const bfloat16* __restrict v) {
  tile += ((p >> 10) << 10) + ((p & 64) << 3) + ((p >> 4) & 56);
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, tile += 64, v += 8)
    aie::store_v(tile, aie::load_v<8>(v));
}
SMALL void PutChunk(bfloat16* tile, int p, const bfloat16* chunk = staging) {
  for (int i = 0; i < kChunk; i += 64)
    Put(tile, p + i, chunk + i);
}

// A chunk of 16 rows x 64 columns in bfp16, as the products read it: its
// blocks [8 blocks of columns][2 halves of the rows][8][8], from 8 x 8 blocks
// `column` and `half` elements apart.
FAST void Pack(const bfloat16* __restrict v, int column, int half, bfloat16* chunk) {
  Out out(reinterpret_cast<bfp16ebs8*>(chunk));
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, v += column) {
    out.push(ToBlock(Wide(aie::load_v<64>(v))));
    out.push(ToBlock(Wide(aie::load_v<64>(v + half))));
  }
}
// The same from 16 rows of 64; or each block transposed.
FAST void PackRows(bfloat16* rows) {
  alignas(64) bfloat16 blocks[1024];
  for (int i = 0; i < 8; ++i) {  // [4 times 4 rows][2 halves of the columns]
    const bfloat16* __restrict v = rows + (i >> 1) * 256 + (i & 1) * 32;
    const auto [ac0, ac1] = aie::interleave_zip(aie::load_v<32>(v), aie::load_v<32>(v + 128), 8);
    const auto [bd0, bd1] = aie::interleave_zip(aie::load_v<32>(v + 64), aie::load_v<32>(v + 192), 8);
    const auto [b0, b1] = aie::interleave_zip(ac0, bd0, 8);
    const auto [b2, b3] = aie::interleave_zip(ac1, bd1, 8);
    bfloat16* __restrict out = blocks + (i >> 2) * 512 + (i & 1) * 256 + (i & 2) * 16;
    aie::store_v(out, b0);
    aie::store_v(out + 64, b1);
    aie::store_v(out + 128, b2);
    aie::store_v(out + 192, b3);
  }
  // Beta is live across norm tiles. Reuse these consumed rows and blocks.
  Pack(blocks, 64, 512, rows);
  for (int i = 0; i < kChunk; i += 64)
    aie::store_v(blocks + i, aie::load_v<64>(rows + i));
  PutChunk(rows, 0, blocks);
}

// ---- Residual and layer norm.

// 64 columns of a residual and its block's output.
inline __attribute__((always_inline)) Bf Sum(const bfloat16* x) {
  return ToBf(aie::add(Wide(aie::load_v<64>(x)), Wide(aie::load_v<64>(x + kH))));
}
// Two pairs of cores compute exactly the same post-LN output. One writes
// chunks for the next projection and one maintains the BF16 residual stream.
inline __attribute__((always_inline)) void EmitRow(
    bfloat16* __restrict tile, int row, int i, Bf value, bool residual) {
  if (residual) {
    alignas(64) bfloat16 line[64];
    aie::store_v(line, value);
    Put(tile, row * kH + i, line);
  } else {
    aie::store_v(tile + row * 64 + i * 16, value);
  }
}

FAST void NormRow(const bfloat16* __restrict x, bfloat16* __restrict tile,
                  int row, bool residual) {
  if (phase_at == 1) {
    // Host input already includes the embedding LayerNorm.
    for (int i = 0; i < kH; i += 64)
      EmitRow(tile, row, i, aie::load_v<64>(x + i), residual);
    return;
  }
  Acc total = aie::zeros<accfloat, 64>(), squares = aie::zeros<accfloat, 64>();
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < kH; i += 64) {
    const Bf v = Sum(x + i);
    total = aie::add(total, Wide(v));
    squares = aie::mac(squares, v, v);
  }
  const float mean = aie::reduce_add(total.template to_vector<float>()) * (1.0f / kH);
  const float var = aie::reduce_add(squares.template to_vector<float>()) * (1.0f / kH) - mean * mean;
  Acc inverse, center;
  inverse.from_vector(aie::broadcast<float, 64>(aie::invsqrt(std::max(var, 0.0f) + kEps)));
  center.from_vector(aie::broadcast<float, 64>(mean));
  const Bf hi = ToBf(inverse), lo = ToBf(aie::sub(inverse, Wide(hi)));
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < kH; i += 64) {
    const Bf v = ToBf(aie::mul(ToBf(aie::sub(Wide(Sum(x + i)), center)),
                                aie::load_v<64>(vectors + i)));
    const Acc normalized = aie::mac(aie::mul(v, lo), v, hi);
    const Bf y = ToBf(aie::add(normalized, Wide(aie::load_v<64>(staging + i))));
    EmitRow(tile, row, i, y, residual);
  }
}

// ---- Attention. The C object holds, in bf16 elements: the sums Y in f32
// [8 groups of 8 queries][8 blocks of 8 columns, then the sums of the weights]
// [8][8], the queries [4 pairs of groups] in chunks, per group the offset of
// the scores (over its row's eight lanes), the scores of 16 keys [4 pairs][2
// groups][2 halves][8][8], both with 6 bits for the fraction, and the weights of twice 16 keys in bfp16 [8
// groups][2 halves][8][8]. The output takes the last quarter.
constexpr int kQ = 9216, kTop = 11520, kScores = 12032, kWeights = 13056, kOut = 12288;
constexpr int kGroupY = 576;    // floats of a group of queries

struct Lanes {  // the column of an 8 x 8 block
  alignas(64) int16 v[64];
  constexpr Lanes() : v() {
    for (int l = 0; l < 64; ++l) v[l] = l & 7;
  }
};
alignas(64) constexpr Lanes kLanes{};

// The scores of 64 queries for 16 keys.
FAST void Scores(const bfloat16* __restrict queries, const bfloat16* __restrict keys, int16* __restrict scores) {
  for (int pair = 0; pair < 4; ++pair) {
    InA q(reinterpret_cast<const bfp16ebs8*>(queries + pair * kChunk));
    InB k(reinterpret_cast<const bfp16ebs8*>(keys));
    Mm s00, s01, s10, s11;
#pragma clang loop min_iteration_count(8)
    for (int d = 0; d < 8; ++d) {
      const Block q0 = q.pop(), q1 = q.pop(), k0 = k.pop(), k1 = k.pop();
      s00.mac(q0, aie::op_transpose(k0));
      s01.mac(q0, aie::op_transpose(k1));
      s10.mac(q1, aie::op_transpose(k0));
      s11.mac(q1, aie::op_transpose(k1));
    }
    const auto store = [&](int i, const Mm& sum) __attribute__((always_inline)) {
      aie::store_v(scores + 64 * i, ToFixed<6>(aie::add(sum.to_accum(), Every(Magic<6>()))));
    };
    store(0, s00), store(1, s01), store(2, s10), store(3, s11);
    scores += 256;
  }
}

// Shifting the exponent by 64 gives a usable log2 window of [-48,160]
// relative to the first 16 keys. Clamp the anchor before any i16 addition.
SMALL void Tops(const int16* scores, int16* top) {
  alignas(64) int16 v[64];
  for (int i = 0; i < 64; ++i) {
    if ((i & 7) == 0) {
      aie::store_v(v, aie::max(aie::load_v<64>(scores), aie::load_v<64>(scores + 64)));
      scores += 128;
    }
    const int peak = aie::reduce_max(aie::load_v<8>(v + 8 * (i & 7)));
    const int anchor = std::clamp(peak, -448 * 64, 336 * 64) + 64 * 64;
    aie::store_v(top + 8 * i, aie::broadcast<int16, 8>(anchor));
  }
}

// All weights carry the same factor of three, removed by the final division.
template<bool masked>
FAST void Weigh(const int16* __restrict scores, const int16* __restrict top, bfloat16* weights, int used) {
  Out out(reinterpret_cast<bfp16ebs8*>(weights));
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, scores += 64) {
    const Fixed base = aie::load_v<64>(top + (i >> 1) * 64);
    // Bound the Q9.6 score before subtracting the first-block reference.
    // 3 * 2^96 leaves over 20 bits for the sum over 1024 weighted values.
    const Fixed low = aie::sub(base, Every(112 * 64));
    const Fixed high = aie::add(base, Every(96 * 64));
    const Fixed score = aie::min(aie::max(aie::load_v<64>(scores), low), high);
    const Fixed e = aie::sub(score, base);
    Bf prob = Exp2(aie::add(e, e));
    // Zeroing the score before the exponent clamp would leave a floor
    // probability. Apply the mask before the shared-exponent conversion.
    if constexpr (masked) {
      const auto pad = aie::ge(aie::load_v<64>(kLanes.v), Every(used - 8 * (i & 1)));
      prob = aie::select(prob, aie::zeros<bfloat16, 64>(), pad);
    }
    out.push(ToBlock(Wide(prob)));
  }
}

// Y += weights * values of twice 16 positions, kChunk and 4 * kChunk apart.
FAST void AddValues(const bfloat16* __restrict weights, const bfloat16* __restrict values, float* __restrict y) {
  InA wa(reinterpret_cast<const bfp16ebs8*>(weights)), wb(reinterpret_cast<const bfp16ebs8*>(weights + kChunk));
  const Block ones = ToBlock(Wide(Splat(1.0f)));
#pragma clang loop min_iteration_count(8)
  for (int g = 0; g < 8; ++g) {
    const Block p0 = wa.pop(), p1 = wa.pop(), p2 = wb.pop(), p3 = wb.pop();
    InB va(reinterpret_cast<const bfp16ebs8*>(values)), vb(reinterpret_cast<const bfp16ebs8*>(values + 4 * kChunk));
#pragma clang loop min_iteration_count(4)
    for (int d = 0; d < 4; ++d, y += 128) {  // two blocks of columns at a time
      const Block a0 = va.pop(), a1 = va.pop(), b0 = vb.pop(), b1 = vb.pop();
      Mm first(aie::load_v<64>(y)), second(aie::load_v<64>(y + 64));
      first.mac(p0, aie::op_transpose(a0));
      second.mac(p0, aie::op_transpose(va.pop()));
      first.mac(p1, aie::op_transpose(a1));
      second.mac(p1, aie::op_transpose(va.pop()));
      first.mac(p2, aie::op_transpose(b0));
      second.mac(p2, aie::op_transpose(vb.pop()));
      first.mac(p3, aie::op_transpose(b1));
      second.mac(p3, aie::op_transpose(vb.pop()));
      aie::store_v(y, first.template to_vector<float>());
      aie::store_v(y + 64, second.template to_vector<float>());
    }
    Mm sum(aie::load_v<64>(y));
    sum.mac(p0, aie::op_transpose(ones));
    sum.mac(p1, aie::op_transpose(ones));
    sum.mac(p2, aie::op_transpose(ones));
    sum.mac(p3, aie::op_transpose(ones));
    aie::store_v(y, sum.template to_vector<float>());
    y += 64;
  }
}

// Y over the sums of its weights, to bf16 in place [8 groups][8 blocks][8][8].
FAST void Divide(bfloat16* tile) {
  alignas(64) bfloat16 inverse[64];
  const float* y = reinterpret_cast<const float*>(tile);
  bfloat16* out = tile;
  for (int g = 0; g < 8; ++g) {
    for (int r = 0; r < 8; ++r)
      aie::store_v(inverse + 8 * r, aie::broadcast<bfloat16, 8>(bfloat16(::inv(y[512 + 8 * r]))));
#pragma clang loop min_iteration_count(8)
    for (int d = 0; d < 8; ++d, y += 64, out += 64)
      aie::store_v(out, ToBf(aie::mul(ToBf(Wide(y)), aie::load_v<64>(inverse))));
    y += 64;
  }
}

// GELU(tile + bias) of 8 rows [16 blocks of columns][8][8]: max(x, 0) -
// |x| 2^p(|x|), p a polynomial for log2(erfc(t / sqrt(2)) / 2), here less log2(3).
FAST void Gelu(bfloat16* __restrict c) {
  alignas(64) int16 power[16 * 64];
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i) {
    const Bf x = ToBf(aie::add(Wide(aie::load_v<64>(c + i * 64)), Wide(aie::load_v<64>(vectors + i * 64))));
    const Bf t = aie::min(aie::abs(x), Splat(11.0f));
    Bf p = ToBf(aie::mac(Wide(Splat(-0.49882324f)), t, Splat(-0.02488479f)));
    p = ToBf(aie::mac(Wide(Splat(-1.12924254f)), t, p));
    aie::store_v(c + i * 64, x);
    aie::store_v(power + i * 64, ToFixed<7>(aie::mac(Every(Magic<7>() - 2.58849522f), t, p)));
  }
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i) {
    const Bf x = aie::load_v<64>(c + i * 64), t = aie::abs(x);
    aie::store_v(c + i * 64, ToBf(aie::msc(Wide(aie::max(x, aie::zeros<bfloat16, 64>())), t,
                                           Exp2(aie::load_v<64>(power + i * 64)))));
  }
}

}  // namespace

#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
extern "C" {

void zero_kernel(bfloat16* __restrict out) {
  for (int i = 0; i < m * n; i += 64)
    aie::store_v(out + i, aie::zeros<bfloat16, 64>());
}

// The first object of a dispatch: its plan.
void aud_plan(const bfloat16* __restrict object, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);  // the default is floor
  aie::set_saturation(aie::saturation_mode::saturate);  // for Exp2
  for (int i = 0; i < 16; ++i)
    plan[i] = reinterpret_cast<const int32_t*>(object)[i];
  phase_at = 0, part = row;
}

// For 1024 rows every one of the four core rows processes two full
// 128-row sweeps and takes all four subtiles at every reduction step.
void aud_next(int32_t* __restrict cnt) {
  const int at = phase_at++;
  const int32_t code = plan[at == 0 ? 0 : 1 + ((at - 1) & (kLayerPhases - 1))];
  const int kind = code & 7, sweep = (code >> 5) & 127;
  slot = step_at = 0;
  activate = (code >> 3) & 1;
  steps = (code >> 12) & 255;
  qkv = kind == 0 && sweep == 3;
  cnt[0] = kind == 0 ? 2 * sweep : 0;
  cnt[1] = steps + 1;
  cnt[2] = kind == 1 ? 4 : 0;
  cnt[3] = kind == 1;
  cnt[5] = kind == 3 ? 8 : 0;
  cnt[6] = 32;
}

// A weight object consumes four consecutive activation subtiles.
// A bias object ends the sweep and consumes none.
void aud_pick(int32_t* __restrict cnt, const bfloat16* __restrict object) {
  const int step = step_at++;
  g_counter = 0;
  cnt[7] = step < steps ? 4 : 0;
  if (step == steps)
    for (int i = 0; i < 1024; i += 8)
      aie::store_v(vectors + i, aie::load_v<8>(object + (i >> 6) * 8));
}

// Consecutive scale and offset of a post-residual norm.
void aud_vectors(const bfloat16* __restrict object) {
  for (int i = 0; i < kH; i += 64) {
    aie::store_v(vectors + i, aie::load_v<64>(object + i));
    aie::store_v(staging + i, aie::load_v<64>(object + kH + i));
  }
}

// Convert the native 8x8 product blocks directly into two attention heads.
// Keeping V transposed gives AddValues the same layout as the original packer.
FAST void HeadPairs(bfloat16* __restrict tile, bool transpose) {
  for (int j = 0; j < 8; ++j) {
    bfloat16* c = tile + j * 2048;
    for (int i = 0; i < 2048; i += 64) {
      const Bf x = ToBf(aie::add(Wide(aie::load_v<64>(c + i)), Wide(aie::load_v<64>(vectors + (i & 1023)))));
      aie::store_v(c + i, transpose ? aie::transpose(x, 8, 8) : x);
    }
    Pack(c, 64, 1024, staging);
    Pack(c + 512, 64, 1024, staging + kChunk);
    PutChunk(c, 0, staging);
    PutChunk(c, 1024, staging + kChunk);
  }
}

// The biases, and GELU with the result as chunks.
void aud_epilogue(bfloat16* __restrict tile) {
  step_at = 0;
  if (qkv) {
    HeadPairs(tile, slot == 2);
    slot = slot == 2 ? 0 : slot + 1;
    return;
  }
  if (!activate) {
    for (int i = 0; i < 128 * 128; i += 64)
      aie::store_v(tile + i, ToBf(aie::add(Wide(aie::load_v<64>(tile + i)), Wide(aie::load_v<64>(vectors + (i & 1023))))));
    return;
  }
  for (int j = 0; j < 8; ++j) {
    bfloat16* const c = tile + j * 2048;
    Gelu(c);
    Gelu(c + 1024);
    // The chunks go no further than the rows read.
    Pack(c, 64, 1024, staging);
    Pack(c + 512, 64, 1024, staging + kChunk);
    PutChunk(tile, j * 2 * kChunk, staging);
    PutChunk(tile, j * 2 * kChunk + kChunk, staging + kChunk);
  }
}

// Two rows of [x | o]. Core rows 0 and 1 return the normalized activations
// in BFP16, rows 2 and 3 emit a BF16 copy as the next residual.
void aud_norm(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = slot;
  slot = (at + 1) & 15;
  if (at >> 3 != (part & 1)) return;
  for (int row = 2 * (at & 7);; ++row, object += 2 * kH) {
    NormRow(object, tile, row, part >= 2);
    if (row & 1) break;
  }
  if (part < 2 && (at & 7) == 7)
    for (int i = 0; i < 16 * 1024; i += 1024)
      PackRows(tile + i);
}

// A round: column c takes heads 2 c + 0..1 for 128 queries, core `part` 64 of
// them of head part % 2. It gets the queries [2 objects][4 pieces][2 heads], then
// all keys and values, 32 positions an object: [2 pieces][keys, values][2 heads],
// all chunks.
void aud_attn_round() { slot = 0; }

void aud_attn_q(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = slot++;
  if (at == part >> 1)
    for (int i = 0; i < 4 * kChunk; i += 32)
      aie::store_v(tile + kQ + i, aie::load_v<32>(object + (part & 1) * kChunk + i + (i / kChunk) * kChunk));
  for (int i = 0; i < kQ; i += 64)
    aie::store_v(tile + i, aie::zeros<bfloat16, 64>());
  attn_at = 0;
}

void aud_attn_kv(const bfloat16* __restrict kv, bfloat16* __restrict tile) {
  const int remaining = plan[15] - attn_at;
  if (remaining <= 0) {
    attn_at += 32;
    return;
  }
  kv += (part & 1) * kChunk;
  int16* const scores = reinterpret_cast<int16*>(tile + kScores);
  int16* const top = reinterpret_cast<int16*>(tile + kTop);
  for (int i = 0; i < 2; ++i) {
    Scores(tile + kQ, kv + i * 4 * kChunk, scores);
    if (attn_at + i == 0) Tops(scores, top);
    auto* out = tile + kWeights + i * kChunk;
    if (remaining >= 32)
      Weigh<false>(scores, top, out, 16);
    else
      Weigh<true>(scores, top, out, remaining - 16 * i);
  }
  AddValues(tile + kWeights, kv + 2 * kChunk, reinterpret_cast<float*>(tile));
  attn_at += 32;
}

// The output, Y over the sum of its weights, as chunks.
void aud_attn_out(bfloat16* __restrict tile) {
  Divide(tile);
  for (int i = 0; i < 4; ++i) {
    Pack(tile + i * 1024, 64, 512, staging);
    PutChunk(tile, kOut + i * 1024);
  }
}

}  // extern "C"
#pragma clang attribute pop
