#include "src/families/qwen/qwen4exp_engine/rocm/iq_tables.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_routed_q8.hip.hpp"

// qwen4exp kernels: the routed expert projections (Q4_K, Q5_K, Q5_1, Q8_0,
// IQ formats, Q5_0 and Q2_0 weights, F16 activations). They follow the layouts and operator formulas in
// reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

/// block_iq3_s: d, 64 grid-index low bytes, 8 high-bit bytes, 32 sign bytes,
/// then 4 bytes of 4-bit sub-block scales. block_iq4_xs: d, the high scale
/// bits, 4 bytes of low scale nibbles, 128 nibble bytes. block_iq4_nl: d and
/// 16 nibble bytes.
constexpr std::size_t kIQ3SBlockBytes = 110;
constexpr std::size_t kIQ4XSBlockBytes = 136;
constexpr std::size_t kIQ4NLBlockBytes = 18;
/// block_iq2_s: d, 32 grid-index low bytes, 32 sign bytes, 8 high-bit bytes
/// (two bits per index), then 8 bytes of two 4-bit K16 scales.
/// block_iq3_xxs: d, 64 grid-index bytes, then one word per K32 block of
/// four 7-bit sign indices and a 4-bit scale. block_q2_0: d and 16 bytes of
/// 2-bit codes for 64 elements.
/// block_q5_0: d, 32 high bits (bit j of element j), 16 nibble bytes
/// (elements 0-15 low nibbles, 16-31 high), value (q - 16) * d.
constexpr std::size_t kQ5_0BlockBytes = 22;
constexpr std::size_t kIQ2SBlockBytes = 82;
constexpr std::size_t kIQ3XXSBlockBytes = 98;
constexpr std::size_t kQ2_0BlockBytes = 18;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K      ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K    ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1    ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kIQ3_S   ? (k / 256) * kIQ3SBlockBytes
         : kType == WeightType::kIQ4_XS  ? (k / 256) * kIQ4XSBlockBytes
         : kType == WeightType::kIQ4_NL  ? (k / 32) * kIQ4NLBlockBytes
         : kType == WeightType::kIQ2_S   ? (k / 256) * kIQ2SBlockBytes
         : kType == WeightType::kIQ3_XXS ? (k / 256) * kIQ3XXSBlockBytes
         : kType == WeightType::kQ2_0    ? (k / 64) * kQ2_0BlockBytes
         : kType == WeightType::kQ5_0    ? (k / 32) * kQ5_0BlockBytes
                                         : (k / 32) * sizeof(Q8_0Block);
}

/// Four IQ4_NL/IQ4_XS codes, one per byte, to their signed table values.
__device__ __forceinline__ std::uint32_t Iq4Values(std::uint32_t codes) {
  const std::uint32_t index = codes & 0x07070707U;
  const std::uint32_t low =
      __builtin_amdgcn_perm(kIq4nlValues[1], kIq4nlValues[0], index);
  const std::uint32_t high =
      __builtin_amdgcn_perm(kIq4nlValues[3], kIq4nlValues[2], index);
  const std::uint32_t upper = ((codes >> 3U) & 0x01010101U) * 0xFFU;
  return (low & ~upper) | (high & upper);
}

/// The signed values of K16 half `half` of an IQ4 K32 block from its 16 code
/// bytes: elements 0-15 are the low nibbles, 16-31 the high ones.
__device__ __forceinline__ uint4 Iq4Half(uint4 q, int half) {
  const unsigned shift = 4U * static_cast<unsigned>(half);
  return make_uint4(Iq4Values(q.x >> shift), Iq4Values(q.y >> shift),
                    Iq4Values(q.z >> shift), Iq4Values(q.w >> shift));
}

/// Four IQ3_S grid magnitudes with the signs in bits 0-3 of `signs` applied,
/// as signed bytes. Negation is per byte: m ^ 0xFF plus one cannot carry,
/// since every magnitude is at least one.
__device__ __forceinline__ std::uint32_t Iq3Signed(std::uint32_t magnitudes,
                                                   std::uint32_t signs) {
  const std::uint32_t ones = (signs * 0x00204081U) & 0x01010101U;
  return (magnitudes ^ (ones * 0xFFU)) + ones;
}

/// The signed values of K16 half `half` of an IQ3_S K32 block: `index` holds
/// the half's four grid-index low bytes, `signs` its two sign bytes and `qh`
/// the block's high-bit byte (bit j is the ninth bit of index byte j).
__device__ __forceinline__ uint4 Iq3Half(const std::uint32_t* grid,
                                         std::uint32_t index,
                                         std::uint32_t signs, std::uint32_t qh,
                                         int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    // Index bytes 2j and 2j + 1 of the block cover its elements 8j..8j + 7.
    const int j = (2 * half) + l;
    const std::uint32_t pair = index >> (16 * l);
    const std::uint32_t i0 = (pair & 0xFFU) | ((qh << (8 - 2 * j)) & 256U);
    const std::uint32_t i1 =
        ((pair >> 8U) & 0xFFU) | ((qh << (7 - 2 * j)) & 256U);
    const std::uint32_t sign = (signs >> (8 * l)) & 0xFFU;
    words[2 * l] = Iq3Signed(grid[i0], sign & 0xFU);
    words[(2 * l) + 1] = Iq3Signed(grid[i1], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The signed values of K16 half `half` of an IQ2_S K32 block: `index` and
/// `signs` hold the half's two grid-index low bytes and two sign bytes, `qh`
/// the block's high-bit byte (bits 2j and 2j + 1 extend index byte j).
__device__ __forceinline__ uint4 Iq2sHalf(const std::uint32_t* grid,
                                          std::uint32_t index,
                                          std::uint32_t signs, std::uint32_t qh,
                                          int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int j = (2 * half) + l;
    const std::uint32_t i =
        ((index >> (8 * l)) & 0xFFU) | ((qh << (8 - 2 * j)) & 0x300U);
    const std::uint32_t sign = (signs >> (8 * l)) & 0xFFU;
    words[2 * l] = Iq3Signed(grid[2 * i], sign & 0xFU);
    words[(2 * l) + 1] = Iq3Signed(grid[(2 * i) + 1], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// ksigns_iq2xs: a 7-bit sign index with its even-parity eighth bit.
__device__ __forceinline__ std::uint32_t Iq2xsSigns(std::uint32_t v) {
  v &= 0x7FU;
  return v | ((static_cast<std::uint32_t>(__builtin_popcount(v)) & 1U) << 7U);
}

/// The signed values of K16 half `half` of an IQ3_XXS K32 block: `index`
/// holds the half's four grid-index bytes and `aux` the block's word (7-bit
/// sign index j at bit 7j, for elements 8j..8j + 7).
__device__ __forceinline__ uint4 Iq3xxsHalf(const std::uint32_t* grid,
                                            std::uint32_t index,
                                            std::uint32_t aux, int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int j = (2 * half) + l;
    const std::uint32_t sign = Iq2xsSigns(aux >> (7 * j));
    words[2 * l] = Iq3Signed(grid[(index >> (16 * l)) & 0xFFU], sign & 0xFU);
    words[(2 * l) + 1] =
        Iq3Signed(grid[(index >> ((16 * l) + 8)) & 0xFFU], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The sixteen values of a Q2_0 K16 fragment from its four code bytes (four
/// 2-bit codes per byte, low bits first), as q + 127 = (q - 1) + 128: the
/// signed value with its sign bit flipped, ready for the 1152 magic.
__device__ __forceinline__ uint4 Q2HalfFlipped(std::uint32_t codes) {
  std::uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b = (codes >> (8 * i)) & 0xFFU;
    words[i] = ((b & 0x03U) | ((b & 0x0CU) << 6U) | ((b & 0x30U) << 12U) |
                ((b & 0xC0U) << 18U)) +
               0x7F7F7F7FU;
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The F16 scale of an IQ2_S (kShift 3) or IQ3_XXS (kShift 2) sub-block:
/// d * (0.5 + ls) / 2^(kShift - 1), exact in F32 and rounded once to F16.
template<int kShift>
__device__ __forceinline__ __half IqOddScale(float d, std::uint32_t ls) {
  return __float2half_rn(d * static_cast<float>(2U * ls + 1U) *
                         (1.0F / static_cast<float>(1 << kShift)));
}

/// Copies a grid of `kWords` words to shared memory, where the block's
/// lookups read it.
template<int kWords>
__device__ __forceinline__ void StageGrid(std::uint32_t* grid,
                                          const std::uint32_t* src) {
  for (int i = static_cast<int>(threadIdx.x); i < kWords;
       i += static_cast<int>(blockDim.x))
    grid[i] = src[i];
  __syncthreads();
}

/// Copies the IQ3_S grid to shared memory, where the block's lookups read it.
__device__ __forceinline__ void StageIq3Grid(std::uint32_t* grid) {
  StageGrid<512>(grid, kIq3sGrid);
}

/// The grid an IQ gate/up format reads from LDS, and its size in words.
template<WeightType kType>
constexpr int kIqGridWords = kType == WeightType::kIQ3_S     ? 512
                             : kType == WeightType::kIQ2_S   ? 2048
                             : kType == WeightType::kIQ3_XXS ? 256
                                                             : 1;
template<WeightType kType>
__device__ __forceinline__ void StageIqGrid(std::uint32_t* grid) {
  if constexpr (kType == WeightType::kIQ3_S)
    StageGrid<512>(grid, kIq3sGrid);
  else if constexpr (kType == WeightType::kIQ2_S)
    StageGrid<2048>(grid, kIq2sGrid);
  else if constexpr (kType == WeightType::kIQ3_XXS)
    StageGrid<256>(grid, kIq3xxsGrid);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// The sixteen values of K16 half `half` of a Q5_0 block from its 16 nibble
/// bytes and high-bit word, as q + 112 = (q - 16) + 128: the signed value
/// with its sign bit flipped, ready for the 1152 magic.
__device__ __forceinline__ uint4 Q5_0HalfFlipped(uint4 qs, std::uint32_t qh,
                                                 int half) {
  const std::uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
  std::uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = (((words[i] >> (4 * half)) & 0x0F0F0F0FU) |
              SpreadHighBits((qh >> (16 * half + 4 * i)) & 0xFU)) +
             0x70707070U;
  return make_uint4(out[0], out[1], out[2], out[3]);
}

template<WeightType kType, int BM, int BN, int BK>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             const float* __restrict__ swiglu_gate,
                             float* __restrict__ out,
                             __half* __restrict__ out_half, std::size_t m,
                             std::size_t k) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kIQ3 = kType == WeightType::kIQ3_S;
  constexpr bool kIQ4XS = kType == WeightType::kIQ4_XS;
  constexpr bool kIQ4 = kType == WeightType::kIQ4_NL || kIQ4XS;
  constexpr bool kIQ2S = kType == WeightType::kIQ2_S;
  constexpr bool kIQ3XXS = kType == WeightType::kIQ3_XXS;
  constexpr bool kQ2 = kType == WeightType::kQ2_0;
  constexpr bool kQ50 = kType == WeightType::kQ5_0;
  constexpr bool kGridIq = kIQ3 || kIQ2S || kIQ3XXS;
  // IQ, Q2_0 and Q5_0 codes are decoded to signed bytes when a stage is
  // committed, so the matrix side reads them exactly as Q8_0's.
  constexpr bool kByteCodes = kQ8 || kGridIq || kIQ4 || kQ2 || kQ50;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, the two byte-code blocks of Q8_0 and decoded
  // IQ are four.
  constexpr int kChunks = kByteCodes ? 2 * BK : BK;

  // Codes and affine parameters are staged in LDS, with nearby rows
  // permuted across the bank groups. The activation plane is
  // [kb][16-element quarter][token][16 B], so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  // Q5_1 rows stage their blocks as stored: a row's BK blocks are 16-byte
  // aligned, so whole 16-byte chunks load coalesced and each wave reads its
  // rows' scale, high bits and codes from LDS.
  constexpr int kQ5Bytes = BK * 24;  // one row's blocks per stage
  constexpr int kCodeBytes = kQ5 ? BM * kQ5Bytes : BM * kChunks * 16;
  constexpr int kHighBytes = kQ5K ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = kQ5 ? 0 : BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kEpilogueBytes = 8 * 1024;
  constexpr int kLdsBytes =
      kStageBytes > kEpilogueBytes ? kStageBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);
  // IQ grid lookups happen while staging, from LDS.
  __shared__ std::uint32_t s_grid[kIqGridWords<kType>];
  if constexpr (kGridIq)
    StageIqGrid<kType>(s_grid);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * BM;

  // Thread tid fetches 16-byte chunk tid % 2 of row tid / 2 + 128u.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r = r_block + (tid >> 1) + (u * 128);
    f_live[u] = r < m_i;
    f_ptr[u] = w_expert +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q8_0 and IQ: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];
  // Q5_1 chunk c is part c % kQ5Parts of row c / kQ5Parts.
  constexpr int kQ5Parts = kQ5Bytes / 16;
  constexpr int kQ5Chunks = BM * kQ5Parts;
  constexpr int kQ5Fetch = kQ5 ? (kQ5Chunks + 255) / 256 : 1;
  static_assert(!kQ5 || kQ5Bytes % 16 == 0);
  const std::uint8_t* q5_src[kQ5Fetch];
  uint4 f_q5[kQ5Fetch];
  if constexpr (kQ5) {
#pragma unroll
    for (int i = 0; i < kQ5Fetch; ++i) {
      const int chunk = tid + (i * 256);
      const int r = r_block + (chunk / kQ5Parts);
      q5_src[i] = chunk < kQ5Chunks
                      ? w_expert +
                            (static_cast<std::size_t>(r < m_i ? r : m_i - 1) *
                             row_bytes) +
                            ((chunk % kQ5Parts) * 16)
                      : nullptr;
    }
  }

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = chunk < kActChunks ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        f_q5[i] = q5_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(q5_src[i] + (kb0 * 24))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kIQ4) {
        // f_dm: d, and for IQ4_XS the K block's 6-bit scale above it.
        const int kb = kb0 + f_c;
        if constexpr (kIQ4XS) {
          const int ib = kb % 8;
          const auto* blk = f_ptr[u] + ((kb / 8) * kIQ4XSBlockBytes);
          const std::uint32_t high =
              *reinterpret_cast<const std::uint16_t*>(blk + 2);
          const std::uint32_t low = blk[4 + (ib / 2)];
          const std::uint32_t ls = ((low >> (4 * (ib % 2))) & 0xFU) |
                                   (((high >> (2 * ib)) & 3U) << 4U);
          f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk) | (ls << 16U);
          __builtin_memcpy(&f_codes[u], blk + 8 + (16 * ib), 16);
        } else {
          const auto* blk = f_ptr[u] + (kb * kIQ4NLBlockBytes);
          f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&f_codes[u], blk + 2, 16);
        }
      } else if constexpr (kIQ2S) {
        // f_codes: x the K block's four index bytes, z its four sign bytes,
        // w its high-bit byte and scale byte; f_dm: d.
        const int kb = kb0 + f_c;
        const int ib = kb % 8;
        const auto* blk = f_ptr[u] + ((kb / 8) * kIQ2SBlockBytes);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u].x, blk + 2 + (4 * ib), 4);
        __builtin_memcpy(&f_codes[u].z, blk + 34 + (4 * ib), 4);
        f_codes[u].w =
            blk[66 + ib] | (static_cast<std::uint32_t>(blk[74 + ib]) << 8U);
      } else if constexpr (kIQ3XXS) {
        // f_codes: x/y the K block's eight index bytes, z its sign and scale
        // word; f_dm: d.
        const int kb = kb0 + f_c;
        const int ib = kb % 8;
        const auto* blk = f_ptr[u] + ((kb / 8) * kIQ3XXSBlockBytes);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u].x, blk + 2 + (8 * ib), 8);
        __builtin_memcpy(&f_codes[u].z, blk + 66 + (4 * ib), 4);
      } else if constexpr (kQ2) {
        // f_codes.x/y: the K block's eight code bytes; f_dm: d.
        const int kb = kb0 + f_c;
        const auto* blk = f_ptr[u] + ((kb / 2) * kQ2_0BlockBytes);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u].x, blk + 2 + (8 * (kb % 2)), 8);
      } else if constexpr (kQ50) {
        // f_codes: the K block's 16 nibble bytes; f_high: its high bits.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * kQ5_0BlockBytes);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_high[u], blk + 2, 4);
        __builtin_memcpy(&f_codes[u], blk + 6, 16);
      } else if constexpr (kIQ3) {
        // f_codes: the K block's eight index bytes, four sign bytes, then
        // its high-bit byte and 4-bit scale; f_dm: d.
        const int kb = kb0 + f_c;
        const int ib = kb % 8;
        const auto* blk = f_ptr[u] + ((kb / 8) * kIQ3SBlockBytes);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2 + (8 * ib), 8);
        __builtin_memcpy(&f_codes[u].z, blk + 74 + (4 * ib), 4);
        const std::uint32_t scale =
            (blk[106 + (ib / 2)] >> (4 * (ib % 2))) & 0xFU;
        f_codes[u].w = blk[66 + ib] | (scale << 8U);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto commit_stage = [&]() {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        if (q5_src[i] != nullptr)
          s_codes[tid + (i * 256)] = f_q5[i];
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kQ8) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else if constexpr (kQ50) {
        // Decoded to signed bytes: elements 0-15, then 16-31; (d, 0).
        const std::uint32_t flip = 0x80808080U;
        const uint4 v0 = Q5_0HalfFlipped(f_codes[u], f_high[u], 0);
        const uint4 v1 = Q5_0HalfFlipped(f_codes[u], f_high[u], 1);
        s_codes[swizzle(row, 2 * f_c)] =
            make_uint4(v0.x ^ flip, v0.y ^ flip, v0.z ^ flip, v0.w ^ flip);
        s_codes[swizzle(row, (2 * f_c) + 1)] =
            make_uint4(v1.x ^ flip, v1.y ^ flip, v1.z ^ flip, v1.w ^ flip);
        scale_bias = f_live[u] ? (f_dm[u] & 0xFFFFU) : 0U;  // half2 (d, 0)
      } else if constexpr (kIQ2S || kIQ3XXS || kQ2) {
        // Decoded to signed bytes: elements 0-15, then 16-31. IQ2_S keeps
        // one F16 scale per K16 half: (lo, hi) instead of (scale, bias).
        const uint4 q = f_codes[u];
        const float d = __half2float(__builtin_bit_cast(
            __half, static_cast<std::uint16_t>(f_dm[u] & 0xFFFFU)));
        __half lo;
        __half hi;
        if constexpr (kIQ2S) {
          const std::uint32_t qh = q.w & 0xFFU;
          s_codes[swizzle(row, 2 * f_c)] =
              Iq2sHalf(s_grid, q.x & 0xFFFFU, q.z & 0xFFFFU, qh, 0);
          s_codes[swizzle(row, (2 * f_c) + 1)] =
              Iq2sHalf(s_grid, q.x >> 16U, q.z >> 16U, qh, 1);
          lo = IqOddScale<3>(d, (q.w >> 8U) & 0xFU);
          hi = IqOddScale<3>(d, (q.w >> 12U) & 0xFU);
        } else if constexpr (kIQ3XXS) {
          s_codes[swizzle(row, 2 * f_c)] = Iq3xxsHalf(s_grid, q.x, q.z, 0);
          s_codes[swizzle(row, (2 * f_c) + 1)] =
              Iq3xxsHalf(s_grid, q.y, q.z, 1);
          lo = IqOddScale<2>(d, q.z >> 28U);
          hi = __float2half_rn(0.0F);
        } else {
          const uint4 flip =
              make_uint4(0x80808080U, 0x80808080U, 0x80808080U, 0x80808080U);
          uint4 v0 = Q2HalfFlipped(q.x);
          uint4 v1 = Q2HalfFlipped(q.y);
          v0 = make_uint4(v0.x ^ flip.x, v0.y ^ flip.y, v0.z ^ flip.z,
                          v0.w ^ flip.w);
          v1 = make_uint4(v1.x ^ flip.x, v1.y ^ flip.y, v1.z ^ flip.z,
                          v1.w ^ flip.w);
          s_codes[swizzle(row, 2 * f_c)] = v0;
          s_codes[swizzle(row, (2 * f_c) + 1)] = v1;
          lo = __float2half_rn(d);
          hi = __float2half_rn(0.0F);
        }
        scale_bias = f_live[u] ? __builtin_bit_cast(std::uint32_t,
                                                    __halves2half2(lo, hi))
                               : 0U;
      } else if constexpr (kIQ4 || kIQ3) {
        // Decoded to signed bytes: elements 0-15, then 16-31.
        const uint4 q = f_codes[u];
        float scale;
        const float d = __half2float(__builtin_bit_cast(
            __half, static_cast<std::uint16_t>(f_dm[u] & 0xFFFFU)));
        if constexpr (kIQ4) {
          s_codes[swizzle(row, 2 * f_c)] = Iq4Half(q, 0);
          s_codes[swizzle(row, (2 * f_c) + 1)] = Iq4Half(q, 1);
          scale = kIQ4XS ? d * static_cast<float>(
                                   static_cast<int>(f_dm[u] >> 16U) - 32)
                         : d;
        } else {
          const std::uint32_t qh = q.w & 0xFFU;
          s_codes[swizzle(row, 2 * f_c)] =
              Iq3Half(s_grid, q.x, q.z & 0xFFFFU, qh, 0);
          s_codes[swizzle(row, (2 * f_c) + 1)] =
              Iq3Half(s_grid, q.y, q.z >> 16U, qh, 1);
          scale = d * static_cast<float>(1U + 2U * ((q.w >> 8U) & 0xFU));
        }
        scale_bias = f_live[u]
                         ? __builtin_bit_cast(std::uint32_t,
                                              __floats2half2_rn(scale, 0.0F))
                         : 0U;
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kByteCodes) {
      } else {
        const int sb32 = f_sb32[u];
        // The first four scale/min bytes live in y/z. Their remaining
        // low nibbles share w; the high two bits reuse those same y/z bytes.
        // Decode the fixed words directly, avoiding header-member selection.
        const uint4 h = f_header[u];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  const __half2 magic = __floats2half2_rn(kByteCodes ? -1152.0F : -1024.0F,
                                          kByteCodes ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kByteCodes && !kQ5) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        // Q5_1 block kb of the row: d | m, the high-bit word, 16 codes.
        uint2 q5_head{};
        uint2 q5_lo{};
        uint2 q5_hi{};
        std::uint32_t scale_bias;
        if constexpr (kQ5) {
          const std::uint8_t* blk = lds + (row * kQ5Bytes) + (kb * 24);
          q5_head = *reinterpret_cast<const uint2*>(blk);
          q5_lo = *reinterpret_cast<const uint2*>(blk + 8);
          q5_hi = *reinterpret_cast<const uint2*>(blk + 16);
          scale_bias = r_block + row < m_i ? q5_head.x : 0U;
        } else {
          scale_bias = s_scale[(kb * BM) + row];
        }
        const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
        if constexpr (kByteCodes) {
          // Q8_0 and decoded IQ: the block's 32 signed bytes are chunks 2 kb
          // and 2 kb + 1; flipping the sign bit carries q + 128, which the
          // 1152 magic takes back out.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i] ^ 0x80808080U;
          }
        } else if constexpr (kQ5) {
          // Q5_1: elements 0-15 take the low nibbles of the 16 code
          // bytes, 16-31 the high, plus bit j of the high-bit word.
          const std::uint32_t high = q5_head.y;
          const std::uint32_t words[4] = {q5_lo.x, q5_lo.y, q5_hi.x, q5_hi.y};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if constexpr (kIQ2S) {
            // Elements 0-15 take the low K16 scale, 16-31 the high one.
            const __half2 zero = __float2half2_rn(0.0F);
            CodesToHalves(nib[i], magic,
                          i < 4 ? __low2half2(sb) : __high2half2(sb), zero,
                          h[2 * i], h[2 * i + 1]);
          } else {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr ((kQ5 || kByteCodes) && BN >= 48) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kQ5 || kByteCodes) && BN >= 48 && kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  const auto run_stage = [&](int kb0) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  };
  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    run_stage(kb0);
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// Wide routed down projection (Q5_1 / Q8_0 / IQ4_NL / Q2_0 / Q5_0 weights, F16
// rows in
// and out) over 128-token tiles: RoutedF16GEMMKernel's arithmetic, laid out
// like the paired gate/up waves. Each wave owns sixteen rows and keeps their
// codes in registers; activations are the only LDS stage.
//
// A gfx1151 WMMA reads the A operand of row r from one lane only: lane r for
// even rows, lane r + 16 for odd ones (the other copy is ignored). So each
// lane decodes one K16 half of its row's K32 block, the half the WMMA
// reading it needs first (lo in a reading lane, hi in its partner), and one
// v_permlanex16 per dword hands every reading lane its other half. Every
// weight is decoded once per wave instead of twice, with no selects.
//
// Every output keeps RoutedF16GEMMKernel's values exactly: the same F16
// weights (code + magic, then one packed FMA with the same scale and bias),
// the same F16 activations, the same chain of two K16 WMMAs per K32 block in
// K order from zero, and one round-to-nearest F16 store. Rows therefore do
// not depend on the tile height or on the other rows in the pass.
//
// grid (ceil(m / 128), tiles): `tiles[y]` is expert | (128-token tile << 16).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedDownF16Kernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t m,
                             std::size_t k) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  // Q5_K: 256-element superblocks (header, high bits, codes), decoded per
  // K32 block as RoutedF16GEMMKernel does.
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  // Q6_K: each lane builds its K16 half's 16 codes (one scale) at fetch.
  constexpr bool kQ6K = kType == WeightType::kQ6_K;
  constexpr bool kIQ4 = kType == WeightType::kIQ4_NL;
  constexpr bool kQ2 = kType == WeightType::kQ2_0;
  constexpr bool kQ50 = kType == WeightType::kQ5_0;
  // Bytes per K32 block; a Q2_0 block covers two.
  constexpr int kBlockBytes = kQ5    ? 24
                              : kIQ4 ? static_cast<int>(kIQ4NLBlockBytes)
                              : kQ2  ? static_cast<int>(kQ2_0BlockBytes)
                              : kQ50 ? static_cast<int>(kQ5_0BlockBytes)
                                     : 34;
  // Activation stage: [kb][16-element quarter][token][16 B], as in
  // RoutedF16GEMMKernel, one padding slot per quarter plane.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // Epilogue: half the tile's F16 results at a time, rows padded to keep
  // 16-byte alignment and spread the 2-byte writes across banks.
  constexpr int kOutStride = 128 + 8;
  constexpr int kEpiTokens = 64;
  constexpr int kEpiBytes = kEpiTokens * kOutStride * 2;
  constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = kQ5K   ? (k / 256) * kQ5KBlockBytes
                                : kQ6K ? (k / 256) * kQ6KBlockBytes
                                : kQ2  ? (k / 64) * kBlockBytes
                                       : (k / 32) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * 128;
  // The K16 half this lane decodes: lo where the WMMA reads A, hi in the
  // partner lane.
  const int f_c = half_id ^ (sub_lane & 1);
  const int row = r_block + (wave_id * 16) + sub_lane;
  const bool row_live = row < m_i;
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(w) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; four per thread.
  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // Raw weights (scale word and 16 code bytes per K32 block) in two sets:
  // a stage computes from one while the next stage loads into the other.
  // Activations pass through registers into LDS before each stage.
  uint4 w_codes[2][BK];
  std::uint32_t w_head[2][BK];  ///< Q8_0 and IQ4_NL: d; Q5_1: d | m
  std::uint32_t w_high[2][BK];  ///< Q5_1, Q5_0: the block's high-bit word
  uint4 q5k_h[kQ5K ? 2 : 1];
  uint4 q5k_qh[kQ5K ? 2 : 1];
  uint4 q5k_c[kQ5K ? 2 : 1];
  // Padding tokens keep whatever their slots held: their columns are never
  // stored, and WMMA columns do not mix.
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&]<int S>(int kb0) {
    if constexpr (kQ5K) {
      // Superblock: d, dmin, 12 scale/min bytes | 32 high-bit bytes |
      // 128 code bytes; kb0 and kb0 + 1 share the same 32-byte nibble group.
      const int sb32 = kb0 % 8;
      const auto* sb = reinterpret_cast<const uint4*>(
          w_row + static_cast<std::size_t>(kb0 / 8) * kQ5KBlockBytes);
      q5k_h[S] = sb[0];
      q5k_qh[S] = sb[1 + f_c];
      q5k_c[S] = sb[3 + (sb32 / 2) * 2 + f_c];
    } else if constexpr (kQ6K) {
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        const int blk = kb0 + b;
        const std::uint8_t* sb = w_row + (blk / 8) * kQ6KBlockBytes;
        std::uint32_t codes[4];
        Q6KCodes(sb, blk % 8, f_c, codes);
        w_codes[S][b] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
        const float scale =
            Q6KScale(sb, 8 * ((blk % 8) / 4) + 2 * (blk % 4) + f_c);
        w_head[S][b] =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, 0.0F));
      }
    } else {
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        if constexpr (kQ2) {
          // This lane's K16 half: four code bytes of the 64-element block.
          const int kb = kb0 + b;
          const std::uint8_t* blk = w_row + ((kb / 2) * kBlockBytes);
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_codes[S][b].x,
                           blk + 2 + (8 * (kb % 2)) + (4 * f_c), 4);
          continue;
        }
        const std::uint8_t* blk = w_row + ((kb0 + b) * kBlockBytes);
        if constexpr (kQ50) {
          // Both K16 halves share the 16 nibble bytes and the high-bit word.
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_high[S][b], blk + 2, 4);
          __builtin_memcpy(&w_codes[S][b], blk + 6, 16);
          continue;
        }
        if constexpr (kQ5) {
          const uint2 head = *reinterpret_cast<const uint2*>(blk);
          w_head[S][b] = head.x;
          w_high[S][b] = head.y;
          w_codes[S][b] = *reinterpret_cast<const uint4*>(blk + 8);
        } else if constexpr (kIQ4) {
          // Both K16 halves are in the 16 code bytes: low nibbles, then high.
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_codes[S][b], blk + 2, 16);
        } else {
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_codes[S][b], blk + 2 + (16 * f_c), 16);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr float kMagic = kQ5 || kQ5K ? -1024.0F : kQ6K ? -1056.0F : -1152.0F;
  const __half2 magic = __floats2half2_rn(kMagic, kMagic);
  const auto compute_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      // This lane's K16 half of the row's block, as RoutedF16GEMMKernel
      // forms it: (scale, bias) = (d, 0) for Q8_0 and IQ4_NL, (d, m) for
      // Q5_1.
      std::uint32_t scale_bias;
      std::uint32_t q5k_high = 0;
      uint4 c;
      if constexpr (kQ5K) {
        const int sb32 = (kb0 % 8) + kb;
        const uint4 h = q5k_h[S];
        const uint4 qh = q5k_qh[S];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, h.x);
        const float scale =
            row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
        const std::uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          q5k_high |= GatherBit(qhw[i], sb32) << (4 * i);
        const unsigned nib_shift = 4U * static_cast<unsigned>(kb);
        const uint4 codes = q5k_c[S];
        c = make_uint4((codes.x >> nib_shift) & 0x0F0F0F0FU,
                       (codes.y >> nib_shift) & 0x0F0F0F0FU,
                       (codes.z >> nib_shift) & 0x0F0F0F0FU,
                       (codes.w >> nib_shift) & 0x0F0F0F0FU);
      } else {
        scale_bias = kQ5 ? w_head[S][kb] : (row_live ? w_head[S][kb] : 0U);
        if constexpr (kQ2 || kQ50 || kIQ4) {
          // Opaque, as the LDS word RoutedF16GEMMKernel reads: with a bias
          // the compiler can see is zero it rewrites the packed FMA, and rows
          // with a negative scale (real Q2_0 and IQ4_NL blocks) then round
          // differently.
          asm volatile("" : "+v"(scale_bias));
        }
        c = kQ2    ? Q2HalfFlipped(w_codes[S][kb].x)
            : kQ50 ? Q5_0HalfFlipped(w_codes[S][kb], w_high[S][kb], f_c)
                   : w_codes[S][kb];
      }
      const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
      const __half2 scale2 = __low2half2(sb);
      const __half2 bias2 = __high2half2(sb);
      const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
      __half2 h[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t nib;
        if constexpr (kQ2 || kQ50) {
          nib = words[i];
        } else if constexpr (kQ5) {
          nib = ((words[i] >> (4U * f_c)) & 0x0F0F0F0FU) |
                SpreadHighBits((w_high[S][kb] >> (16 * f_c + 4 * i)) & 0xFU);
        } else if constexpr (kQ5K) {
          nib = words[i] | SpreadHighBits((q5k_high >> (4 * i)) & 0xFU);
        } else if constexpr (kQ6K) {
          nib = words[i];
        } else if constexpr (kIQ4) {
          nib = Iq4Values(words[i] >> (4U * f_c)) ^ 0x80808080U;
        } else {
          nib = words[i] ^ 0x80808080U;
        }
        CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own;
      __builtin_memcpy(&own, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    __builtin_amdgcn_sched_barrier(0);
    compute_stage.template operator()<S>(kb0);
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (token n, rows 2i + half) holds acc[j][i]: stage F16 values per
  // half tile, then store each token's 128 rows as 16-byte chunks.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int part = 0; part < BN / kEpiTokens; ++part) {
    if (part * (kEpiTokens / 16) >= live_tok_tiles)
      break;
    if (part > 0)
      __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
      const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        scratch[((jj * 16) + sub_lane) * kOutStride + (wave_id * 16) + (2 * i) +
                half_id] = __float2half(acc[j][i]);
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < kEpiTokens * 16 / 256; ++unit) {
      const int flat = (unit * 256) + tid;
      const int tr = flat / 16;
      const int chunk = flat % 16;
      const int t = t_local + (part * kEpiTokens) + tr;
      const int r = r_block + (chunk * 8);
      if (t >= bucket_rows || r >= m_i)
        continue;
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst < 0)
        continue;
      const __half* src = scratch + (tr * kOutStride) + (chunk * 8);
      __half* o = out + (static_cast<std::size_t>(dst) * m) + r;
      if (m % 8 == 0) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < 8 && r + e < m_i; ++e)
          o[e] = src[e];
      }
    }
  }
}

// Paired K-quant gate/up projection with SwiGLU over 128-token tiles (F16
// rows in and out). Each wave owns eight gate rows and their matching up
// rows as one 16-row WMMA tile, with the codes in registers; activations
// are the only LDS stage. A stage is one 32-byte nibble group: K32 blocks
// 2g (low nibbles) and 2g + 1 (high), whose 16-byte halves each hold one
// K16 fragment of both blocks.
//
// As in RoutedDownF16Kernel, each lane decodes the K16 fragment its WMMA
// reads first (lo in the lane the hardware reads, hi in its partner) and
// one v_permlanex16 per dword supplies the other. A superblock's codes and
// header are loaded raw one stage ahead and decoded when their stage is
// committed, so no stage waits on the loads it has just issued.
//
// Every output keeps the previous paired route's arithmetic: the same F16
// weights (code * (d * sc) - dmin * mn, rounded once to F16 pairs), the same
// chain of two K16 WMMAs per K32 block from zero in K order, and the same
// SwiGLU rounding, so a row matches the separate gate and up projections at
// every tile height.
//
// IQ3_S and IQ4_XS keep the same waves: a stage loads its two K32 blocks'
// codes for this lane's K16 half, and the compute decodes them to signed
// bytes with RoutedF16GEMMKernel's per-block (d * scale, 0) half2, so their
// rows match the separate projections in the same way.
//
// grid (ceil(m / 64), tiles): `tiles[y]` is expert | (128-token tile << 16).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedPairF16Kernel(const void* __restrict__ w_gate,
                             const void* __restrict__ w_up,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t m,
                             std::size_t k) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage: one nibble group
  constexpr int kTokTiles = BN / 16;
  constexpr int kRows = 64;  // output rows (gate/up pairs) per block
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kIQ3 = kType == WeightType::kIQ3_S;
  constexpr bool kIQ4XS = kType == WeightType::kIQ4_XS;
  constexpr bool kIQ2S = kType == WeightType::kIQ2_S;
  constexpr bool kIQ3XXS = kType == WeightType::kIQ3_XXS;
  constexpr bool kIq = kIQ3 || kIQ4XS || kIQ2S || kIQ3XXS;
  constexpr std::size_t kBlockBytes = kIQ3      ? kIQ3SBlockBytes
                                      : kIQ4XS  ? kIQ4XSBlockBytes
                                      : kIQ2S   ? kIQ2SBlockBytes
                                      : kIQ3XXS ? kIQ3XXSBlockBytes
                                      : kQ5K    ? kQ5KBlockBytes
                                                : sizeof(Q4KBlock);
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kPairStride = kRows + 2;
  constexpr int kEpilogueBytes = BN * kPairStride * 2;
  constexpr int kLdsBytes =
      kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);
  __shared__ std::uint32_t s_grid[kIqGridWords<kType>];
  if constexpr (kIQ3 || kIQ2S || kIQ3XXS)
    StageIqGrid<kType>(s_grid);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_sb = static_cast<int>(k / 256);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 256) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
  const int row = r_block + (wave_id * 8) + (sub_lane % 8);
  const bool row_live = row < m_i;
  const int f_c = half_id ^ (sub_lane & 1);
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(sub_lane < 8 ? w_gate : w_up) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // A superblock's raw header, high bits and this lane's code chunks,
  // loaded with its first stage's fetch and decoded at that stage's commit.
  uint4 raw_header;
  uint4 raw_codes[4];  ///< chunk f_c of groups 0-3
  uint4 raw_qh[2];     ///< Q5_K: the 32 high-bit bytes
  // The committed superblock: header, nibble-packed codes per group.
  uint4 header = make_uint4(0u, 0u, 0u, 0u);
  uint4 codes[4];
  uint4 qh[2];
  // IQ: the stage's two K32 blocks, raw and committed. IQ4_XS: each block's
  // 16 code bytes, plus the stage's low scale byte in raw_iq_scales. IQ3_S
  // (iq[0] only): x/y this lane's grid-index words of the two blocks, z
  // their sign bytes, w their high-bit bytes and the stage's scale byte.
  // IQ2_S (iq[0] only): x this lane's two index bytes of each block, z its
  // two sign bytes of each, w the blocks' high-bit bytes, then scale bytes.
  // IQ3_XXS (iq[0] only): x/y this lane's index words, z/w the blocks'
  // sign and scale words.
  uint4 raw_iq[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  uint4 iq[2];
  std::uint32_t raw_iq_scales = 0;
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);

  const auto fetch_stage = [&]<int G>(int sb) {
    if constexpr (kIq) {
      const std::uint8_t* blk = w_row + (sb * kBlockBytes);
      if constexpr (G == 0)
        __builtin_memcpy(&raw_header.x, blk, 4);
      if constexpr (kIQ4XS) {
        raw_iq_scales = blk[4 + G];
        __builtin_memcpy(&raw_iq[0], blk + 8 + (32 * G), 16);
        __builtin_memcpy(&raw_iq[1], blk + 24 + (32 * G), 16);
      } else if constexpr (kIQ2S) {
        std::uint16_t part[2];
        __builtin_memcpy(&part[0], blk + 2 + (8 * G) + (2 * f_c), 2);
        __builtin_memcpy(&part[1], blk + 6 + (8 * G) + (2 * f_c), 2);
        raw_iq[0].x = part[0] | (static_cast<std::uint32_t>(part[1]) << 16U);
        __builtin_memcpy(&part[0], blk + 34 + (8 * G) + (2 * f_c), 2);
        __builtin_memcpy(&part[1], blk + 38 + (8 * G) + (2 * f_c), 2);
        raw_iq[0].z = part[0] | (static_cast<std::uint32_t>(part[1]) << 16U);
        __builtin_memcpy(&part[0], blk + 66 + (2 * G), 2);
        __builtin_memcpy(&part[1], blk + 74 + (2 * G), 2);
        raw_iq[0].w = part[0] | (static_cast<std::uint32_t>(part[1]) << 16U);
      } else if constexpr (kIQ3XXS) {
        __builtin_memcpy(&raw_iq[0].x, blk + 2 + (16 * G) + (4 * f_c), 4);
        __builtin_memcpy(&raw_iq[0].y, blk + 10 + (16 * G) + (4 * f_c), 4);
        __builtin_memcpy(&raw_iq[0].z, blk + 66 + (8 * G), 8);
      } else {
        std::uint16_t signs[2];
        std::uint16_t high;
        __builtin_memcpy(&raw_iq[0].x, blk + 2 + (16 * G) + (4 * f_c), 4);
        __builtin_memcpy(&raw_iq[0].y, blk + 10 + (16 * G) + (4 * f_c), 4);
        __builtin_memcpy(&signs[0], blk + 74 + (8 * G) + (2 * f_c), 2);
        __builtin_memcpy(&signs[1], blk + 78 + (8 * G) + (2 * f_c), 2);
        __builtin_memcpy(&high, blk + 66 + (2 * G), 2);
        raw_iq[0].z = signs[0] | (static_cast<std::uint32_t>(signs[1]) << 16U);
        raw_iq[0].w = high | (static_cast<std::uint32_t>(blk[106 + G]) << 16U);
      }
    } else if constexpr (G == 0) {
      const std::uint8_t* blk = w_row + (sb * kBlockBytes);
      const auto* chunks = reinterpret_cast<const uint4*>(blk);
      constexpr int kCodeChunk = kQ5K ? 3 : 1;
      raw_header = chunks[0];
      if constexpr (kQ5K) {
        raw_qh[0] = chunks[1];
        raw_qh[1] = chunks[2];
      }
#pragma unroll
      for (int g = 0; g < 4; ++g)
        raw_codes[g] = chunks[kCodeChunk + (g * 2) + f_c];
    }
    const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  // The committed stage's (scale, bias) for K32 block kb of the group, and
  // Q5_K's high-bit word.
  std::uint32_t own_scale = 0;          ///< block 2G + f_c
  std::uint32_t own_high = 0;           ///< Q5_K: block 2G + f_c
  std::uint32_t iq_scale[BK] = {0, 0};  ///< IQ: blocks 2G and 2G + 1
  const auto commit_stage = [&]<int G>() {
    if constexpr (kIq) {
      if constexpr (G == 0)
        header = raw_header;
      iq[0] = raw_iq[0];
      iq[1] = raw_iq[1];
      const float d = __half2float(__builtin_bit_cast(
          __half, static_cast<std::uint16_t>(header.x & 0xFFFFU)));
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        if constexpr (kIQ2S || kIQ3XXS) {
          // This lane's K16 half's scale, as RoutedF16GEMMKernel forms it.
          __half own;
          if constexpr (kIQ2S) {
            const std::uint32_t sc = (iq[0].w >> (16 + (8 * kb))) & 0xFFU;
            own = IqOddScale<3>(d, (sc >> (4 * f_c)) & 0xFU);
          } else {
            own = IqOddScale<2>(d, (kb == 0 ? iq[0].z : iq[0].w) >> 28U);
          }
          iq_scale[kb] = row_live
                             ? __builtin_bit_cast(
                                   std::uint32_t,
                                   __halves2half2(own, __float2half_rn(0.0F)))
                             : 0U;
          continue;
        }
        float scale;
        if constexpr (kIQ4XS) {
          const int ib = (2 * G) + kb;
          const std::uint32_t ls = ((raw_iq_scales >> (4 * kb)) & 0xFU) |
                                   (((header.x >> (16 + (2 * ib))) & 3U) << 4U);
          scale = d * static_cast<float>(static_cast<int>(ls) - 32);
        } else {
          scale = d * static_cast<float>(
                          1U + 2U * ((iq[0].w >> (16 + (4 * kb))) & 0xFU));
        }
        iq_scale[kb] = row_live
                           ? __builtin_bit_cast(std::uint32_t,
                                                __floats2half2_rn(scale, 0.0F))
                           : 0U;
      }
#pragma unroll
      for (int i = 0; i < kActFetch; ++i)
        s_act[a_slot[i]] = a_data[i];
      return;
    }
    if constexpr (G == 0) {
      header = raw_header;
#pragma unroll
      for (int g = 0; g < 4; ++g)
        codes[g] = raw_codes[g];
      if constexpr (kQ5K) {
        qh[0] = raw_qh[0];
        qh[1] = raw_qh[1];
      }
    }
    const int sb32 = (2 * G) + f_c;
    // The first four scale/min bytes live in y/z; the others' low nibbles
    // share w, their high two bits reuse those y/z bytes.
    const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
    const std::uint32_t scale_byte = header.y >> shift;
    const std::uint32_t min_byte = header.z >> shift;
    std::uint32_t sc;
    std::uint32_t mn;
    if (sb32 < 4) {
      sc = scale_byte & 0x3FU;
      mn = min_byte & 0x3FU;
    } else {
      const std::uint32_t packed = header.w >> shift;
      sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
      mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
    }
    const __half2 dm = __builtin_bit_cast(__half2, header.x);
    const float scale =
        row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
    const float offset =
        row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
    own_scale =
        __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
    if constexpr (kQ5K) {
      // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
      const std::uint32_t q[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w,
                                  qh[1].x, qh[1].y, qh[1].z, qh[1].w};
      std::uint32_t high = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        high |= GatherBit(q[i], sb32) << (4 * i);
      own_high = high;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  // IQ carries signed bytes as q + 128, like RoutedF16GEMMKernel.
  const __half2 magic =
      __floats2half2_rn(kIq ? -1152.0F : -1024.0F, kIq ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]<int G>() {
    // IQ stages read iq instead; their codes are never committed.
    const uint4 c = kIq ? make_uint4(0u, 0u, 0u, 0u) : codes[G];
    const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
    const std::uint32_t peer_scale = SwapHalves(own_scale);
    const std::uint32_t peer_high = kQ5K ? SwapHalves(own_high) : 0U;
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      __half2 h[8];
      if constexpr (kIq) {
        const __half2 sb = __builtin_bit_cast(__half2, iq_scale[kb]);
        uint4 v;
        if constexpr (kIQ4XS) {
          v = Iq4Half(iq[kb], f_c);
        } else if constexpr (kIQ2S) {
          v = Iq2sHalf(s_grid, (iq[0].x >> (16 * kb)) & 0xFFFFU,
                       (iq[0].z >> (16 * kb)) & 0xFFFFU,
                       (iq[0].w >> (8 * kb)) & 0xFFU, f_c);
        } else if constexpr (kIQ3XXS) {
          v = Iq3xxsHalf(s_grid, kb == 0 ? iq[0].x : iq[0].y,
                         kb == 0 ? iq[0].z : iq[0].w, f_c);
        } else {
          v = Iq3Half(s_grid, kb == 0 ? iq[0].x : iq[0].y,
                      (iq[0].z >> (16 * kb)) & 0xFFFFU,
                      (iq[0].w >> (8 * kb)) & 0xFFU, f_c);
        }
        const std::uint32_t values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          CodesToHalves(values[i] ^ 0x80808080U, magic, __low2half2(sb),
                        __high2half2(sb), h[2 * i], h[2 * i + 1]);
        }
      } else {
        const __half2 sb =
            __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        const std::uint32_t high =
            kQ5K ? ((f_c == kb ? own_high : peer_high) >> (16U * f_c)) : 0U;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
          if constexpr (kQ5K)
            nib |= SpreadHighBits((high >> (4 * i)) & 0xFU);
          CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
        }
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own;
      __builtin_memcpy(&own, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int G>(int sb) {
    commit_stage.template operator()<G>();
    __syncthreads();
    if constexpr (G < 3)
      fetch_stage.template operator()<G + 1>(sb);
    else if (sb + 1 < num_sb)
      fetch_stage.template operator()<0>(sb + 1);
    compute_stage.template operator()<G>();
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int sb = 0; sb < num_sb; ++sb) {
    run_stage.template operator()<0>(sb);
    run_stage.template operator()<1>(sb);
    run_stage.template operator()<2>(sb);
    run_stage.template operator()<3>(sb);
  }

  // Lane (token n, rows 2l + half) holds gate rows in acc[j][l] and the
  // matching up rows in acc[j][l + 4]. SwiGLU in registers, then all F16
  // results are staged once so stores cover the full 64-column output row.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float product = acc[j][l + 4] * acc[j][l];
      asm volatile("" : "+v"(product));
      float value = product * SigmoidF(acc[j][l]);
      asm volatile("" : "+v"(value));
      scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l +
              half_id] = __float2half(value);
    }
  }
  __syncthreads();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 2;
    const int t = t_local + flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows && r < m_i) {
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst >= 0) {
        const auto offset = static_cast<std::size_t>(dst) * m + r;
        const int src = (flat / kRows) * kPairStride + flat % kRows;
        if (m % 2 == 0 && r + 1 < m_i) {
          *reinterpret_cast<__half2*>(out + offset) =
              *reinterpret_cast<const __half2*>(scratch + src);
        } else {
          out[offset] = scratch[src];
          if (r + 1 < m_i)
            out[offset + 1] = scratch[src + 1];
        }
      }
    }
  }
}

}  // namespace

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    case WeightType::kQ5_1:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    case WeightType::kIQ3_S:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ3_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k);
      return true;
    case WeightType::kIQ4_XS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_XS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k);
      return true;
    case WeightType::kIQ4_NL:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_NL, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k);
      return true;
    case WeightType::kIQ2_S:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k);
      return true;
    case WeightType::kIQ3_XXS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ3_XXS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k);
      return true;
    case WeightType::kQ2_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ2_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    case WeightType::kQ5_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k);
      return true;
    default:
      // Q6_K rows take RoutedDownF16Kernel (128-row tiles) only.
      return false;
  }
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K ||
       type == WeightType::kQ6_K || type == WeightType::kIQ3_S ||
       type == WeightType::kIQ4_XS || type == WeightType::kIQ2_S ||
       type == WeightType::kIQ3_XXS)
          ? 256
          : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 128: {
      if (out_half == nullptr || swiglu_gate != nullptr)
        return false;
      const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
      const auto kernel =
          type == WeightType::kQ5_1   ? RoutedDownF16Kernel<WeightType::kQ5_1>
          : type == WeightType::kQ8_0 ? RoutedDownF16Kernel<WeightType::kQ8_0>
          : type == WeightType::kQ5_K ? RoutedDownF16Kernel<WeightType::kQ5_K>
          : type == WeightType::kQ6_K ? RoutedDownF16Kernel<WeightType::kQ6_K>
          : type == WeightType::kIQ4_NL
              ? RoutedDownF16Kernel<WeightType::kIQ4_NL>
          : type == WeightType::kQ2_0 ? RoutedDownF16Kernel<WeightType::kQ2_0>
          : type == WeightType::kQ5_0 ? RoutedDownF16Kernel<WeightType::kQ5_0>
                                      : nullptr;
      if (kernel == nullptr)
        return false;
      hipLaunchKernelGGL(kernel, grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, out_half, m, k);
      return true;
    }
    default:
      return false;
  }
}

constexpr std::size_t kQ8PairRows = 128;

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  // 128-token tiles decode each expert's weights once per wide bucket; in
  // prefill they also beat narrower tiles on short buckets.
  // The K-quant pairs read 256-element superblocks; the Q8_0 pair reads 32.
  const std::size_t block = type == WeightType::kQ8_0 ? 64 : 256;
  if (m == 0 || k == 0 || k % block != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  const std::size_t rows = type == WeightType::kQ8_0 ? kQ8PairRows : 64;
  const dim3 grid(static_cast<unsigned int>((m + rows - 1) / rows), n_tiles);
  const auto kernel =
      type == WeightType::kQ4_K      ? RoutedPairF16Kernel<WeightType::kQ4_K>
      : type == WeightType::kQ5_K    ? RoutedPairF16Kernel<WeightType::kQ5_K>
      : type == WeightType::kIQ3_S   ? RoutedPairF16Kernel<WeightType::kIQ3_S>
      : type == WeightType::kIQ4_XS  ? RoutedPairF16Kernel<WeightType::kIQ4_XS>
      : type == WeightType::kIQ2_S   ? RoutedPairF16Kernel<WeightType::kIQ2_S>
      : type == WeightType::kIQ3_XXS ? RoutedPairF16Kernel<WeightType::kIQ3_XXS>
      : type == WeightType::kQ8_0    ? RoutedPairQ8F16Kernel<kQ8PairRows / 64>
                                     : nullptr;
  if (kernel == nullptr)
    return false;
  hipLaunchKernelGGL(kernel, grid, dim3(kThreads), 0, stream, gate, up, x,
                     tiles, pad_bounds, rows_in, rows_out, out, m, k);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
