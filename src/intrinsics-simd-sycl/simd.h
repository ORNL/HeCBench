// SYCL does not provide the CUDA SIMD-within-a-word intrinsics. This header
// implements the ones used by the benchmark with SYCL vectors and integer
// arithmetic only, without backend-specific functions.
//
// Halfword functions operate on two-element vectors of 16-bit integers. Byte
// vectors are often processed one element at a time, so byte functions either
// use integer arithmetic on the whole word, or process the odd and the even
// bytes separately with the halfword function. For the latter, each byte is
// placed in the upper half of a 16-bit lane with zeros below.

#ifndef SIMD_H
#define SIMD_H

#include <sycl/sycl.hpp>

using simd_u32 = unsigned int;
using simd_s16 = sycl::short2;
using simd_u16 = sycl::ushort2;
using simd_u8  = sycl::uchar4;

inline simd_s16 to_s16(simd_u32 a) { return sycl::bit_cast<simd_s16>(a); }
inline simd_u16 to_u16(simd_u32 a) { return sycl::bit_cast<simd_u16>(a); }
inline simd_u8  to_u8(simd_u32 a)  { return sycl::bit_cast<simd_u8>(a); }

template <typename V>
inline simd_u32 to_u32(V v) { return sycl::bit_cast<simd_u32>(v); }

// flipping the sign bits maps signed order to unsigned order
constexpr simd_u32 simd_sign2 = 0x80008000u;
constexpr simd_u32 simd_sign4 = 0x80808080u;

// Apply a halfword function to the odd and the even bytes
template <typename F>
inline simd_u32 simd_bytes(simd_u32 a, simd_u32 b, F f) {
  const simd_u32 odd  = f(a & 0xff00ff00u, b & 0xff00ff00u);
  const simd_u32 even = f((a << 8) & 0xff00ff00u, (b << 8) & 0xff00ff00u);
  return (odd & 0xff00ff00u) | ((even >> 8) & 0x00ff00ffu);
}
#define SIMD_BYTES1(name) \
  inline simd_u32 name##4(simd_u32 a) { \
    return simd_bytes(a, 0, [](simd_u32 x, simd_u32) { return name##2(x); }); \
  }
#define SIMD_BYTES2(name) \
  inline simd_u32 name##4(simd_u32 a, simd_u32 b) { \
    return simd_bytes(a, b, [](simd_u32 x, simd_u32 y) { return name##2(x, y); }); \
  }

// Absolute value and negation.
//
// Workaround: saturating negation would simply be sub_sat(0, x), but ptxas
// before CUDA 13.3 miscompiles it for 16-bit integers when optimizing, and
// returns -32768 instead of 32767 for x = -32768. See
// https://github.com/llvm/llvm-project/issues/160482 (NVIDIA bug 5563103).
// Raising -32768 to -32767 before negating avoids the overflow. This can be
// replaced with sub_sat once CUDA toolkits before 13.3 need no support.
inline simd_s16 simd_clamp(simd_u32 a) { return sycl::max(to_s16(a), simd_s16(-32767)); }
inline simd_u32 __vneg2(simd_u32 a)   { return to_u32(simd_u16(0) - to_u16(a)); }
inline simd_u32 __vneg4(simd_u32 a)   { return to_u32(simd_u8(0)  - to_u8(a)); }
inline simd_u32 __vnegss2(simd_u32 a) { return to_u32(simd_s16(0) - simd_clamp(a)); }
inline simd_u32 __vabs2(simd_u32 a)   { return to_u32(sycl::max(to_s16(a), to_s16(__vneg2(a)))); }
inline simd_u32 __vabsss2(simd_u32 a) { return to_u32(sycl::max(to_s16(a), to_s16(__vnegss2(a)))); }
SIMD_BYTES1(__vnegss)
SIMD_BYTES1(__vabs)
SIMD_BYTES1(__vabsss)

// addition and subtraction: wrapping, signed and unsigned saturation
inline simd_u32 __vadd2(simd_u32 a, simd_u32 b)   { return to_u32(to_u16(a) + to_u16(b)); }
inline simd_u32 __vadd4(simd_u32 a, simd_u32 b)   { return to_u32(to_u8(a)  + to_u8(b)); }
inline simd_u32 __vaddss2(simd_u32 a, simd_u32 b) { return to_u32(sycl::add_sat(to_s16(a), to_s16(b))); }
SIMD_BYTES2(__vaddss)
inline simd_u32 __vaddus2(simd_u32 a, simd_u32 b) { return to_u32(sycl::add_sat(to_u16(a), to_u16(b))); }
SIMD_BYTES2(__vaddus)

inline simd_u32 __vsub2(simd_u32 a, simd_u32 b)   { return to_u32(to_u16(a) - to_u16(b)); }
inline simd_u32 __vsub4(simd_u32 a, simd_u32 b)   { return to_u32(to_u8(a)  - to_u8(b)); }
inline simd_u32 __vsubss2(simd_u32 a, simd_u32 b) { return to_u32(sycl::sub_sat(to_s16(a), to_s16(b))); }
SIMD_BYTES2(__vsubss)
inline simd_u32 __vsubus2(simd_u32 a, simd_u32 b) { return to_u32(sycl::sub_sat(to_u16(a), to_u16(b))); }
SIMD_BYTES2(__vsubus)

// minimum and maximum
inline simd_u32 __vmaxs2(simd_u32 a, simd_u32 b) { return to_u32(sycl::max(to_s16(a), to_s16(b))); }
SIMD_BYTES2(__vmaxs)
inline simd_u32 __vmaxu2(simd_u32 a, simd_u32 b) { return to_u32(sycl::max(to_u16(a), to_u16(b))); }
SIMD_BYTES2(__vmaxu)
inline simd_u32 __vmins2(simd_u32 a, simd_u32 b) { return to_u32(sycl::min(to_s16(a), to_s16(b))); }
SIMD_BYTES2(__vmins)
inline simd_u32 __vminu2(simd_u32 a, simd_u32 b) { return to_u32(sycl::min(to_u16(a), to_u16(b))); }
SIMD_BYTES2(__vminu)

// absolute difference
inline simd_u32 __vabsdiffu2(simd_u32 a, simd_u32 b) { return to_u32(to_u16(__vmaxu2(a, b)) - to_u16(__vminu2(a, b))); }
SIMD_BYTES2(__vabsdiffu)
inline simd_u32 __vabsdiffs2(simd_u32 a, simd_u32 b) { return __vabsdiffu2(a ^ simd_sign2, b ^ simd_sign2); }
inline simd_u32 __vabsdiffs4(simd_u32 a, simd_u32 b) { return __vabsdiffu4(a ^ simd_sign4, b ^ simd_sign4); }

// sum of absolute differences
inline simd_u32 __vsadu2(simd_u32 a, simd_u32 b) {
  const simd_u32 d = __vabsdiffu2(a, b);
  return (d & 0xffffu) + (d >> 16);
}
inline simd_u32 __vsadu4(simd_u32 a, simd_u32 b) {
  const simd_u32 d = __vabsdiffu4(a, b);
  const simd_u32 s = (d & 0x00ff00ffu) + ((d >> 8) & 0x00ff00ffu);
  return (s & 0xffffu) + (s >> 16);
}
inline simd_u32 __vsads2(simd_u32 a, simd_u32 b) { return __vsadu2(a ^ simd_sign2, b ^ simd_sign2); }
inline simd_u32 __vsads4(simd_u32 a, simd_u32 b) { return __vsadu4(a ^ simd_sign4, b ^ simd_sign4); }

// average: hadd rounds down, the unsigned average rounds up
inline simd_u32 __vhaddu2(simd_u32 a, simd_u32 b) { return (a & b) + (((a ^ b) >> 1) & 0x7fff7fffu); }
inline simd_u32 __vhaddu4(simd_u32 a, simd_u32 b) { return (a & b) + (((a ^ b) >> 1) & 0x7f7f7f7fu); }
inline simd_u32 __vavgu2(simd_u32 a, simd_u32 b)  { return (a | b) - (((a ^ b) >> 1) & 0x7fff7fffu); }
inline simd_u32 __vavgu4(simd_u32 a, simd_u32 b)  { return (a | b) - (((a ^ b) >> 1) & 0x7f7f7f7fu); }

// The signed average rounds halves away from zero: round down, then add one
// where the sum is odd and the result is not negative.
inline simd_u32 __vavgs2(simd_u32 a, simd_u32 b) {
  const simd_u32 r = __vhaddu2(a ^ simd_sign2, b ^ simd_sign2) ^ simd_sign2;
  return r + ((a ^ b) & ~(r >> 15) & 0x00010001u);
}
inline simd_u32 __vavgs4(simd_u32 a, simd_u32 b) {
  const simd_u32 r = __vhaddu4(a ^ simd_sign4, b ^ simd_sign4) ^ simd_sign4;
  return r + ((a ^ b) & ~(r >> 7) & 0x01010101u);
}

// Comparison. simd_gt and simd_ne return the result in the top bit of each lane:
// a > b if a + ~b carries out of the lane, which is the top bit of the average.
inline simd_u32 simd_gt2(simd_u32 a, simd_u32 b) { return __vhaddu2(a, ~b) & simd_sign2; }
inline simd_u32 simd_gt4(simd_u32 a, simd_u32 b) { return __vhaddu4(a, ~b) & simd_sign4; }
inline simd_u32 simd_ne2(simd_u32 a, simd_u32 b) {
  const simd_u32 x = a ^ b;
  return (((x & ~simd_sign2) + ~simd_sign2) | x) & simd_sign2;
}
inline simd_u32 simd_ne4(simd_u32 a, simd_u32 b) {
  const simd_u32 x = a ^ b;
  return (((x & ~simd_sign4) + ~simd_sign4) | x) & simd_sign4;
}

// __vset sets a lane to one if true, __vcmp sets all of its bits
#define SIMD_COMPARE(name, W, top)                                                            \
  inline simd_u32 __vset##name##W(simd_u32 a, simd_u32 b) { return (top) >> (32 / W - 1); }   \
  inline simd_u32 __vcmp##name##W(simd_u32 a, simd_u32 b) {                                   \
    const simd_u32 t = (top);                                                                 \
    return (t << 1) - (t >> (32 / W - 1));                                                    \
  }
#define SIMD_COMPARE_ALL(W)                                                         \
  SIMD_COMPARE(ne,  W, simd_ne##W(a, b))                                            \
  SIMD_COMPARE(eq,  W, simd_ne##W(a, b) ^ simd_sign##W)                             \
  SIMD_COMPARE(gtu, W, simd_gt##W(a, b))                                            \
  SIMD_COMPARE(ltu, W, simd_gt##W(b, a))                                            \
  SIMD_COMPARE(geu, W, simd_gt##W(b, a) ^ simd_sign##W)                             \
  SIMD_COMPARE(leu, W, simd_gt##W(a, b) ^ simd_sign##W)                             \
  SIMD_COMPARE(gts, W, simd_gt##W(a ^ simd_sign##W, b ^ simd_sign##W))              \
  SIMD_COMPARE(lts, W, simd_gt##W(b ^ simd_sign##W, a ^ simd_sign##W))              \
  SIMD_COMPARE(ges, W, simd_gt##W(b ^ simd_sign##W, a ^ simd_sign##W) ^ simd_sign##W) \
  SIMD_COMPARE(les, W, simd_gt##W(a ^ simd_sign##W, b ^ simd_sign##W) ^ simd_sign##W)
SIMD_COMPARE_ALL(2)
SIMD_COMPARE_ALL(4)
#undef SIMD_COMPARE_ALL
#undef SIMD_COMPARE
#undef SIMD_BYTES1
#undef SIMD_BYTES2

// two- and three-way min/max and add followed by min/max
#define SIMD_MINMAX(op)                                                                                           \
  inline int      __vi##op##_s32_relu(int a, int b) { return sycl::max(sycl::op(a, b), 0); }                      \
  inline simd_u32 __vi##op##_s16x2_relu(simd_u32 a, simd_u32 b) { return __vmaxs2(__v##op##s2(a, b), 0); }        \
  inline int      __vi##op##3_s32(int a, int b, int c) { return sycl::op(sycl::op(a, b), c); }                    \
  inline simd_u32 __vi##op##3_u32(simd_u32 a, simd_u32 b, simd_u32 c) { return sycl::op(sycl::op(a, b), c); }     \
  inline simd_u32 __vi##op##3_s16x2(simd_u32 a, simd_u32 b, simd_u32 c) {                                         \
    return __v##op##s2(__v##op##s2(a, b), c);                                                                     \
  }                                                                                                               \
  inline simd_u32 __vi##op##3_u16x2(simd_u32 a, simd_u32 b, simd_u32 c) {                                         \
    return __v##op##u2(__v##op##u2(a, b), c);                                                                     \
  }                                                                                                               \
  inline int      __vi##op##3_s32_relu(int a, int b, int c) { return sycl::max(__vi##op##3_s32(a, b, c), 0); }    \
  inline simd_u32 __vi##op##3_s16x2_relu(simd_u32 a, simd_u32 b, simd_u32 c) {                                    \
    return __vmaxs2(__vi##op##3_s16x2(a, b, c), 0);                                                               \
  }                                                                                                               \
  inline int      __viadd##op##_s32(int a, int b, int c) { return sycl::op((int)((simd_u32)a + (simd_u32)b), c); } \
  inline simd_u32 __viadd##op##_u32(simd_u32 a, simd_u32 b, simd_u32 c) { return sycl::op(a + b, c); }            \
  inline simd_u32 __viadd##op##_s16x2(simd_u32 a, simd_u32 b, simd_u32 c) {                                       \
    return __v##op##s2(__vadd2(a, b), c);                                                                         \
  }                                                                                                               \
  inline simd_u32 __viadd##op##_u16x2(simd_u32 a, simd_u32 b, simd_u32 c) {                                       \
    return __v##op##u2(__vadd2(a, b), c);                                                                         \
  }                                                                                                               \
  inline int      __viadd##op##_s32_relu(int a, int b, int c) { return sycl::max(__viadd##op##_s32(a, b, c), 0); } \
  inline simd_u32 __viadd##op##_s16x2_relu(simd_u32 a, simd_u32 b, simd_u32 c) {                                  \
    return __vmaxs2(__viadd##op##_s16x2(a, b, c), 0);                                                             \
  }

SIMD_MINMAX(max)
SIMD_MINMAX(min)
#undef SIMD_MINMAX

// min/max that also report whether the first operand was selected
#define SIMD_MINMAX_PRED(op, cmp)                                                          \
  inline int __vib##op##_s32(int a, int b, bool* pred) {                                   \
    *pred = a cmp b;                                                                       \
    return sycl::op(a, b);                                                                 \
  }                                                                                        \
  inline simd_u32 __vib##op##_u32(simd_u32 a, simd_u32 b, bool* pred) {                    \
    *pred = a cmp b;                                                                       \
    return sycl::op(a, b);                                                                 \
  }                                                                                        \
  inline simd_u32 __vib##op##_s16x2(simd_u32 a, simd_u32 b, bool* pred_hi, bool* pred_lo) { \
    *pred_hi = to_s16(a).y() cmp to_s16(b).y();                                            \
    *pred_lo = to_s16(a).x() cmp to_s16(b).x();                                            \
    return __v##op##s2(a, b);                                                              \
  }                                                                                        \
  inline simd_u32 __vib##op##_u16x2(simd_u32 a, simd_u32 b, bool* pred_hi, bool* pred_lo) { \
    *pred_hi = to_u16(a).y() cmp to_u16(b).y();                                            \
    *pred_lo = to_u16(a).x() cmp to_u16(b).x();                                            \
    return __v##op##u2(a, b);                                                              \
  }

SIMD_MINMAX_PRED(max, >=)
SIMD_MINMAX_PRED(min, <=)
#undef SIMD_MINMAX_PRED

#endif
