// HIP does not provide the CUDA SIMD-within-a-word intrinsics. This header
// implements the ones used by the benchmark for AMD GPUs with packed 16-bit
// vector operations, integer arithmetic, and the AMDGCN sad and lerp builtins.
//
// Byte functions process the odd and the even bytes separately with the halfword
// function. Each byte is placed in the upper half of a 16-bit part with zeros below.

#ifndef SIMD_H
#define SIMD_H

#include <hip/hip_runtime.h>

typedef unsigned int uint;
typedef short          simd_s16 __attribute__((ext_vector_type(2)));
typedef unsigned short simd_u16 __attribute__((ext_vector_type(2)));

#define SIMD_FUNC __device__ __forceinline__

// flipping the sign bits maps signed order to unsigned order
#define SIMD_SIGN2 0x80008000u
#define SIMD_SIGN4 0x80808080u

SIMD_FUNC simd_s16 simd_s(uint a) { return __builtin_bit_cast(simd_s16, a); }
SIMD_FUNC simd_u16 simd_u(uint a) { return __builtin_bit_cast(simd_u16, a); }
SIMD_FUNC uint simd_w(simd_s16 a) { return __builtin_bit_cast(uint, a); }
SIMD_FUNC uint simd_w(simd_u16 a) { return __builtin_bit_cast(uint, a); }

SIMD_FUNC uint simd_odd(uint a)  { return a & 0xff00ff00u; }
SIMD_FUNC uint simd_even(uint a) { return (a << 8) & 0xff00ff00u; }
SIMD_FUNC uint simd_merge(uint odd, uint even) {
  return (odd & 0xff00ff00u) | ((even >> 8) & 0x00ff00ffu);
}

// Define name2 and name4 from an expression on the 16-bit vectors x and y
#define SIMD_UNARY(name, T, expr)                                 \
  SIMD_FUNC uint name##2(uint a) {                                \
    auto x = simd_##T(a);                                         \
    return simd_w(expr);                                          \
  }                                                               \
  SIMD_FUNC uint name##4(uint a) {                                \
    return simd_merge(name##2(simd_odd(a)), name##2(simd_even(a))); \
  }

#define SIMD_BINARY(name, T, expr)                                \
  SIMD_FUNC uint name##2(uint a, uint b) {                        \
    auto x = simd_##T(a);                                         \
    auto y = simd_##T(b);                                         \
    return simd_w(expr);                                          \
  }                                                               \
  SIMD_FUNC uint name##4(uint a, uint b) {                        \
    return simd_merge(name##2(simd_odd(a), simd_odd(b)),          \
                      name##2(simd_even(a), simd_even(b)));       \
  }

// absolute value and negation
SIMD_UNARY(__vabs,   u, __builtin_elementwise_max(simd_s(a), simd_s(simd_w(-x))))
SIMD_UNARY(__vabsss, s, __builtin_elementwise_max(x, __builtin_elementwise_sub_sat(simd_s(0), x)))
SIMD_UNARY(__vneg,   u, -x)
SIMD_UNARY(__vnegss, s, __builtin_elementwise_sub_sat(simd_s(0), x))

// addition and subtraction: wrapping, signed and unsigned saturation
SIMD_BINARY(__vadd,   u, x + y)
SIMD_BINARY(__vaddss, s, __builtin_elementwise_add_sat(x, y))
SIMD_BINARY(__vaddus, u, __builtin_elementwise_add_sat(x, y))
SIMD_BINARY(__vsub,   u, x - y)
SIMD_BINARY(__vsubss, s, __builtin_elementwise_sub_sat(x, y))
SIMD_BINARY(__vsubus, u, __builtin_elementwise_sub_sat(x, y))

// minimum and maximum
SIMD_BINARY(__vmaxs, s, __builtin_elementwise_max(x, y))
SIMD_BINARY(__vmaxu, u, __builtin_elementwise_max(x, y))
SIMD_BINARY(__vmins, s, __builtin_elementwise_min(x, y))
SIMD_BINARY(__vminu, u, __builtin_elementwise_min(x, y))

// absolute difference
SIMD_BINARY(__vabsdiffu, u, __builtin_elementwise_max(x, y) - __builtin_elementwise_min(x, y))
SIMD_FUNC uint __vabsdiffs2(uint a, uint b) { return __vabsdiffu2(a ^ SIMD_SIGN2, b ^ SIMD_SIGN2); }
SIMD_FUNC uint __vabsdiffs4(uint a, uint b) { return __vabsdiffu4(a ^ SIMD_SIGN4, b ^ SIMD_SIGN4); }

// sum of absolute differences
SIMD_FUNC uint __vsadu2(uint a, uint b) { return __builtin_amdgcn_sad_u16(a, b, 0); }
SIMD_FUNC uint __vsadu4(uint a, uint b) { return __builtin_amdgcn_sad_u8(a, b, 0); }
SIMD_FUNC uint __vsads2(uint a, uint b) { return __vsadu2(a ^ SIMD_SIGN2, b ^ SIMD_SIGN2); }
SIMD_FUNC uint __vsads4(uint a, uint b) { return __vsadu4(a ^ SIMD_SIGN4, b ^ SIMD_SIGN4); }

// average, rounded down (hadd) or up (unsigned avg)
SIMD_FUNC uint __vhaddu2(uint a, uint b) { return (a & b) + (((a ^ b) >> 1) & 0x7fff7fffu); }
SIMD_FUNC uint __vhaddu4(uint a, uint b) { return __builtin_amdgcn_lerp(a, b, 0); }
SIMD_FUNC uint __vavgu2(uint a, uint b) { return (a | b) - (((a ^ b) >> 1) & 0x7fff7fffu); }
SIMD_FUNC uint __vavgu4(uint a, uint b) { return __builtin_amdgcn_lerp(a, b, 0x01010101u); }

// The signed average rounds halves away from zero: round down, then add one
// where the sum is odd and the result is not negative.
SIMD_FUNC uint __vavgs2(uint a, uint b) {
  uint r = __vhaddu2(a ^ SIMD_SIGN2, b ^ SIMD_SIGN2) ^ SIMD_SIGN2;
  return r + ((a ^ b) & ~(r >> 15) & 0x00010001u);
}
SIMD_FUNC uint __vavgs4(uint a, uint b) {
  uint r = __vhaddu4(a ^ SIMD_SIGN4, b ^ SIMD_SIGN4) ^ SIMD_SIGN4;
  return r + ((a ^ b) & ~(r >> 7) & 0x01010101u);
}

// comparison: __vcmp sets all bits of a part if true, __vset sets it to one
#define SIMD_COMPARE(op, T, expr)                                             \
  SIMD_BINARY(__vcmp##op, T, expr)                                            \
  SIMD_FUNC uint __vset##op##2(uint a, uint b) { return __vcmp##op##2(a, b) & 0x00010001u; } \
  SIMD_FUNC uint __vset##op##4(uint a, uint b) { return __vcmp##op##4(a, b) & 0x01010101u; }

SIMD_COMPARE(eq,  u, x == y)
SIMD_COMPARE(ne,  u, x != y)
SIMD_COMPARE(ges, s, x >= y)
SIMD_COMPARE(geu, u, x >= y)
SIMD_COMPARE(gts, s, x > y)
SIMD_COMPARE(gtu, u, x > y)
SIMD_COMPARE(les, s, x <= y)
SIMD_COMPARE(leu, u, x <= y)
SIMD_COMPARE(lts, s, x < y)
SIMD_COMPARE(ltu, u, x < y)

// two- and three-way min/max and add followed by min/max. "relu" clamps
// negative results to zero.
#define SIMD_MINMAX(op)                                                                                    \
  SIMD_FUNC int  __vi##op##_s32_relu(int a, int b) { return max(op(a, b), 0); }                             \
  SIMD_FUNC uint __vi##op##_s16x2_relu(uint a, uint b) { return __vmaxs2(__v##op##s2(a, b), 0); }           \
  SIMD_FUNC int  __vi##op##3_s32(int a, int b, int c) { return op(op(a, b), c); }                           \
  SIMD_FUNC uint __vi##op##3_u32(uint a, uint b, uint c) { return op(op(a, b), c); }                        \
  SIMD_FUNC uint __vi##op##3_s16x2(uint a, uint b, uint c) { return __v##op##s2(__v##op##s2(a, b), c); }    \
  SIMD_FUNC uint __vi##op##3_u16x2(uint a, uint b, uint c) { return __v##op##u2(__v##op##u2(a, b), c); }    \
  SIMD_FUNC int  __vi##op##3_s32_relu(int a, int b, int c) { return max(__vi##op##3_s32(a, b, c), 0); }     \
  SIMD_FUNC uint __vi##op##3_s16x2_relu(uint a, uint b, uint c) {                                           \
    return __vmaxs2(__vi##op##3_s16x2(a, b, c), 0);                                                         \
  }                                                                                                        \
  SIMD_FUNC int  __viadd##op##_s32(int a, int b, int c) { return op((int)((uint)a + (uint)b), c); }         \
  SIMD_FUNC uint __viadd##op##_u32(uint a, uint b, uint c) { return op(a + b, c); }                         \
  SIMD_FUNC uint __viadd##op##_s16x2(uint a, uint b, uint c) { return __v##op##s2(__vadd2(a, b), c); }      \
  SIMD_FUNC uint __viadd##op##_u16x2(uint a, uint b, uint c) { return __v##op##u2(__vadd2(a, b), c); }      \
  SIMD_FUNC int  __viadd##op##_s32_relu(int a, int b, int c) { return max(__viadd##op##_s32(a, b, c), 0); } \
  SIMD_FUNC uint __viadd##op##_s16x2_relu(uint a, uint b, uint c) {                                         \
    return __vmaxs2(__viadd##op##_s16x2(a, b, c), 0);                                                       \
  }

SIMD_MINMAX(max)
SIMD_MINMAX(min)

// min/max that also report whether the first operand was selected
#define SIMD_MINMAX_PRED(op, cmp)                                           \
  SIMD_FUNC int __vib##op##_s32(int a, int b, bool* pred) {                 \
    *pred = a cmp b;                                                        \
    return op(a, b);                                                        \
  }                                                                         \
  SIMD_FUNC uint __vib##op##_u32(uint a, uint b, bool* pred) {              \
    *pred = a cmp b;                                                        \
    return op(a, b);                                                        \
  }                                                                         \
  SIMD_FUNC uint __vib##op##_s16x2(uint a, uint b, bool* pred_hi, bool* pred_lo) { \
    *pred_hi = simd_s(a).y cmp simd_s(b).y;                                 \
    *pred_lo = simd_s(a).x cmp simd_s(b).x;                                 \
    return __v##op##s2(a, b);                                               \
  }                                                                         \
  SIMD_FUNC uint __vib##op##_u16x2(uint a, uint b, bool* pred_hi, bool* pred_lo) { \
    *pred_hi = simd_u(a).y cmp simd_u(b).y;                                 \
    *pred_lo = simd_u(a).x cmp simd_u(b).x;                                 \
    return __v##op##u2(a, b);                                               \
  }

SIMD_MINMAX_PRED(max, >=)
SIMD_MINMAX_PRED(min, <=)

#endif
