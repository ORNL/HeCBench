// Host reference for the SIMD intrinsics, shared by all versions of the
// benchmark. It is written in standard C++ on individual lanes, without any
// SIMD-within-a-word technique, so that it is independent of the device code.
//
// The lists below pair every intrinsic with its reference. They are used for
// checking the result of the benchmark kernel, and by check.h for checking the
// intrinsics one by one.

#ifndef REFERENCE_H
#define REFERENCE_H

#include <stdio.h>
#include <limits>
#include <vector>

namespace reference {

typedef signed char    s8;
typedef unsigned char  u8;
typedef short          s16;
typedef unsigned short u16;

// ---------------------------------------------------------------------------
// Operations on one lane, or on a 32-bit integer. Lanes are widened to int.
// ---------------------------------------------------------------------------

template <typename T>
int sat(int x)
{
  const int lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
  return x < lo ? lo : (x > hi ? hi : x);
}

inline int abs1(int x, int) { return x < 0 ? -x : x; }
inline int neg1(int x, int) { return -x; }
inline int add(int x, int y) { return x + y; }
inline int sub(int x, int y) { return x - y; }
inline int absdiff(int x, int y) { return x > y ? x - y : y - x; }
inline int hadd(int x, int y) { return (x + y) / 2; } // unsigned lanes only

template <typename T> int abs1_sat(int x, int) { return sat<T>(x < 0 ? -x : x); }
template <typename T> int neg1_sat(int x, int) { return sat<T>(-x); }
template <typename T> int add_sat(int x, int y) { return sat<T>(x + y); }
template <typename T> int sub_sat(int x, int y) { return sat<T>(x - y); }

// average, with halves rounded away from zero
inline int avg(int x, int y)
{
  const int s = x + y;
  return (s >= 0 ? s + 1 : s - 1) / 2;
}

template <typename T> T max(T x, T y) { return x > y ? x : y; }
template <typename T> T min(T x, T y) { return x < y ? x : y; }
inline int relu(int x) { return x > 0 ? x : 0; }
inline int relu1(int x, int) { return relu(x); }

inline bool eq(int x, int y) { return x == y; }
inline bool ne(int x, int y) { return x != y; }
inline bool ge(int x, int y) { return x >= y; }
inline bool gt(int x, int y) { return x > y; }
inline bool le(int x, int y) { return x <= y; }
inline bool lt(int x, int y) { return x < y; }

// ---------------------------------------------------------------------------
// Application to all lanes of type T
// ---------------------------------------------------------------------------

template <typename T>
int lane(unsigned int a, int i)
{
  const int width = 8 * sizeof(T);
  return (T)((a >> (i * width)) & ((1u << width) - 1));
}

// results are truncated to the lane width
template <typename T, typename F>
unsigned int map(unsigned int a, unsigned int b, F f)
{
  const int width = 8 * sizeof(T);
  unsigned int r = 0;
  for (int i = 0; i < 32 / width; i++)
    r |= ((unsigned int)f(lane<T>(a, i), lane<T>(b, i)) & ((1u << width) - 1)) << (i * width);
  return r;
}

template <typename T, typename F>
unsigned int sum(unsigned int a, unsigned int b, F f)
{
  unsigned int r = 0;
  for (int i = 0; i < 4 / (int)sizeof(T); i++)
    r += f(lane<T>(a, i), lane<T>(b, i));
  return r;
}

// all bits of a lane are set if the comparison is true
template <typename T, typename F>
unsigned int cmp(unsigned int a, unsigned int b, F f)
{
  return map<T>(a, b, [f](int x, int y) { return f(x, y) ? -1 : 0; });
}

// a lane is one if the comparison is true
template <typename T, typename F>
unsigned int set(unsigned int a, unsigned int b, F f)
{
  return map<T>(a, b, [f](int x, int y) { return f(x, y) ? 1 : 0; });
}

// one bit per halfword: bit 1 for the high part and bit 0 for the low part
template <typename T, typename F>
unsigned int bits(unsigned int a, unsigned int b, F f)
{
  return (f(lane<T>(a, 1), lane<T>(b, 1)) ? 2 : 0) |
         (f(lane<T>(a, 0), lane<T>(b, 0)) ? 1 : 0);
}

// ---------------------------------------------------------------------------
// X(intrinsic, arguments, reference)
// ---------------------------------------------------------------------------

// W is the number of lanes; S and U are the signed and unsigned lane types
#define SIMD_LANE_INTRINSICS(X, W, S, U)                \
  X(__vabs##W,      (a),    map<S>(a, b, abs1))         \
  X(__vabsss##W,    (a),    map<S>(a, b, abs1_sat<S>))  \
  X(__vneg##W,      (a),    map<S>(a, b, neg1))         \
  X(__vnegss##W,    (a),    map<S>(a, b, neg1_sat<S>))  \
  X(__vadd##W,      (a, b), map<U>(a, b, add))          \
  X(__vaddss##W,    (a, b), map<S>(a, b, add_sat<S>))   \
  X(__vaddus##W,    (a, b), map<U>(a, b, add_sat<U>))   \
  X(__vsub##W,      (a, b), map<U>(a, b, sub))          \
  X(__vsubss##W,    (a, b), map<S>(a, b, sub_sat<S>))   \
  X(__vsubus##W,    (a, b), map<U>(a, b, sub_sat<U>))   \
  X(__vabsdiffs##W, (a, b), map<S>(a, b, absdiff))      \
  X(__vabsdiffu##W, (a, b), map<U>(a, b, absdiff))      \
  X(__vsads##W,     (a, b), sum<S>(a, b, absdiff))      \
  X(__vsadu##W,     (a, b), sum<U>(a, b, absdiff))      \
  X(__vavgs##W,     (a, b), map<S>(a, b, avg))          \
  X(__vavgu##W,     (a, b), map<U>(a, b, avg))          \
  X(__vhaddu##W,    (a, b), map<U>(a, b, hadd))         \
  X(__vmaxs##W,     (a, b), map<S>(a, b, max<int>))     \
  X(__vmaxu##W,     (a, b), map<U>(a, b, max<int>))     \
  X(__vmins##W,     (a, b), map<S>(a, b, min<int>))     \
  X(__vminu##W,     (a, b), map<U>(a, b, min<int>))     \
  X(__vcmpeq##W,    (a, b), cmp<U>(a, b, eq))           \
  X(__vcmpne##W,    (a, b), cmp<U>(a, b, ne))           \
  X(__vcmpges##W,   (a, b), cmp<S>(a, b, ge))           \
  X(__vcmpgeu##W,   (a, b), cmp<U>(a, b, ge))           \
  X(__vcmpgts##W,   (a, b), cmp<S>(a, b, gt))           \
  X(__vcmpgtu##W,   (a, b), cmp<U>(a, b, gt))           \
  X(__vcmples##W,   (a, b), cmp<S>(a, b, le))           \
  X(__vcmpleu##W,   (a, b), cmp<U>(a, b, le))           \
  X(__vcmplts##W,   (a, b), cmp<S>(a, b, lt))           \
  X(__vcmpltu##W,   (a, b), cmp<U>(a, b, lt))           \
  X(__vseteq##W,    (a, b), set<U>(a, b, eq))           \
  X(__vsetne##W,    (a, b), set<U>(a, b, ne))           \
  X(__vsetges##W,   (a, b), set<S>(a, b, ge))           \
  X(__vsetgeu##W,   (a, b), set<U>(a, b, ge))           \
  X(__vsetgts##W,   (a, b), set<S>(a, b, gt))           \
  X(__vsetgtu##W,   (a, b), set<U>(a, b, gt))           \
  X(__vsetles##W,   (a, b), set<S>(a, b, le))           \
  X(__vsetleu##W,   (a, b), set<U>(a, b, le))           \
  X(__vsetlts##W,   (a, b), set<S>(a, b, lt))           \
  X(__vsetltu##W,   (a, b), set<U>(a, b, lt))

// M is max or min
#define SIMD_SELECT_INTRINSICS(X, M)                                                                    \
  X(__viadd##M##_s32,        (a, b, c), M<int>((int)(a + b), (int)c))                                   \
  X(__viadd##M##_s32_relu,   (a, b, c), relu(M<int>((int)(a + b), (int)c)))                             \
  X(__viadd##M##_u32,        (a, b, c), M<unsigned int>(a + b, c))                                      \
  X(__viadd##M##_s16x2,      (a, b, c), map<s16>(map<u16>(a, b, add), c, M<int>))                       \
  X(__viadd##M##_s16x2_relu, (a, b, c), map<s16>(map<s16>(map<u16>(a, b, add), c, M<int>), 0, relu1))   \
  X(__viadd##M##_u16x2,      (a, b, c), map<u16>(map<u16>(a, b, add), c, M<int>))                       \
  X(__vi##M##3_s32,          (a, b, c), M<int>(M<int>((int)a, (int)b), (int)c))                         \
  X(__vi##M##3_s32_relu,     (a, b, c), relu(M<int>(M<int>((int)a, (int)b), (int)c)))                   \
  X(__vi##M##3_u32,          (a, b, c), M<unsigned int>(M<unsigned int>(a, b), c))                      \
  X(__vi##M##3_s16x2,        (a, b, c), map<s16>(map<s16>(a, b, M<int>), c, M<int>))                    \
  X(__vi##M##3_s16x2_relu,   (a, b, c), map<s16>(map<s16>(map<s16>(a, b, M<int>), c, M<int>), 0, relu1)) \
  X(__vi##M##3_u16x2,        (a, b, c), map<u16>(map<u16>(a, b, M<int>), c, M<int>))                    \
  X(__vi##M##_s32_relu,      (a, b),    relu(M<int>((int)a, (int)b)))                                   \
  X(__vi##M##_s16x2_relu,    (a, b),    map<s16>(map<s16>(a, b, M<int>), 0, relu1))                     \
  X(__vib##M##_s32,          (a, b, &pred),              M<int>((int)a, (int)b))                        \
  X(__vib##M##_u32,          (a, b, &pred),              M<unsigned int>(a, b))                         \
  X(__vib##M##_s16x2,        (a, b, &pred_hi, &pred_lo), map<s16>(a, b, M<int>))                        \
  X(__vib##M##_u16x2,        (a, b, &pred_hi, &pred_lo), map<u16>(a, b, M<int>))

// All intrinsics called by the benchmark kernel
#define SIMD_INTRINSICS(X)                                 \
  SIMD_LANE_INTRINSICS(X, 2, s16, u16)                     \
  SIMD_LANE_INTRINSICS(X, 4, s8, u8)                       \
  SIMD_SELECT_INTRINSICS(X, max)                           \
  SIMD_SELECT_INTRINSICS(X, min)

// Predicates returned by __vibmax and __vibmin, as (pred_hi << 1) | pred_lo or
// as pred. The benchmark kernel does not use them.
#define SIMD_PREDICATES(X)                                                        \
  X(__vibmax_s32,   (a, b, &pred),              (unsigned int)((int)a >= (int)b)) \
  X(__vibmax_u32,   (a, b, &pred),              (unsigned int)(a >= b))           \
  X(__vibmax_s16x2, (a, b, &pred_hi, &pred_lo), bits<s16>(a, b, ge))              \
  X(__vibmax_u16x2, (a, b, &pred_hi, &pred_lo), bits<u16>(a, b, ge))              \
  X(__vibmin_s32,   (a, b, &pred),              (unsigned int)((int)a <= (int)b)) \
  X(__vibmin_u32,   (a, b, &pred),              (unsigned int)(a <= b))           \
  X(__vibmin_s16x2, (a, b, &pred_hi, &pred_lo), bits<s16>(a, b, le))              \
  X(__vibmin_u16x2, (a, b, &pred_hi, &pred_lo), bits<u16>(a, b, le))

#define SIMD_COUNT(name, args, ref) + 1
const int num_checks = 0 SIMD_INTRINSICS(SIMD_COUNT) SIMD_PREDICATES(SIMD_COUNT);
#undef SIMD_COUNT

// ---------------------------------------------------------------------------
// Check of the benchmark kernel
// ---------------------------------------------------------------------------

// Expected kernel result: exclusive or of the results of all intrinsics
inline unsigned int simd_intrinsics(unsigned int a, unsigned int b, unsigned int c)
{
  unsigned int r = 0;
#define SIMD_XOR(name, args, ref) r ^= (unsigned int)(ref);
  SIMD_INTRINSICS(SIMD_XOR)
#undef SIMD_XOR
  return r;
}

// Compare every element of the device output with the reference.
// Returns the number of mismatches and prints the first few.
inline int verify(const int n, const unsigned int *input, const unsigned int *output)
{
  int errors = 0;
  for (int i = 0; i < n; i++) {
    const unsigned int a = input[i];
    const unsigned int b = a + ((i % 2) ? 1 : -1);
    const unsigned int c = a ^ b;
    const unsigned int expected = simd_intrinsics(a, b, c);
    if (output[i] != expected) {
      if (errors < 5)
        printf("Mismatch at %d: input %08x, device %08x, host %08x\n",
               i, a, output[i], expected);
      errors++;
    }
  }
  return errors;
}

// ---------------------------------------------------------------------------
// Check of the individual intrinsics
// ---------------------------------------------------------------------------

// Operands a, b and c, stored one after the other: a mix of random words, words
// of boundary bytes, and boundary words. One in eight pairs has a equal to b.
inline std::vector<unsigned int> check_inputs(const int n)
{
  static const unsigned char byte[] = {0, 1, 2, 0x7e, 0x7f, 0x80, 0x81, 0xfe, 0xff};
  static const unsigned int word[] = {
    0, 1, 0x7fffffff, 0x80000000, 0x80000001, 0xffffffff,
    0x7fff7fff, 0x80008000, 0x00010001, 0x7f7f7f7f, 0x80808080, 0x01010101};

  unsigned long long state = 88172645463325252ull; // xorshift64
  auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (unsigned int)(state >> 16);
  };
  auto operand = [&]() {
    const unsigned int kind = next() % 4;
    if (kind == 0) return word[next() % 12];
    if (kind == 1) return next();
    unsigned int r = 0;
    for (int i = 0; i < 4; i++) r = (r << 8) | byte[next() % 9];
    return r;
  };

  std::vector<unsigned int> v(3 * (size_t)n);
  for (int i = 0; i < n; i++) {
    v[i] = operand();
    v[n + i] = (next() % 8) ? operand() : v[i];
    v[2 * n + i] = operand();
  }
  return v;
}

// Compare the results of each intrinsic, stored one after the other in the order
// of the lists. Returns the number of wrong intrinsics and predicates.
inline int verify_each(const int n, const unsigned int *input, const unsigned int *output)
{
  int wrong = 0;
  auto check = [&](const char *name, const char *kind, auto ref) {
    int errors = 0, first = 0;
    for (int i = 0; i < n; i++)
      if (output[i] != ref(input[i], input[n + i], input[2 * n + i]) && errors++ == 0) first = i;
    if (errors) {
      const unsigned int a = input[first], b = input[n + first], c = input[2 * n + first];
      printf("%s%s: %d of %d wrong, e.g. a=%08x b=%08x c=%08x: device %08x, host %08x\n",
             name, kind, errors, n, a, b, c, output[first], ref(a, b, c));
      wrong++;
    }
    output += n;
  };
#define SIMD_VERIFY(kind, name, ref)                                      \
  check(#name, kind, [](unsigned int a, unsigned int b, unsigned int c) { \
    (void)a; (void)b; (void)c;                                            \
    return (unsigned int)(ref);                                           \
  });
#define SIMD_VERIFY_RESULT(name, args, ref) SIMD_VERIFY("", name, ref)
#define SIMD_VERIFY_PREDICATE(name, args, ref) SIMD_VERIFY(" (predicate)", name, ref)
  SIMD_INTRINSICS(SIMD_VERIFY_RESULT)
  SIMD_PREDICATES(SIMD_VERIFY_PREDICATE)
#undef SIMD_VERIFY_PREDICATE
#undef SIMD_VERIFY_RESULT
#undef SIMD_VERIFY
  return wrong;
}

} // namespace reference

#endif
