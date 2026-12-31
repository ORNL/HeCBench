#ifndef GJK_MATH_TYPES_H
#define GJK_MATH_TYPES_H

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD __host__ __device__ __forceinline__
#else
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#define HD inline
#endif

#ifdef _OPENMP
#pragma omp declare target
#endif

struct vec2 {
  float d[2];
  HD vec2() : d{0.0f, 0.0f} {}
  HD explicit vec2(float v) : d{v, v} {}
  HD vec2(float x, float y) : d{x, y} {}
  HD float &operator[](int i) { return d[i]; }
  HD const float &operator[](int i) const { return d[i]; }
};

struct vec3 {
  float d[3];
  HD vec3() : d{0.0f, 0.0f, 0.0f} {}
  HD explicit vec3(float v) : d{v, v, v} {}
  HD vec3(float x, float y, float z) : d{x, y, z} {}
  HD float &operator[](int i) { return d[i]; }
  HD const float &operator[](int i) const { return d[i]; }
};

struct vec4 {
  float d[4];
  HD vec4() : d{0.0f, 0.0f, 0.0f, 0.0f} {}
  HD explicit vec4(float v) : d{v, v, v, v} {}
  HD vec4(float x, float y, float z, float w) : d{x, y, z, w} {}
  HD float &operator[](int i) { return d[i]; }
  HD const float &operator[](int i) const { return d[i]; }
};

struct vec2i {
  int d[2];
  HD vec2i() : d{0, 0} {}
  HD vec2i(int x, int y) : d{x, y} {}
  HD int &operator[](int i) { return d[i]; }
  HD const int &operator[](int i) const { return d[i]; }
};

struct vec3i {
  int d[3];
  HD vec3i() : d{0, 0, 0} {}
  HD vec3i(int x, int y, int z) : d{x, y, z} {}
  HD int &operator[](int i) { return d[i]; }
  HD const int &operator[](int i) const { return d[i]; }
};

struct vec4i {
  int d[4];
  HD vec4i() : d{0, 0, 0, 0} {}
  HD vec4i(int x, int y, int z, int w) : d{x, y, z, w} {}
  HD int &operator[](int i) { return d[i]; }
  HD const int &operator[](int i) const { return d[i]; }
};

struct mat33 {
  vec3 r[3];
  HD mat33() : r{vec3(), vec3(), vec3()} {}
  HD mat33(float m00, float m01, float m02,
           float m10, float m11, float m12,
           float m20, float m21, float m22)
      : r{vec3(m00, m01, m02), vec3(m10, m11, m12), vec3(m20, m21, m22)} {}
  HD vec3 &operator[](int row) { return r[row]; }
  HD const vec3 &operator[](int row) const { return r[row]; }
  HD float &operator()(int row, int col) { return r[row][col]; }
  HD const float &operator()(int row, int col) const { return r[row][col]; }
};

struct mat43 {
  vec3 r[4];
  HD mat43() : r{vec3(), vec3(), vec3(), vec3()} {}
  HD vec3 &operator[](int row) { return r[row]; }
  HD const vec3 &operator[](int row) const { return r[row]; }
};

struct mat63 {
  vec3 r[6];
  HD mat63() : r{vec3(), vec3(), vec3(), vec3(), vec3(), vec3()} {}
  HD mat63(float a0, float a1, float a2,
           float b0, float b1, float b2,
           float c0, float c1, float c2,
           float d0, float d1, float d2,
           float e0, float e1, float e2,
           float f0, float f1, float f2)
      : r{vec3(a0, a1, a2), vec3(b0, b1, b2), vec3(c0, c1, c2),
          vec3(d0, d1, d2), vec3(e0, e1, e2), vec3(f0, f1, f2)} {}
  HD vec3 &operator[](int row) { return r[row]; }
  HD const vec3 &operator[](int row) const { return r[row]; }
};

HD vec3 operator+(const vec3 &a, const vec3 &b) {
  return vec3(a[0] + b[0], a[1] + b[1], a[2] + b[2]);
}
HD vec3 operator-(const vec3 &a, const vec3 &b) {
  return vec3(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
HD vec3 operator-(const vec3 &a) {
  return vec3(-a[0], -a[1], -a[2]);
}
HD vec3 operator*(const vec3 &a, float s) {
  return vec3(a[0] * s, a[1] * s, a[2] * s);
}
HD vec3 operator*(float s, const vec3 &a) {
  return vec3(s * a[0], s * a[1], s * a[2]);
}
HD vec3 operator/(const vec3 &a, float s) {
  return vec3(a[0] / s, a[1] / s, a[2] / s);
}
HD vec3 &operator+=(vec3 &a, const vec3 &b) {
  a[0] += b[0]; a[1] += b[1]; a[2] += b[2];
  return a;
}
HD vec3 &operator-=(vec3 &a, const vec3 &b) {
  a[0] -= b[0]; a[1] -= b[1]; a[2] -= b[2];
  return a;
}

HD float dot(const vec3 &a, const vec3 &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

HD vec3 cross(const vec3 &a, const vec3 &b) {
  return vec3(a[1] * b[2] - a[2] * b[1],
              a[2] * b[0] - a[0] * b[2],
              a[0] * b[1] - a[1] * b[0]);
}

HD vec3 cw_mul(const vec3 &a, const vec3 &b) {
  return vec3(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
}

HD float norm_l2(const vec3 &a) {
  return sqrtf(dot(a, a));
}

// Matches Warp's wp.sign: returns -1.0f if x < 0.0f else +1.0f.
HD float wp_sign(float x) {
  return x < 0.0f ? -1.0f : 1.0f;
}

HD vec3 wp_sign(const vec3 &v) {
  return vec3(wp_sign(v[0]), wp_sign(v[1]), wp_sign(v[2]));
}

// Matches Warp's wp.normalize: returns zero vector if length is 0.
HD vec3 wp_normalize(const vec3 &v) {
  float l = sqrtf(dot(v, v));
  return l > 0.0f ? v / l : vec3(0.0f);
}

HD float wp_clamp(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

HD float wp_max(float a, float b) { return a > b ? a : b; }
HD float wp_min(float a, float b) { return a < b ? a : b; }
HD int wp_max(int a, int b) { return a > b ? a : b; }
HD int wp_min(int a, int b) { return a < b ? a : b; }

HD vec3 mat33_mul(const mat33 &m, const vec3 &v) {
  return vec3(m(0, 0) * v[0] + m(0, 1) * v[1] + m(0, 2) * v[2],
              m(1, 0) * v[0] + m(1, 1) * v[1] + m(1, 2) * v[2],
              m(2, 0) * v[0] + m(2, 1) * v[1] + m(2, 2) * v[2]);
}

HD vec3 mat33_tmul(const mat33 &m, const vec3 &v) {
  return vec3(m(0, 0) * v[0] + m(1, 0) * v[1] + m(2, 0) * v[2],
              m(0, 1) * v[0] + m(1, 1) * v[1] + m(2, 1) * v[2],
              m(0, 2) * v[0] + m(1, 2) * v[1] + m(2, 2) * v[2]);
}

#ifdef _OPENMP
#pragma omp end declare target
#endif

#endif // GJK_MATH_TYPES_H
