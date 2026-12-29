// CPU reference verification for SPH fluid simulation
#ifndef SPH_REFERENCE_H
#define SPH_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

inline bool sph_is_finite(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

inline double sph_W_ref(double dx, double dy, double dz, double h)
{
  double r2 = dx * dx + dy * dy + dz * dz;
  if (r2 >= 4.0 * h * h) return 0.0;
  double r = sqrt(r2);
  double u = r / h;
  double val = (u < 1.0)
               ? (1.0 - 1.5 * u * u + 0.75 * u * u * u)
               : (0.25 * (2.0 - u) * (2.0 - u) * (2.0 - u));
  return val / (M_PI * h * h * h);
}

inline double sph_del_W_ref(double dx, double dy, double dz, double h)
{
  double r2 = dx * dx + dy * dy + dz * dz;
  if (r2 >= 4.0 * h * h) return 0.0;
  double r = sqrt(r2);
  double u = r / h;
  double val = (u < 1.0)
               ? (-1.0 / (h * h) * (3.0 - 2.25 * u))
               : (-0.75 / (h * r) * (2.0 - u) * (2.0 - u));
  return val / (M_PI * h * h * h);
}

inline double sph_boundary_gamma_ref(double dx, double dy, double dz,
                                     double nx, double ny, double nz,
                                     double h, double speed_sound)
{
  double r = sqrt(dx * dx + dy * dy + dz * dz);
  double y = sqrt(dx * dx * nx * nx + dy * dy * ny * ny + dz * dz * nz * nz);
  double x = r - y;
  double u = y / h;
  double xi = (1.0 - x / h) ? (x < h) : 0.0;
  double C = xi * 2.0 * 0.02 * speed_sound * speed_sound / y;
  double val = 0.0;
  if (u > 0.0 && u < 2.0 / 3.0)
    val = 2.0 / 3.0;
  else if (u < 1.0 && u > 2.0 / 3.0)
    val = 2.0 * u - 1.5 * u * u;
  else if (u < 2.0 && u > 1.0)
    val = 0.5 * (2.0 - u) * (2.0 - u);
  return val * C;
}

template <typename FluidParticle, typename BoundaryParticle, typename Param>
inline bool verify(const FluidParticle *gpu_fp,
                   FluidParticle *ref_fp,
                   const BoundaryParticle *bp,
                   const Param *params)
{
  const int nfp = params->number_fluid_particles;
  const int nbp = params->number_boundary_particles;
  const double h = params->smoothing_radius;
  const double h2_4 = 4.0 * h * h;
  const double h2_9 = 9.0 * h * h;
  const double dt = params->time_step;
  const double mass = params->mass_particle;
  const double alpha = params->alpha;
  const double speed_sound = params->speed_sound;
  const double surface_tension = params->surface_tension;
  const double rest_density = params->rest_density;
  const double gam = 7.0;
  const double B = rest_density * speed_sound * speed_sound / gam;
  const double eps_h2 = (h / 10.0) * h * h;

  for (int step = 0; step < params->number_steps; step++) {
    // 1. updatePressures
    for (int i = 0; i < nfp; i++) {
      double px = ref_fp[i].pos.x, py = ref_fp[i].pos.y, pz = ref_fp[i].pos.z;
      double vx = ref_fp[i].v.x,   vy = ref_fp[i].v.y,   vz = ref_fp[i].v.z;
      double density = ref_fp[i].density;
      for (int j = 0; j < nfp; j++) {
        double dx = px - ref_fp[j].pos.x;
        double dy = py - ref_fp[j].pos.y;
        double dz = pz - ref_fp[j].pos.z;
        if (dx * dx + dy * dy + dz * dz >= h2_4) continue;
        double d = mass * sph_del_W_ref(dx, dy, dz, h);
        density += (d * (vx - ref_fp[j].v.x) * dx
                  + d * (vy - ref_fp[j].v.y) * dy
                  + d * (vz - ref_fp[j].v.z) * dz) * dt;
      }
      ref_fp[i].density = density;
      ref_fp[i].pressure = B * (pow(density / rest_density, gam) - 1.0);
    }

    // 2. updateAccelerationsFP + updateAccelerationsBP
    for (int i = 0; i < nfp; i++) {
      double px = ref_fp[i].pos.x, py = ref_fp[i].pos.y, pz = ref_fp[i].pos.z;
      double vx = ref_fp[i].v.x,   vy = ref_fp[i].v.y,   vz = ref_fp[i].v.z;
      double pd = ref_fp[i].density, pp = ref_fp[i].pressure;
      double pp_d2 = pp / (pd * pd);
      double ax = 0.0, ay = 0.0, az = -9.8;

      for (int j = 0; j < nfp; j++) {
        if (i == j) continue;
        double dx = px - ref_fp[j].pos.x;
        double dy = py - ref_fp[j].pos.y;
        double dz = pz - ref_fp[j].pos.z;
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= h2_4) continue;

        double qd = ref_fp[j].density, qp = ref_fp[j].pressure;
        double dw = sph_del_W_ref(dx, dy, dz, h);
        double accel = (pp_d2 + qp / (qd * qd)) * mass * dw;
        ax -= accel * dx;
        ay -= accel * dy;
        az -= accel * dz;

        double vdotr = (vx - ref_fp[j].v.x) * dx
                     + (vy - ref_fp[j].v.y) * dy
                     + (vz - ref_fp[j].v.z) * dz;
        if (vdotr < 0.0) {
          double nu = 2.0 * alpha * h * speed_sound / (pd + qd);
          double stress = nu * vdotr / (r2 + eps_h2);
          double va = mass * stress * dw;
          ax += va * dx;
          ay += va * dy;
          az += va * dz;
        }

        double sa = surface_tension * sph_W_ref(dx, dy, dz, h);
        ax += sa * dx;
        ay += sa * dy;
        az += sa * dz;
      }

      for (int k = 0; k < nbp; k++) {
        double dx = px - bp[k].pos.x;
        double dy = py - bp[k].pos.y;
        double dz = pz - bp[k].pos.z;
        if (dx * dx + dy * dy + dz * dz >= h2_9) continue;
        double bg = sph_boundary_gamma_ref(dx, dy, dz,
                                           bp[k].n.x, bp[k].n.y, bp[k].n.z,
                                           h, speed_sound);
        ax += bg * bp[k].n.x;
        ay += bg * bp[k].n.y;
        az += bg * bp[k].n.z;
      }

      ref_fp[i].a.x = ax;
      ref_fp[i].a.y = ay;
      ref_fp[i].a.z = az;
    }

    // 3. updatePositions
    for (int i = 0; i < nfp; i++) {
      ref_fp[i].v_half.x += dt * ref_fp[i].a.x;
      ref_fp[i].v_half.y += dt * ref_fp[i].a.y;
      ref_fp[i].v_half.z += dt * ref_fp[i].a.z;
      ref_fp[i].v.x = ref_fp[i].v_half.x + ref_fp[i].a.x * (dt / 2.0);
      ref_fp[i].v.y = ref_fp[i].v_half.y + ref_fp[i].a.y * (dt / 2.0);
      ref_fp[i].v.z = ref_fp[i].v_half.z + ref_fp[i].a.z * (dt / 2.0);
      ref_fp[i].pos.x += dt * ref_fp[i].v_half.x;
      ref_fp[i].pos.y += dt * ref_fp[i].v_half.y;
      ref_fp[i].pos.z += dt * ref_fp[i].v_half.z;
    }
  }

  double max_err = 0.0;
  for (int i = 0; i < nfp; i++) {
    const double g[3] = {gpu_fp[i].pos.x, gpu_fp[i].pos.y, gpu_fp[i].pos.z};
    const double r[3] = {ref_fp[i].pos.x, ref_fp[i].pos.y, ref_fp[i].pos.z};
    for (int c = 0; c < 3; c++) {
      if (!sph_is_finite(g[c])) {
        printf("Non-finite position at particle %d\n", i);
        return false;
      }
      double err = fabs(g[c] - r[c]);
      if (err > max_err) max_err = err;
    }
  }

  const double tol = 1e-6;
  printf("Maximum position error: %e (tolerance %e)\n", max_err, tol);
  return max_err <= tol;
}

#endif
