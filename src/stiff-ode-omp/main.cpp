// Isothermal constant-density backward Euler for the detailed n-heptane size
// (560 species, 2500 reactions), OpenMP target offload. Same program as
// stiff-ode-hip.
//
// Each step is a real stiff solve: analytic Jacobian, modified Newton, and a
// dense 560x560 LU with partial pivoting. One zone is one team. Temperature is
// fixed per zone, so kf, k0, and Kc are computed once.
//
// The kernel (full) runs split assembly, a sub-panel LU through a team-shared
// tile, and a blocked substitution. Its shape (team size, panel width, and
// tile width) is fixed (kBlock, kPanel, kSub) on every device. The driver
// checks one launch against the host reference, which integrates the canonical zones
// over OpenMP threads on the host, and returns before the timed launches if
// that check fails. The default zone count is kDefaultZones (workload.h), the
// same in every port; one zone is one team.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "kinetics.h"
#include "../stiff-ode-cuda/workload.h"
#include "../stiff-ode-cuda/reference.h"

constexpr double kRelTol = 1e-12;
constexpr double kJacTol = 1e-4;

// Prints the accepted arguments.
void usage(const char* argv0) {
  fprintf(stderr,
          "usage: %s [--zones N] [--iters N] [--steps N] [--warmup N] [--dt SEC]\n",
          argv0);
}

// Device buffers, the arguments of the HIP solver_kernel launch.
struct DeviceArgs {
  Tables tab;
  const int* row_off;
  const int* row_reac;
  const double* T;
  double* C;
  double* C0;
  double* w;
  double* rhs;
  double* J;
  double* kf;
  double* k0;
  double* logKc;
  int* status;
  int* niters;
  double* part;
  int* diag;
  int zones;
};

#pragma omp declare target
// The read-only tables, copied to the device once before the launches. The
// kernel never writes these globals, so the compiler can load the pointers
// into scalar registers instead of carrying them per lane. nvc++ builds
// read the tables from DeviceArgs.
#if !defined(__NVCOMPILER)
#define STIFF_ODE_TABLE_GLOBALS 1
Tables g_tab;
const int* g_row_off;
const int* g_row_reac;
#endif

// Every thread of a team's parallel region: the zones of that team, with the
// team-shared tile, pivot partials, interchanges, and scalars. diag[0..1]
// records the team size and team count.
inline void team_zones(const DeviceArgs& args, int steps, double dt, double* tile, double* srel,
                       int* sfail, double* piv_v, int* piv_i, int* perm) {
  DeviceArgs a = args;
#ifdef STIFF_ODE_TABLE_GLOBALS
  a.tab = g_tab;
  a.row_off = g_row_off;
  a.row_reac = g_row_reac;
#endif
  const int nteams = omp_get_num_teams();
  const int team = omp_get_team_num();
  TeamCtx ctx;
  ctx.tid = omp_get_thread_num();
  ctx.bdim = omp_get_num_threads();
  ctx.tile = tile;
  ctx.srel = srel;
  ctx.sfail = sfail;
  ctx.piv_v = piv_v;
  ctx.piv_i = piv_i;
  ctx.perm = perm;
  if (team == 0 && ctx.tid == 0) {
    a.diag[0] = ctx.bdim;
    a.diag[1] = nteams;
  }
  // The assembly loop needs one complete row group. Do not enter the
  // solver with uninitialized shared state if the runtime supplies fewer.
  if (ctx.bdim < kRowGroup) {
    if (ctx.tid == 0)
      for (int zone = team; zone < a.zones; zone += nteams)
        a.status[zone] = 1;
    return;
  }
  for (int zone = team; zone < a.zones; zone += nteams) {
    ctx.zone = zone;
    solver_kernel(a.tab, a.row_off, a.row_reac, a.T, a.C, a.C0, a.w, a.rhs, a.J, a.kf, a.k0,
                  a.logKc, steps, dt, a.status, a.niters, a.part, ctx);
#pragma omp barrier
  }
}
#pragma omp end declare target

// One team per zone. The team-shared arrays are declared in the teams region,
// outside the parallel region (OpenMP 4.5 form), so every thread of the team's
// parallel region shares them. This is the only form used: OpenMP 6.0 does not
// permit omp_pteam_mem_alloc on a variable with static storage duration (GCC
// rejects it), and it is not portable to icpx (static copies per thread) or to
// nvc++ (no allocate directive). The teams region code makes clang launch the
// kernel in generic mode; the kernel takes any team of at least one row group
// (kRowGroup threads).
void launch_solver(const DeviceArgs& a, int steps, double dt) {
  constexpr int kTileWords = kTileBytes<kSub> / 8;
  const int zones = a.zones;
  const DeviceArgs args = a;
#pragma omp target teams num_teams(zones) thread_limit(kBlock) firstprivate(args)
  {
    double team_tile[kTileWords];
    double team_srel;
    int team_sfail;
    double team_piv_v[kScanLanes];
    int team_piv_i[kScanLanes];
    int team_perm[NS];
#pragma omp parallel num_threads(kBlock)
    team_zones(args, steps, dt, team_tile, &team_srel, &team_sfail, team_piv_v, team_piv_i,
               team_perm);
  }
}

// Verifies one launch against the host reference, then times the kernel.
int run(int zones, int iters, int steps, int warmup, double dt_user) {
  if (zones <= 0) zones = kDefaultZones;
  SynthMech synth;
  build_synthetic(synth);
  Tables tab{};
  tab.rtype = synth.rtype.data();
  tab.reversible = synth.reversible.data();
  tab.nreact = synth.nreact.data();
  tab.nprod = synth.nprod.data();
  tab.r_idx = synth.r_idx.data();
  tab.r_nu = synth.r_nu.data();
  tab.p_idx = synth.p_idx.data();
  tab.p_nu = synth.p_nu.data();
  tab.eff_off = synth.eff_off.data();
  tab.eff_len = synth.eff_len.data();
  tab.eff_sp = synth.eff_sp.data();
  tab.eff_eps = synth.eff_eps.data();
  tab.troe = synth.troe.data();
  tab.A_high = synth.A_high.data();
  tab.B_high = synth.B_high.data();
  tab.Ea_high = synth.Ea_high.data();
  tab.A_low = synth.A_low.data();
  tab.B_low = synth.B_low.data();
  tab.Ea_low = synth.Ea_low.data();
  tab.nasa_lo = synth.nasa_lo.data();
  tab.nasa_hi = synth.nasa_hi.data();
  tab.tmid = synth.tmid.data();
  const int* comp = synth.comp.data();
  const SynthIds id = synth.ids;

  std::vector<int> row_off(NS + 1, 0);
  std::vector<int> row_reac;
  int max_row = 0;
  {
    std::vector<std::vector<int>> tmp(NS);
    for (int r = 0; r < NR; ++r) {
      for (int s = 0; s < NS; ++s) {
        if (net_nu(tab, r, s) != 0) tmp[s].push_back(r);
      }
    }
    for (int s = 0; s < NS; ++s) {
      row_off[s + 1] = row_off[s] + (int)tmp[s].size();
      max_row = std::max(max_row, (int)tmp[s].size());
      row_reac.insert(row_reac.end(), tmp[s].begin(), tmp[s].end());
    }
  }

  printf("device: OpenMP device %d\n", omp_get_default_device());
  printf("species: %d  reactions: %d  csr: %d  max_row: %d\n", NS, NR, (int)row_reac.size(),
         max_row);
  printf("block: %d  panel: %d  sub: %d  team_mem: %d\n", kBlock, kPanel, kSub,
         kTileBytes<kSub>);
  printf("zones: %d  iters: %d  steps: %d  warmup: %d  newton_max: %d\n", zones, iters, steps,
         warmup, kNewtonMax);

  const int ncanon = kCanonZones;
  std::vector<double> Ccan((size_t)ncanon * NS);
  std::vector<double> Tcan(ncanon);
  for (int z = 0; z < ncanon; ++z)
    init_zone<NS>(z, Tcan[z], Ccan.data() + (size_t)z * NS, id.ch4, id.o2, id.n2, id.h, id.o,
                  id.oh, id.h2);

  std::vector<double> kf(NR), k0(NR), logKc(NR), w(NS), rhs(NS), J(NS * NS), Cwork(NS), C0(NS);
  std::vector<int> perm(NS);
  double lam = 0.0;
  int ilam = 0;
  double elem_w = 0.0;
  double jac_err = 0.0;
  for (int z = 0; z < ncanon; ++z) {
    prepare_all<NR>(tab, Tcan[z], kf.data(), k0.data(), logKc.data());
    assemble_all<NS>(tab, Ccan.data() + (size_t)z * NS, kf.data(), k0.data(), logKc.data(), Tcan[z],
                     row_off.data(), row_reac.data(), J.data(), w.data());
    double ez = element_residual<NS, NE>(w.data(), comp);
    if (z == 0 || ez > elem_w) elem_w = ez;
    for (int i = 0; i < NS; ++i) {
      double diag = -J[(size_t)i * NS + i];
      if (diag > lam) {
        lam = diag;
        ilam = z;
      }
    }
  }
  prepare_all<NR>(tab, Tcan[0], kf.data(), k0.data(), logKc.data());
  assemble_all<NS>(tab, Ccan.data(), kf.data(), k0.data(), logKc.data(), Tcan[0], row_off.data(),
                   row_reac.data(), J.data(), w.data());
  jac_err = jacobian_fd_error<NS, NR>(tab, Ccan.data(), kf.data(), k0.data(), logKc.data(), Tcan[0],
                                      row_off.data(), row_reac.data(), J.data());
  bool kinetics_ok = elem_w < 1e-9 && jac_err < kJacTol && std::isfinite(jac_err);
  printf("element_w: %.3e  jac_fd: %.3e  %s\n", elem_w, jac_err, kinetics_ok ? "ok" : "FAIL");
  if (!kinetics_ok) return EXIT_FAILURE;

  if (!(lam > 0.0)) {
    fprintf(stderr, "Jacobian diagonal is not stiff\n");
    return EXIT_FAILURE;
  }
  double dt = dt_user > 0.0 ? dt_user : 5.0 / lam;
  double dt_cfl = 5.0 / lam;
  // One host backward-Euler step of canonical zone z.
  auto try_step = [&](int z, double step_dt) {
    prepare_all<NR>(tab, Tcan[z], kf.data(), k0.data(), logKc.data());
    for (int i = 0; i < NS; ++i) Cwork[i] = Ccan[(size_t)z * NS + i];
    return host_step<NS, NR>(tab, Cwork.data(), Cwork.data(), C0.data(), w.data(), J.data(),
                             rhs.data(), perm.data(), kf.data(), k0.data(), logKc.data(), Tcan[z],
                             step_dt, row_off.data(), row_reac.data());
  };
  StepResult probe = try_step(ilam, dt);
  if (dt_user <= 0.0) {
    int shrinks = 0;
    while (probe.code != 0 && shrinks < 12) {
      dt *= 0.5;
      ++shrinks;
      probe = try_step(ilam, dt);
    }
  }
  double explicit_min = 1e300;
  double explicit_amp = 1.0;
  int istiff = 0;
  {
    prepare_all<NR>(tab, Tcan[ilam], kf.data(), k0.data(), logKc.data());
    assemble_all<NS>(tab, Ccan.data() + (size_t)ilam * NS, kf.data(), k0.data(), logKc.data(),
                     Tcan[ilam], row_off.data(), row_reac.data(), J.data(), w.data());
    for (int i = 0; i < NS; ++i) {
      explicit_min = std::min(explicit_min, Ccan[(size_t)ilam * NS + i] + dt * w[i]);
      if (-J[(size_t)i * NS + i] >= lam * (1.0 - 1e-12)) istiff = i;
    }
    explicit_amp = 1.0 + dt_cfl * J[(size_t)istiff * NS + istiff];
  }
  // One Euler step from partial equilibrium can stay non-negative. Doubling the
  // stiffest species and marching explicit Euler makes the CFL>1 mode go negative.
  double explicit_march = 0.0;
  {
    std::vector<double> Ce(Ccan.begin() + (size_t)ilam * NS, Ccan.begin() + (size_t)(ilam + 1) * NS);
    Ce[istiff] *= 2.0;
    prepare_all<NR>(tab, Tcan[ilam], kf.data(), k0.data(), logKc.data());
    for (int s = 0; s < 8; ++s) {
      assemble_all<NS>(tab, Ce.data(), kf.data(), k0.data(), logKc.data(), Tcan[ilam],
                       row_off.data(), row_reac.data(), J.data(), w.data());
      for (int i = 0; i < NS; ++i) {
        Ce[i] += dt_cfl * w[i];
        explicit_march = std::min(explicit_march, Ce[i]);
      }
      if (explicit_march < 0.0) break;
    }
  }
  printf("stiffness: %.6e  dt: %.6e  cfl: %.3f  newton_probe: %d iters %d rel %.3e\n", lam, dt,
         lam * dt, probe.code, probe.iters, probe.rel);
  printf("explicit_min: %.6e  explicit_amp: %.3f  explicit_march: %.6e\n", explicit_min,
         explicit_amp, explicit_march);
  if (probe.code != 0) {
    fprintf(stderr, "backward Euler did not converge during the dt search\n");
    return EXIT_FAILURE;
  }
  if (!(explicit_amp < 0.0) || !(explicit_march < 0.0)) {
    fprintf(stderr, "explicit Euler at CFL 5 did not show the stiff mode\n");
    return EXIT_FAILURE;
  }

  std::vector<double> state0((size_t)zones * NS);
  std::vector<double> temps(zones);
  for (int z = 0; z < zones; ++z)
    init_zone<NS>(z, temps[z], state0.data() + (size_t)z * NS, id.ch4, id.o2, id.n2, id.h, id.o,
                  id.oh, id.h2);

  const int dev = omp_get_default_device();
  const int host = omp_get_initial_device();
  std::vector<void*> allocs;
  bool alloc_ok = true;
  // Allocates n elements on the device.
  auto alloc = [&](auto*& p, size_t n) {
    p = (std::remove_reference_t<decltype(p)>)omp_target_alloc(sizeof(*p) * n, dev);
    if (!p) {
      fprintf(stderr, "omp_target_alloc of %zu bytes failed\n", sizeof(*p) * n);
      alloc_ok = false;
    } else {
      allocs.push_back(p);
    }
  };
  // Copies bytes from the host to the device.
  auto h2d = [&](void* d, const void* src, size_t bytes) {
    if (d && omp_target_memcpy(d, src, bytes, 0, 0, dev, host) != 0) {
      fprintf(stderr, "omp_target_memcpy to device failed\n");
      std::exit(EXIT_FAILURE);
    }
  };
  // Copies bytes from the device to the host.
  auto d2h = [&](void* dst, const void* d, size_t bytes) {
    if (omp_target_memcpy(dst, d, bytes, 0, 0, host, dev) != 0) {
      fprintf(stderr, "omp_target_memcpy to host failed\n");
      std::exit(EXIT_FAILURE);
    }
  };
  // Copies n ints to the device.
  auto copy_i = [&](const int* src, size_t n) {
    int* d;
    alloc(d, n);
    h2d(d, src, sizeof(int) * n);
    return d;
  };
  // Copies n doubles to the device.
  auto copy_d = [&](const double* src, size_t n) {
    double* d;
    alloc(d, n);
    h2d(d, src, sizeof(double) * n);
    return d;
  };

  Tables dtab{};
  dtab.rtype = copy_i(tab.rtype, NR);
  dtab.reversible = copy_i(tab.reversible, NR);
  dtab.nreact = copy_i(tab.nreact, NR);
  dtab.nprod = copy_i(tab.nprod, NR);
  dtab.r_idx = copy_i(tab.r_idx, NR * 3);
  dtab.r_nu = copy_i(tab.r_nu, NR * 3);
  dtab.p_idx = copy_i(tab.p_idx, NR * 3);
  dtab.p_nu = copy_i(tab.p_nu, NR * 3);
  dtab.eff_off = copy_i(tab.eff_off, NR);
  dtab.eff_len = copy_i(tab.eff_len, NR);
  dtab.eff_sp = copy_i(tab.eff_sp, N_EFF);
  dtab.eff_eps = copy_d(tab.eff_eps, N_EFF);
  dtab.troe = copy_d(tab.troe, NR * 4);
  dtab.A_high = copy_d(tab.A_high, NR);
  dtab.B_high = copy_d(tab.B_high, NR);
  dtab.Ea_high = copy_d(tab.Ea_high, NR);
  dtab.A_low = copy_d(tab.A_low, NR);
  dtab.B_low = copy_d(tab.B_low, NR);
  dtab.Ea_low = copy_d(tab.Ea_low, NR);
  dtab.nasa_lo = copy_d(tab.nasa_lo, NS * 7);
  dtab.nasa_hi = copy_d(tab.nasa_hi, NS * 7);
  dtab.tmid = copy_d(tab.tmid, NS);

  int* d_row_off = copy_i(row_off.data(), NS + 1);
  int* d_row_reac = copy_i(row_reac.data(), row_reac.size());
  double* d_T = copy_d(temps.data(), zones);
  double *d_C, *d_C0, *d_w, *d_rhs, *d_J, *d_kf, *d_k0, *d_logKc, *d_part;
  int *d_status, *d_niters;
  alloc(d_C, state0.size());
  alloc(d_C0, state0.size());
  alloc(d_w, state0.size());
  alloc(d_rhs, state0.size());
  alloc(d_J, state0.size() * NS);
  alloc(d_kf, (size_t)zones * NR);
  alloc(d_k0, (size_t)zones * NR);
  alloc(d_logKc, (size_t)zones * NR);
  alloc(d_status, zones);
  alloc(d_niters, zones);
  alloc(d_part, (size_t)zones * kRxTerms * NR);
  int* d_diag;
  alloc(d_diag, 2);

  // Frees the device buffers.
  auto cleanup = [&]() {
    for (void* p : allocs) omp_target_free(p, dev);
  };
  if (!alloc_ok) {
    cleanup();
    return EXIT_FAILURE;
  }

  DeviceArgs args{dtab,     d_row_off, d_row_reac, d_T,      d_C,    d_C0,   d_w,
                  d_rhs,    d_J,       d_kf,       d_k0,     d_logKc, d_status,
                  d_niters, d_part,    d_diag,     zones};
#ifdef STIFF_ODE_TABLE_GLOBALS
  g_tab = dtab;
  g_row_off = d_row_off;
  g_row_reac = d_row_reac;
#pragma omp target update to(g_tab, g_row_off, g_row_reac) device(dev)
#endif
  // Launches one solver kernel.
  auto launch = [&]() { launch_solver(args, steps, dt); };

  struct Outcome {
    double seconds = 0;  // per timed launch
    int newton_bad = 0;
    int max_iters = 0;
    bool launched = true;
    std::vector<double> states;
  };

  const std::vector<int> zeros(zones, 0);
  // Untimed launches, then timed ones, all continuing from state0. The timed
  // interval is host wall time through the launches, which return after the
  // kernel. states holds the result after every launch has run. OpenMP may
  // field fewer threads than num_threads asks for. The kernel strides by the
  // team size, so any team of at least one row group gives the same answer.
  // Fewer teams only stride the zones.
  auto exec = [&](int untimed, int timed) {
    Outcome o;
    const int blk = kBlock;
    h2d(d_C, state0.data(), sizeof(double) * state0.size());
    h2d(d_status, zeros.data(), sizeof(int) * (size_t)zones);
    h2d(d_niters, zeros.data(), sizeof(int) * (size_t)zones);
    int diag0[2] = {-1, -1};
    h2d(d_diag, diag0, sizeof(diag0));
    for (int i = 0; i < untimed; ++i) launch();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < timed; ++i) launch();
    const auto t1 = std::chrono::steady_clock::now();
    o.seconds = std::chrono::duration<double>(t1 - t0).count() / timed;
    int diag[2] = {0, 0};
    d2h(diag, d_diag, sizeof(diag));
    if (diag[0] != blk)
      printf("compiler_limit: requested %d threads, OpenMP launched %d\n", blk, diag[0]);
    if (diag[1] != zones)
      printf("compiler_limit: requested %d teams, OpenMP launched %d (zones strided across teams)\n",
             zones, diag[1]);
    o.launched = diag[0] >= kRowGroup && diag[1] >= 1;
    std::vector<int> st(zones, 0), ni(zones, 0);
    d2h(st.data(), d_status, sizeof(int) * (size_t)zones);
    d2h(ni.data(), d_niters, sizeof(int) * (size_t)zones);
    for (int z = 0; z < zones; ++z) {
      if (st[z] != 0) ++o.newton_bad;
      o.max_iters = std::max(o.max_iters, ni[z]);
    }
    o.states.resize(state0.size());
    d2h(o.states.data(), d_C, sizeof(double) * state0.size());
    if (o.newton_bad) printf("newton_fail full zones %d\n", o.newton_bad);
    return o;
  };

  // One launch from state0, checked against the host reference before warmup
  // and timing. The host reference runs after that check and finishes before
  // the timed launches, so its threads stay off the measurement.
  Outcome check = exec(0, 1);
  double drift = element_drift<NS, NE>(state0.data(), check.states.data(), comp);
  printf("element_drift: %.3e\n", drift);
  printf("zone0 T %.1f CH4 %.6e O2 %.6e H %.6e OH %.6e\n", temps[0], check.states[id.ch4],
         check.states[id.o2], check.states[id.h], check.states[id.oh]);
  printf("newton_iters_max: %d\n", check.max_iters);

  std::vector<double> ref = state0;
  auto t_cpu0 = std::chrono::steady_clock::now();
  const int cpu_bad =
      host_reference_canonical<NS, NR>(tab, temps, ref, steps, dt, row_off.data(), row_reac.data());
  const double cpu_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();
  // RESULT cpu <seconds> s <PASS|FAIL>
  //   seconds: wall time for the host reference to integrate the canonical zones
  //   PASS: Newton succeeded in every zone
  printf("RESULT cpu %.6f s %s\n", cpu_seconds, cpu_bad ? "FAIL" : "PASS");
  if (cpu_bad) printf("newton_fail cpu zones %d\n", cpu_bad);
  Rel rel = compare_buf(ref, check.states);
  const bool check_ok = cpu_bad == 0 && check.launched && !check.newton_bad && rel.finite &&
                        rel.max_rel <= kRelTol;
  if (!check_ok) {
    printf("relative-error %.3e FAIL\n", rel.max_rel);
    printf("stiff-ode: FAIL\n");
    cleanup();
    return EXIT_FAILURE;
  }

  Outcome timed = exec(warmup, iters);
  const bool pass = timed.launched && !timed.newton_bad;
  // RESULT block-size <threads> <seconds> s relative-error <max-rel> <PASS|FAIL>
  //   block-size: threads requested per team
  //   seconds: mean host wall time of one timed launch (STEPS backward-Euler steps)
  //   relative-error: largest relative error of the check launch against the host reference
  //   PASS: the timed launch had at least one row group per team and Newton succeeded;
  //   the check was already within 1e-12
  printf("RESULT block-size %d %.6f s relative-error %.3e %s\n", kBlock, timed.seconds,
         rel.max_rel, pass ? "PASS" : "FAIL");
  if (pass && zones <= kCanonZones)
    printf("speedup_vs_cpu: %.3fx\n", cpu_seconds / timed.seconds);
  printf("stiff-ode: %s\n", pass ? "PASS" : "FAIL");
  cleanup();
  return pass ? 0 : EXIT_FAILURE;
}

// Parses the arguments and runs the benchmark on the default OpenMP device.
int main(int argc, char** argv) {
  int zones = 0;
  int iters = 10;
  int steps = 100;
  int warmup = 5;
  double dt_user = 0.0;

  for (int i = 1; i < argc; ++i) {
    // Returns the argument that follows flag.
    auto need = [&](const char* flag) {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", flag);
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (!strcmp(argv[i], "--zones")) zones = std::atoi(need("--zones"));
    else if (!strcmp(argv[i], "--iters")) iters = std::atoi(need("--iters"));
    else if (!strcmp(argv[i], "--steps")) steps = std::atoi(need("--steps"));
    else if (!strcmp(argv[i], "--warmup")) warmup = std::atoi(need("--warmup"));
    else if (!strcmp(argv[i], "--dt")) dt_user = std::atof(need("--dt"));
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      usage(argv[0]);
      return 0;
    } else {
      fprintf(stderr, "unknown argument %s\n", argv[i]);
      usage(argv[0]);
      return EXIT_FAILURE;
    }
  }
  if (iters < 1 || steps < 1 || warmup < 0) {
    fprintf(stderr, "iters and steps must be positive and warmup non-negative\n");
    return EXIT_FAILURE;
  }

  if (omp_get_num_devices() < 1) {
    fprintf(stderr, "no OpenMP target device\n");
    return EXIT_FAILURE;
  }

  return run(zones, iters, steps, warmup, dt_user);
}
