#ifndef WSM5_REFERENCE_H
#define WSM5_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <random>
#include <vector>

// Serial double precision version of the WSM5 kernel, one column at a time.
// Arrays are stored as [j][k][i]; k = 0 is the lowest level.
class wsm5_reference {
 public:
  enum { TH, Q, QC, QI, QR, QS, RAIN, RAINNCV, SR, SNOW, SNOWNCV, FIELDS };

  // computes the expected results from the initial state
  wsm5_reference(const int nx, const int ny, const int nz, const double delt,
                 const float *th, const float *pii, const float *q, const float *qc,
                 const float *qi, const float *qr, const float *qs, const float *den,
                 const float *p, const float *delz, const float *rain, const float *snow)
  {
    const float *in3[6] = {th, q, qc, qi, qr, qs};
    const size_t n2 = (size_t)nx * ny, n3 = n2 * nz;
    for (int f = 0; f < 6; f++) ref[f].assign(in3[f], in3[f] + n3);
    for (int f = 6; f < FIELDS; f++) ref[f].assign(n2, 0.0);
    for (size_t i = 0; i < n2; i++) {
      ref[RAIN][i] = rain[i];
      ref[SNOW][i] = snow[i];
    }
    for (int j = 0; j < ny; j++)
      for (int i = 0; i < nx; i++) {
        std::vector<level> c(nz);
        for (int k = 0; k < nz; k++) {
          const int m = (j*nz + k)*nx + i;
          c[k].t = (double)th[m] * pii[m];
          c[k].q = q[m]; c[k].qc = qc[m]; c[k].qi = qi[m]; c[k].qr = qr[m]; c[k].qs = qs[m];
          c[k].den = den[m]; c[k].p = p[m]; c[k].delz = delz[m];
        }
        column(c, delt, j*nx + i);
        for (int k = 0; k < nz; k++) {
          const int m = (j*nz + k)*nx + i;
          ref[TH][m] = c[k].t / pii[m];
          ref[Q][m] = c[k].q; ref[QC][m] = c[k].qc; ref[QI][m] = c[k].qi;
          ref[QR][m] = c[k].qr; ref[QS][m] = c[k].qs;
        }
      }
  }

  // compares the device results with the expected results
  bool verify(const float *th, const float *q, const float *qc, const float *qi,
              const float *qr, const float *qs, const float *rain, const float *rainncv,
              const float *sr, const float *snow, const float *snowncv) const
  {
    const char *name[FIELDS] = {"th", "q", "qc", "qi", "qr", "qs",
                                "rain", "rainncv", "sr", "snow", "snowncv"};
    const float *dev[FIELDS] = {th, q, qc, qi, qr, qs, rain, rainncv, sr, snow, snowncv};
    bool ok = true;
    for (int f = 0; f < FIELDS; f++) {
      double scale = 0.0, err = 0.0;
      bool finite = true;
      for (size_t i = 0; i < ref[f].size(); i++) {
        scale = std::fmax(scale, std::fabs(ref[f][i]));
        err = std::fmax(err, std::fabs(dev[f][i] - ref[f][i]));
        if (!std::isfinite(dev[f][i]) || !std::isfinite(ref[f][i])) finite = false;
      }
      printf("%-8s maximum %e, maximum error %e\n", name[f], scale, err);
      // relative to the largest value; the rates change th and q only a little
      const double tol = f == TH || f == Q ? 5e-6 : 1e-4;
      if (!finite || !(scale > 0.0) || !(err <= tol * scale)) ok = false;
    }
    return ok;
  }

 private:
  std::vector<double> ref[FIELDS];

  struct level {
    double t, q, qc, qi, qr, qs, den, p, delz;
    double cpm, xl, qs1, qs2, rh1, rh2;         // heat capacity, latent heat, saturation
    double sr, srb, sr2, sr3, ss, ssb, ss2, ss3; // slopes of rain and snow
    double n0sfac, denfac, xni, w1, w2;
  };

  // constants of the kernel
  static constexpr double rd = 287.0, rv = 461.600006103516, cliq = 4190.0, cice = 2106.0,
    xlf0 = 3.5e5, xlv0 = 2.5e6, xls = 2.85e6, t0c = 273.149993896484, qmin = 1.00000000362749e-15,
    ep2 = 0.62175041437149, psat = 610.780029296875, den0 = 1.27999997138977, denr = 1000.0,
    n0r = 8e6, n0s = 2e6, qcrmin = 1e-9, bvtr = 0.8, bvts = 0.41, avtr = 841.9, avts = 11.72,
    pi = 3.14159265358979, xncr = 3e8, dicon = 11.9, dimax = 5e-4, pfrz1 = 100.0, pfrz2 = 0.66,
    cpv = 4.0*rv, cpd = 3.5*rd, xlv1 = cliq - (cpd - rd);

  static double heat_capacity(double q) {
    q = std::max(q, qmin);
    return cpd*(1.0 - q) + q*cpv;
  }
  static double viscosity(double t, double den) { return 1.496e-6*t*std::sqrt(t)/(t + 120.0)/den; }
  static double diffusivity(double t, double p) { return 8.794e-5*std::pow(t, 1.81)/p; }
  static double conductivity(double t, double den) { return 1.414e3*viscosity(t, den)*den; }
  static double thermodynamic(double l, const level &c, double qsat) {
    return c.den*l*l/(conductivity(c.t, c.den)*rv*c.t*c.t) + 1.0/(qsat*diffusivity(c.t, c.p));
  }
  static double ventilation(const level &c) {
    const double v = viscosity(c.t, c.den);
    return std::pow(v/diffusivity(c.t, c.p), 1.0/3.0)/std::sqrt(v)*std::pow(den0/c.den, 0.25);
  }
  static double crystals(const level &c) {
    return std::min(std::max(5.38e7*std::pow(c.den*std::max(c.qi, qmin), 0.75), 1e3), 1e6);
  }
  // saturation mixing ratio over water or ice
  static double saturation(double t, double p, bool ice) {
    const double ttp = t0c + 0.01, tr = ttp/t;
    const double l = ice ? xls : xlv0, a = -(cpv - (ice ? cice : cliq))/rv, b = a + l/(rv*ttp);
    const double e = psat*std::exp(std::log(tr)*a + b*(1.0 - tr));
    return std::max(ep2*e/(p - e), qmin);
  }
  static void slopes(level &c) {
    c.n0sfac = std::max(std::min(std::exp(0.12*(t0c - c.t)), 1e11/n0s), 1.0);
    if (c.qr <= qcrmin) {
      c.sr = 1.0/8e4;
      c.srb = 0.11954406247375457e-3;
    } else {
      c.sr = std::pow(pi*denr*n0r/(c.qr*c.den), -0.25);
      c.srb = std::pow(c.sr, bvtr);
    }
    if (c.qs <= qcrmin) {
      c.ss = 1e-5;
      c.ssb = 0.89125093813374589e-2;
    } else {
      c.ss = std::pow(pi*100.0*n0s*c.n0sfac/(c.qs*c.den), -0.25);
      c.ssb = std::pow(c.ss, bvts);
    }
    c.sr2 = c.sr*c.sr; c.sr3 = c.sr2*c.sr;
    c.ss2 = c.ss*c.ss; c.ss3 = c.ss2*c.ss;
  }
  // scales the sinks so that they do not remove more than what is available
  static void limit(double available, double sink, std::initializer_list<double*> rates) {
    if (sink > available)
      for (double *r : rates) *r *= available/sink;
  }

  void column(std::vector<level> &c, const double delt, const int m)
  {
    const int nz = c.size();
    const double precs1 = 4.0*n0s*0.65, precs2 = 4.0*n0s*0.44*std::sqrt(avts)*1.550308;
    const double precr1 = 2.0*pi*n0r*0.78, precr2 = 2.0*pi*n0r*0.31*std::sqrt(avtr)*1.82658695197891;
    const double pvtr = avtr*17.8173289058329/6.0, pvts = avts*10.265419060185/6.0;
    const double pacrr = pi*n0r*avtr*4.69078683336385*0.25, pacrc = pi*n0s*avts*3.01156382231086*0.25;
    const double qc0 = 4.0/3.0*pi*denr*std::pow(8e-6, 3)*xncr/den0;
    const double qck1 = 0.104*9.8*0.55/std::cbrt(xncr*denr)/1.718e-5*std::pow(den0, 4.0/3.0);
    const double roqimax = 2.08e22*std::pow(dimax, 8);

    for (level &l : c) {
      l.qc = std::max(l.qc, 0.0); l.qi = std::max(l.qi, 0.0);
      l.qr = std::max(l.qr, 0.0); l.qs = std::max(l.qs, 0.0);
      l.cpm = heat_capacity(l.q);
      l.xl = xlv0 - xlv1*(l.t - t0c);
    }

    const int loops = std::max((int)(delt/120.0 + 0.5), 1);
    const double dt = delt <= 120.0 ? delt : delt/loops;

    for (int loop = 0; loop < loops; loop++) {
      int mstep = 1;
      for (level &l : c) {
        l.qs1 = saturation(l.t, l.p, false);
        l.qs2 = saturation(l.t, l.p, l.t < t0c + 0.01);
        l.rh1 = std::max(l.q/l.qs1, qmin);
        l.rh2 = std::max(l.q/l.qs2, qmin);
        slopes(l);
        l.denfac = std::sqrt(den0/l.den);
        l.w1 = pvtr*l.srb*l.denfac/l.delz;
        l.w2 = pvts*l.ssb*l.denfac/l.delz;
        l.xni = crystals(l);
        mstep = std::max(mstep, (int)(std::max(l.w1, l.w2)*dt + 1.0));
      }

      // fallout of rain and snow with melting of snow
      double fall_r = 0.0, fall_s = 0.0;
      for (int n = 0; n < mstep; n++) {
        double above_r = 0.0, above_s = 0.0;
        for (int k = nz-1; k >= 0; k--) {
          level &l = c[k];
          fall_r = l.den*l.qr*l.w1/mstep;
          fall_s = l.den*l.qs*l.w2/mstep;
          l.qr = std::max(l.qr - (fall_r - above_r/l.delz)*dt/l.den, 0.0);
          l.qs = std::max(l.qs - (fall_s - above_s/l.delz)*dt/l.den, 0.0);
          above_r = fall_r*l.delz;
          above_s = fall_s*l.delz;
        }
        for (level &l : c)
          if (l.t > t0c && l.qs > 0.0) {
            const double coeres = l.ss2*std::sqrt(l.ss*c[2].ssb); // level 2 as in the kernel
            double melt = conductivity(l.t, l.den)/xlf0*(t0c - l.t)*pi/2.0*l.n0sfac*
                          (precs1*l.ss2 + precs2*ventilation(l)*coeres);
            melt = std::min(std::max(melt*dt/mstep, -l.qs/mstep), 0.0);
            l.qs += melt;
            l.qr -= melt;
            l.t += xlf0/heat_capacity(l.q)*melt;
          }
      }

      // fallout of ice crystals
      mstep = 1;
      for (level &l : c) {
        l.w2 = 0.0;
        if (l.qi > 0.0) {
          const double d = std::max(std::min(dicon*std::sqrt(l.den*l.qi/l.xni), dimax), 1e-25);
          l.w2 = 1.49e4*std::pow(d, 1.31)/l.delz;
        }
        mstep = std::max(mstep, (int)(l.w2*dt + 1.0));
      }
      double fall_i = 0.0;
      for (int n = 0; n < mstep; n++) {
        double above = 0.0;
        for (int k = nz-1; k >= 0; k--) {
          level &l = c[k];
          const double fall = l.den*l.qi*l.w2/mstep;
          l.qi = std::max(l.qi - (fall - above/l.delz)*dt/l.den, 0.0);
          above = fall*l.delz;
          if (k < nz-1) fall_i += fall; // summed over the levels as in the kernel
        }
      }

      const double all = fall_r + fall_s + fall_i, frozen = fall_s + fall_i;
      const double to_mm = dt/denr*1000.0;
      ref[RAINNCV][m] = all > 0.0 ? all*c[1].delz*to_mm : 0.0;
      ref[RAIN][m] += ref[RAINNCV][m];
      ref[SNOWNCV][m] = frozen > 0.0 ? frozen*c[0].delz*to_mm : 0.0;
      ref[SNOW][m] += ref[SNOWNCV][m];
      ref[SR][m] = all > 0.0 ? frozen*c[0].delz*to_mm/(ref[RAINNCV][m] + 1e-12) : 0.0;

      for (level &l : c) {
        const double supcol = t0c - l.t;
        const double lf = supcol < 0.0 ? xlf0 : xls - l.xl;
        if (supcol < 0.0 && l.qi > 0.0) {   // melting of cloud ice
          l.qc += l.qi;
          l.t -= lf/l.cpm*l.qi;
          l.qi = 0.0;
        }
        if (supcol > 40.0 && l.qc > 0.0) {  // homogeneous freezing of cloud water
          l.qi += l.qc;
          l.t += lf/l.cpm*l.qc;
          l.qc = 0.0;
        }
        if (supcol > 0.0 && l.qc > 0.0) {   // heterogeneous freezing of cloud water
          const double r = std::min(pfrz1*(std::exp(pfrz2*supcol) - 1.0)*l.den/denr/xncr*
                                    l.qc*l.qc*dt, l.qc);
          l.qi += r;
          l.t += lf/l.cpm*r;
          l.qc -= r;
        }
        if (supcol > 0.0 && l.qr > 0.0) {   // freezing of rain
          const double r = std::min(20.0*pi*pi*pfrz1*n0r*denr/l.den*(std::exp(pfrz2*supcol) - 1.0)*
                                    std::pow(l.sr, 7)*dt, l.qr);
          l.qs += r;
          l.t += lf/l.cpm*r;
          l.qr -= r;
        }

        // the snow intercept uses the temperature before freezing and melting
        const double t_new = l.t;
        l.t = t0c - supcol;
        slopes(l);
        l.t = t_new;
        const double w1 = thermodynamic(l.xl, l, l.qs1);
        const double w2 = thermodynamic(xls, l, l.qs2);
        const double w3 = ventilation(l);

        // warm rain
        double prevp = 0.0, psdep = 0.0, praut = 0.0, psaut = 0.0, pracw = 0.0, psaci = 0.0,
               psacw = 0.0, pigen = 0.0, pidep = 0.0, psevp = 0.0;
        double supsat = std::max(l.q, qmin) - l.qs1;
        double satdt = supsat/dt;
        if (l.qc > qc0) praut = std::min(qck1*std::pow(l.qc, 7.0/3.0), l.qc/dt);
        if (l.qr > qcrmin && l.qc > qmin)
          pracw = std::min(pacrr*l.sr3*l.srb*l.qc*l.denfac, l.qc/dt);
        if (l.qr > 0.0) {
          prevp = (l.rh1 - 1.0)*(precr1*l.sr2 + precr2*w3*l.sr2*std::sqrt(l.sr*l.srb))/w1;
          if (prevp < 0.0) prevp = std::max(std::max(prevp, -l.qr/dt), satdt/2.0);
          else prevp = std::min(prevp, satdt/2.0);
        }

        // cold rain
        supsat = std::max(l.q, qmin) - l.qs2;
        satdt = supsat/dt;
        bool saturated = false;
        l.xni = crystals(l);
        if (l.qs > qcrmin && l.qc > qmin)
          psacw = std::min(pacrc*l.n0sfac*l.ss3*l.ssb*l.qc*l.denfac, l.qc/dt);
        if (supcol > 0.0) {
          const double d = dicon*std::sqrt(l.den*l.qi/l.xni);
          if (l.qs > qcrmin && l.qi > qmin) {
            const double dm = std::min(d, dimax);
            const double vi = 1.49e4*std::pow(dm, 1.31), vs = pvts*l.ssb*l.denfac;
            psaci = pi*l.qi*std::exp(-0.07*supcol)*n0s*l.n0sfac*std::fabs(vs - vi)*
                    (2.0*l.ss3 + 2.0*dm*l.ss2 + dm*dm*l.ss)*0.25;
          }
          if (l.qi > 0.0) {
            pidep = 4.0*d*l.xni*(l.rh2 - 1.0)/w2;
            const double supice = satdt - prevp;
            if (pidep < 0.0)
              pidep = std::max(std::max(std::max(pidep, satdt*0.5), supice), -l.qi/dt);
            else
              pidep = std::min(std::min(pidep, satdt*0.5), supice);
            saturated = std::fabs(prevp + pidep) >= std::fabs(satdt);
          }
          if (l.qs > 0.0 && !saturated) {
            psdep = (l.rh2 - 1.0)*l.n0sfac*(precs1*l.ss2 + precs2*w3*l.ss2*std::sqrt(l.ss*l.ssb))/w2;
            const double supice = satdt - prevp - pidep;
            if (psdep < 0.0)
              psdep = std::max(std::max(std::max(psdep, -l.qs/dt), satdt*0.5), supice);
            else
              psdep = std::min(std::min(psdep, satdt*0.5), supice);
            saturated = std::fabs(prevp + pidep + psdep) >= std::fabs(satdt);
          }
          if (supsat > 0.0 && !saturated) {
            const double roqi0 = 4.92e-11*std::pow(1e3*std::exp(0.1*supcol), 1.33);
            pigen = std::max(0.0, (roqi0/l.den - std::max(l.qi, 0.0))/dt);
            pigen = std::min(std::min(pigen, satdt), satdt - prevp - pidep - psdep);
          }
          if (l.qi > 0.0) psaut = std::max(0.0, (l.qi - roqimax/l.den)/dt);
        }
        if (supcol < 0.0) {
          if (l.qs > 0.0 && l.rh1 < 1.0) psevp = psdep*w2/w1;
          psevp = std::min(std::max(psevp, -l.qs/dt), 0.0);
        }

        // limit the rates to the available water and update
        limit(std::max(qmin, l.qc), (praut + pracw + psacw)*dt, {&praut, &pracw, &psacw});
        if (l.t <= t0c) {
          limit(std::max(qmin, l.qi), (psaut + psaci - pigen - pidep)*dt,
                {&psaut, &psaci, &pigen, &pidep});
          limit(std::max(qmin, l.qr), (-praut + pracw - prevp)*dt, {&praut, &pracw, &prevp});
          limit(std::max(qmin, l.qs), (-psdep + psaut - psaci - psacw)*dt,
                {&psdep, &psaut, &psaci, &psacw});
          l.q -= (prevp + psdep + pigen + pidep)*dt;
          l.qc = std::max(l.qc - (praut + pracw + psacw)*dt, 0.0);
          l.qr = std::max(l.qr + (praut + pracw + prevp)*dt, 0.0);
          l.qi = std::max(l.qi - (psaut + psaci - pigen - pidep)*dt, 0.0);
          l.qs = std::max(l.qs + (psdep + psaut + psaci + psacw)*dt, 0.0);
          l.t += (xls*(psdep + pidep + pigen) + l.xl*prevp + (xls - l.xl)*psacw)/l.cpm*dt;
        } else {
          limit(std::max(qmin, l.qr), (-praut - pracw - prevp - psacw)*dt,
                {&praut, &pracw, &prevp, &psacw});
          limit(std::max(qcrmin, l.qs), -psevp*dt, {&psevp});
          l.q -= (prevp + psevp)*dt;
          l.qc = std::max(l.qc - (praut + pracw + psacw)*dt, 0.0);
          l.qr = std::max(l.qr + (praut + pracw + prevp + psacw)*dt, 0.0);
          l.qs = std::max(l.qs + psevp*dt, 0.0);
          l.t += l.xl*(prevp + psevp)/l.cpm*dt;
        }

        // condensation or evaporation of cloud water
        const double qsat = saturation(l.t, l.p, false);
        const double excess = (std::max(l.q, qmin) - qsat)/
                              (1.0 + l.xl*l.xl/(rv*l.cpm)*qsat/(l.t*l.t));
        double pcond = std::min(std::max(excess/dt, 0.0), std::max(l.q, 0.0)/dt);
        if (l.qc > 0.0 && excess < 0.0) pcond = std::max(excess, -l.qc)/dt;
        l.q -= pcond*dt;
        l.qc = std::max(l.qc + pcond*dt, 0.0);
        l.t += pcond*l.xl/l.cpm*dt;
        if (l.qc <= qmin) l.qc = 0.0;
        if (l.qi <= qmin) l.qi = 0.0;
      }
    }
  }
};

// Atmospheric state with warm, mixed-phase and cold columns. The constant input of the
// timed runs corresponds to a temperature near 0 K, for which the kernel returns NaN.
inline void wsm5_test_state(const int nx, const int ny, const int nz,
                            float *th, float *pii, float *q, float *qc, float *qi, float *qr,
                            float *qs, float *den, float *p, float *delz)
{
  std::mt19937 gen(19937);
  auto uniform = [&] (double lo, double hi) { return lo + (hi - lo)*(gen()/4294967296.0); };
  auto water = [&] (double hi) { return std::max(uniform(-0.3*hi, hi), 0.0); };
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      const double t0 = uniform(225.0, 300.0), p0 = uniform(4e4, 1e5);
      for (int k = 0; k < nz; k++) {
        const int m = (j*nz + k)*nx + i;
        const double t = t0 - 3.0*k;
        p[m] = p0*(1.0 - 0.06*k);
        pii[m] = std::pow(p[m]/1e5, 0.2857);
        th[m] = t/pii[m];
        den[m] = p[m]/(287.0*t);
        delz[m] = uniform(300.0, 600.0);
        // about 60% to 110% relative humidity (Magnus formula)
        q[m] = uniform(0.6, 1.1)*0.622*610.8*std::exp(17.27*(t - 273.15)/(t - 35.85))/p[m];
        qc[m] = water(2e-3); qi[m] = water(5e-4); qr[m] = water(3e-3); qs[m] = water(3e-3);
      }
    }
}

#endif
