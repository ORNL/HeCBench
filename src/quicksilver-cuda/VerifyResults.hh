#ifndef VERIFY_RESULTS_HH
#define VERIFY_RESULTS_HH

#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <cstdio>

#include "MonteCarlo.hh"
#include "Parameters.hh"
#include "Tallies.hh"

// Checks shared by all programming models.  The cumulative tallies are reduced
// over all ranks, so call this on rank 0 after the last cycle.
namespace VerifyResults
{
   inline bool check(bool ok, const char *what)
   {
      if (!ok) { fprintf(stderr, "FAIL: %s\n", what); }
      return ok;
   }

   // Is an observed count within five standard deviations of its expectation?
   inline bool withinError(double observed, double expected, double variance)
   {
      return std::fabs(observed - expected) <= 5.0 * std::sqrt(variance) + 1.0;
   }

   inline bool verify(MonteCarlo *monteCarlo, const Parameters &params)
   {
      const Balance &bal = monteCarlo->_tallies->_balanceCumulative;
      const double flux  = monteCarlo->_tallies->_scalarFluxCumulative;
      bool ok = true;

      // An empty run satisfies every balance below, so reject it first.
      ok &= check(bal._source > 0, "no source particles were created");
      ok &= check(bal._numSegments > 0, "no particle segments were tracked");
      ok &= check(flux > 0.0 && flux <= DBL_MAX, "scalar flux is not positive and finite");

      const uint64_t gains  = bal._start  + bal._source + bal._produce + bal._split;
      const uint64_t losses = bal._absorb + bal._census + bal._escape  + bal._rr + bal._fission;
      if (gains != losses)
      {
         fprintf(stderr, "FAIL: particle balance mismatch (gains=%" PRIu64 ", losses=%" PRIu64 ")\n",
                 gains, losses);
         ok = false;
      }

      ok &= check(bal._collision == bal._absorb + bal._scatter + bal._fission,
                  "collisions do not match the sum of the reactions");
      ok &= check(bal._numSegments >= bal._collision + bal._census + bal._escape,
                  "fewer segments than segment-ending events");

      // With one material whose reactions share a cross section shape, the
      // reaction probabilities and fission yield follow from the input.
      if (params.materialParams.size() == 1)
      {
         const MaterialParameters &mp = params.materialParams.begin()->second;
         const double weight = mp.absorptionCrossSectionRatio + mp.scatteringCrossSectionRatio +
                               mp.fissionCrossSectionRatio;
         if (mp.nReactions >= 3 && weight > 0.0 &&
             mp.absorptionCrossSection == mp.scatteringCrossSection &&
             mp.absorptionCrossSection == mp.fissionCrossSection)
         {
            const double n = bal._collision;
            const double pAbsorb  = mp.absorptionCrossSectionRatio / weight;
            const double pScatter = mp.scatteringCrossSectionRatio / weight;
            const double pFission = mp.fissionCrossSectionRatio / weight;
            ok &= check(withinError(bal._absorb, n * pAbsorb, n * pAbsorb * (1.0 - pAbsorb)),
                        "absorption fraction disagrees with the cross sections");
            ok &= check(withinError(bal._scatter, n * pScatter, n * pScatter * (1.0 - pScatter)),
                        "scattering fraction disagrees with the cross sections");
            ok &= check(withinError(bal._fission, n * pFission, n * pFission * (1.0 - pFission)),
                        "fission fraction disagrees with the cross sections");

            // If the cross section does not depend on the energy either, the
            // expected number of collisions is the path length times the cross section.
            const CrossSectionParameters &cp = params.crossSectionParams.at(mp.fissionCrossSection);
            if (cp.aa == 0.0 && cp.bb == 0.0 && cp.cc == 0.0 && cp.dd == 0.0)
            {
               const double expected = monteCarlo->_tallies->_firstCycleTrackLength * mp.totalCrossSection;
               ok &= check(withinError(monteCarlo->_tallies->_firstCycleCollisions, expected, expected),
                           "collisions disagree with the scalar flux");
            }
         }

         // Each fission yields floor(nuBar + r) particles, r uniform in (0,1).
         const double nuBar = params.crossSectionParams.at(mp.fissionCrossSection).nuBar;
         const double frac  = nuBar - std::floor(nuBar);
         ok &= check(withinError(bal._produce, bal._fission * nuBar, bal._fission * frac * (1.0 - frac)),
                     "particles produced per fission disagree with nuBar");
      }

      return ok;
   }
}

#endif
