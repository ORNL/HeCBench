// ****************************************************************************
// Function: checkResults
//
// Purpose:
//   Check device results against cpu results -- this is the CPU equivalent of
//
// Arguments:
//      d_force:   forces calculated on the device
//      position:  positions of atoms
//      neighList: atom neighbor list
//      nAtom:     number of atoms
// Returns:  true if results match, false otherwise
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ****************************************************************************
template <class T, class forceVecType, class posVecType>
bool checkResults(forceVecType* d_force, posVecType *position,
                  int *neighList, int nAtom)
{
  T max_error = 0;
  bool ok = true;
  const T tol = sizeof(T) == 8 ? 1e-10 : 1e-3;
  for (int i = 0; i < nAtom; i++)
  {
    posVecType ipos = position[i];
    forceVecType f = (FORCEVECTYPE)(0);
    int j = 0;
    while (j < maxNeighbors)
    {
      int jidx = neighList[j*nAtom + i];
      posVecType jpos = position[jidx];
      // Calculate distance
      T delx = ipos.x() - jpos.x();
      T dely = ipos.y() - jpos.y();
      T delz = ipos.z() - jpos.z();
      T r2inv = delx*delx + dely*dely + delz*delz;

      // If distance is less than cutoff, calculate force
      if (r2inv > 0 && r2inv < cutsq) {

        r2inv = (T)1.0 / r2inv;
        T r6inv = r2inv * r2inv * r2inv;
        T force = r2inv*r6inv*(lj1*r6inv - lj2);

        f.x() += delx * force;
        f.y() += dely * force;
        f.z() += delz * force;
      }
      j++;
    }
    // Track the largest error; the tolerance scales with the reference force
    T fxe = std::fabs(f.x() - d_force[i].x());
    T fye = std::fabs(f.y() - d_force[i].y());
    T fze = std::fabs(f.z() - d_force[i].z());
    if (fxe > max_error) max_error = fxe;
    if (fye > max_error) max_error = fye;
    if (fze > max_error) max_error = fze;
    // the negated comparisons also catch NaN
    if (!(fxe <= tol * (1 + std::fabs(f.x()))) ||
        !(fye <= tol * (1 + std::fabs(f.y()))) ||
        !(fze <= tol * (1 + std::fabs(f.z())))) ok = false;
  }
  std::cout << "Max error between host and device: " << max_error <<"\n";
  std::cout << (ok ? "PASS" : "FAIL") << "\n";
  return ok;
}
