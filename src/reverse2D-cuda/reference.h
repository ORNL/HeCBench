#ifndef REVERSE2D_REFERENCE_H
#define REVERSE2D_REFERENCE_H

#include <stddef.h>

// Compare the output of a reversal with its definition and return the number
// of mismatched elements:
//   along rows:    out(r, c) = in(nrows - 1 - r, c)
//   along columns: out(r, c) = in(r, ncols - 1 - c)
template <typename T>
size_t reverse_mismatches(const T* out, const T* in,
                          int nrows, int ncols,
                          bool rowMajor, bool alongRows)
{
  // the elements of a line are contiguous in memory
  const size_t lines = rowMajor ? nrows : ncols;
  const size_t len = rowMajor ? ncols : nrows;
  const bool reverseLines = (rowMajor == alongRows);

  size_t errors = 0;
  for (size_t i = 0; i < lines; i++) {
    const T* o = out + i * len;
    const T* s = in + (reverseLines ? lines - 1 - i : i) * len;
    for (size_t j = 0; j < len; j++)
      errors += (o[j] != s[reverseLines ? j : len - 1 - j]);
  }
  return errors;
}

#endif
