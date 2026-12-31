// CPU reference for the GPU searches: binary search in the sorted input keys.
// The input keys are inserted with record values equal to the keys, and the
// index of a record is the rank of its key.
#ifndef BTREE_REFERENCE_H
#define BTREE_REFERENCE_H

#include <algorithm>
#include <vector>

// the tree ignores duplicate keys
inline void reference_init(std::vector<int> &keys)
{
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
}

// index of a key, or -1 when the key does not exist
inline int reference_index(const std::vector<int> &keys, int key)
{
  std::vector<int>::const_iterator it = std::lower_bound(keys.begin(), keys.end(), key);
  return (it != keys.end() && *it == key) ? (int)(it - keys.begin()) : -1;
}

// return the number of wrong results; the value is -1 when a key does not exist
inline int check_findK(const std::vector<int> &keys, int count,
                       const int *query, const record *ans)
{
  int errors = 0;
  for (int i = 0; i < count; i++) {
    int expected = reference_index(keys, query[i]) < 0 ? -1 : query[i];
    if (ans[i].value != expected) errors++;
  }
  return errors;
}

// return the number of wrong results; the start index is 0 when the start key
// does not exist, and the length is 0 when the end key does not exist
inline int check_findRangeK(const std::vector<int> &keys, int count,
                            const int *start, const int *end,
                            const int *recstart, const int *reclength)
{
  int errors = 0;
  for (int i = 0; i < count; i++) {
    int first = std::max(reference_index(keys, start[i]), 0);
    int last = reference_index(keys, end[i]);
    int length = last < 0 ? 0 : last - first + 1;
    if (recstart[i] != first || reclength[i] != length) errors++;
  }
  return errors;
}

#endif
