#ifndef REFERENCE_H
#define REFERENCE_H

#include <cstring>
#include <vector>
#include <fmt/core.h>
#include "io.hpp"
#include "util.hpp"

// Compare the intersection size of every pair of sets with a merge of the two
// sorted sets. The sizes are small integers, which are exact in single
// precision, so the comparison is exact.
inline bool verify(const Dataset* d, const std::vector<tile_pair>& runs,
                   unsigned int partition, const std::vector<float>& counts)
{
    unsigned long long pairs = 0, errors = 0;

    for (size_t iter = 0; iter < runs.size(); ++iter) {
        const tile& A = runs[iter].first;
        const tile& B = runs[iter].second;
        const float* result = counts.data() + iter * partition * partition;

        for (unsigned int i = A.start; i < A.end; ++i) {
            const unsigned int* a = d->elements + d->offsets[i];
            const unsigned int* aEnd = a + d->sizes[i];

            for (unsigned int j = B.start; j < B.end; ++j) {
                const unsigned int* p = a;
                const unsigned int* q = d->elements + d->offsets[j];
                const unsigned int* qEnd = q + d->sizes[j];

                unsigned int size = 0;
                while (p < aEnd && q < qEnd) {
                    unsigned int x = *p, y = *q;
                    size += (x == y);
                    p += (x <= y);
                    q += (y <= x);
                }

                float count = result[quadratic_index(partition, i - A.start, j - B.start)];
                // test the exponent as a compiler may assume there is no NaN
                unsigned int bits;
                memcpy(&bits, &count, sizeof(bits));
                bool finite = (bits & 0x7f800000u) != 0x7f800000u;
                if (!finite || count != (float) size) {
                    if (errors < 5)
                        fmt::print("Sets ({},{}): expected {}, got {}\n", i + 1, j + 1, size, count);
                    errors++;
                }
                pairs++;
            }
        }
    }

    fmt::print("Verified {} pairs of sets, {} errors\n", pairs, errors);
    return errors == 0;
}

#endif //REFERENCE_H
