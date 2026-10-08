// SPDX-License-Identifier: MPL-2.0
#ifndef RAWR_BALANCED_ATTRIBUTION_H
#define RAWR_BALANCED_ATTRIBUTION_H
#ifndef RAWR_BALANCED_INTERNAL
#include "croaring_wrapper.h"
#endif
typedef struct {
    const uint16_t *left;
    size_t left_len;
    const uint16_t *right;
    size_t right_len;
    uint16_t *output;
    size_t capacity;
} rawr_balanced_pair;
typedef struct {
    uint64_t allocations, frees, resizes, bytes;
} rawr_balanced_counts;
bool rawr_balanced_avx2(void);
size_t rawr_balanced_a2(const rawr_balanced_pair *pairs, size_t count);
size_t rawr_balanced_a4(const rawr_balanced_pair *pairs, size_t count);
void rawr_balanced_start_counting(void);
rawr_balanced_counts rawr_balanced_get_counts(void);
#endif
