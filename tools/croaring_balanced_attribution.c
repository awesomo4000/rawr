// SPDX-License-Identifier: MPL-2.0
#include "../vendor/roaring.h"
#define RAWR_BALANCED_INTERNAL
#include "croaring_balanced_attribution.h"
#include <stdlib.h>

bool rawr_balanced_avx2(void) {
#if CROARING_IS_X64
    return (croaring_hardware_support() & ROARING_SUPPORTS_AVX2) != 0;
#else
    return false;
#endif
}

size_t rawr_balanced_a2(const rawr_balanced_pair *pairs, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const rawr_balanced_pair *p = &pairs[i];
#if CROARING_IS_X64
        total += intersect_vector16(p->left, p->left_len, p->right,
                                    p->right_len, p->output);
#endif
    }
    return total;
}

size_t rawr_balanced_a4(const rawr_balanced_pair *pairs, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const rawr_balanced_pair *p = &pairs[i];
#if CROARING_IS_X64
        total += intersect_vector16_cardinality(p->left, p->left_len,
                                                p->right, p->right_len);
#endif
    }
    return total;
}

/* Installed only after timing. Delegation preserves the default libc storage. */
static rawr_balanced_counts counts;
static void *count_malloc(size_t n) {
    ++counts.allocations; counts.bytes += n; return malloc(n);
}
static void *count_calloc(size_t n, size_t size) {
    ++counts.allocations; counts.bytes += n * size; return calloc(n, size);
}
static void *count_realloc(void *p, size_t n) {
    ++counts.resizes; counts.bytes += n; return realloc(p, n);
}
static void count_free(void *p) { if (p) ++counts.frees; free(p); }
static void *count_aligned(size_t alignment, size_t size) {
    void *p = NULL;
    ++counts.allocations; counts.bytes += size;
    return posix_memalign(&p, alignment, size) == 0 ? p : NULL;
}
void rawr_balanced_start_counting(void) {
    counts = (rawr_balanced_counts){0};
    roaring_init_memory_hook((roaring_memory_t){
        count_malloc, count_realloc, count_calloc, count_free,
        count_aligned, count_free});
}
rawr_balanced_counts rawr_balanced_get_counts(void) { return counts; }
