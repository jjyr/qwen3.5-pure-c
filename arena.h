#ifndef QW35_ARENA_H
#define QW35_ARENA_H

#include "qw35.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_arena_s {
    unsigned char *raw;
    unsigned char *base;
    size_t capacity;
    size_t used;
} qw35_arena_t;

/*
 * Stack-style workspace allocator.
 *
 * Important: if an allocation grows the arena, the backing store may be
 * reallocated and all previously returned pointers become invalid. Callers
 * that keep multiple live pointers in the same frame must reserve enough
 * capacity up front, then allocate from that reserved frame before use.
 */
qw35_status_t qw35_arena_reserve(qw35_arena_t *arena, size_t required, size_t align);
void *qw35_arena_alloc(qw35_arena_t *arena, size_t size, size_t align);
void *qw35_arena_alloc_uninit(qw35_arena_t *arena, size_t count, size_t elem_size, size_t align);
void *qw35_arena_alloc_zero(qw35_arena_t *arena, size_t count, size_t elem_size, size_t align);
size_t qw35_arena_mark(const qw35_arena_t *arena);
void qw35_arena_reset(qw35_arena_t *arena, size_t mark);
void qw35_arena_free(qw35_arena_t *arena);

#ifdef __cplusplus
}
#endif

#endif
