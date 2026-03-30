#include "arena.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static size_t qw35_align_up(size_t value, size_t align) {
    size_t mask;

    if (align <= 1U) {
        return value;
    }
    mask = align - 1U;
    return (value + mask) & ~mask;
}

static int qw35_is_power_of_two(size_t value) {
    return value != 0U && (value & (value - 1U)) == 0U;
}

static unsigned char *qw35_align_ptr(unsigned char *ptr, size_t align) {
    uintptr_t value = (uintptr_t)ptr;

    if (align <= 1U) {
        return ptr;
    }
    value = (uintptr_t)qw35_align_up((size_t)value, align);
    return (unsigned char *)value;
}

qw35_status_t qw35_arena_reserve(qw35_arena_t *arena, size_t required, size_t align) {
    unsigned char *raw;
    unsigned char *base;
    size_t new_capacity;
    size_t alloc_size;

    if (arena == NULL || !qw35_is_power_of_two(align)) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (arena->capacity >= required) {
        return QW35_OK;
    }

    new_capacity = arena->capacity == 0U ? 1024U : arena->capacity;
    while (new_capacity < required) {
        new_capacity *= 2U;
    }
    alloc_size = new_capacity + align;
    raw = (unsigned char *)malloc(alloc_size);
    if (raw == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    base = qw35_align_ptr(raw, align);
    if (arena->base != NULL && arena->used > 0U) {
        memcpy(base, arena->base, arena->used);
    }

    free(arena->raw);
    arena->raw = raw;
    arena->base = base;
    arena->capacity = new_capacity;
    return QW35_OK;
}

void *qw35_arena_alloc(qw35_arena_t *arena, size_t size, size_t align) {
    size_t offset;
    size_t next_used;
    void *result;

    if (arena == NULL || size == 0U || !qw35_is_power_of_two(align)) {
        return NULL;
    }

    offset = qw35_align_up(arena->used, align);
    next_used = offset + size;
    if (qw35_arena_reserve(arena, next_used, align > 64U ? align : 64U) != QW35_OK) {
        return NULL;
    }

    result = arena->base + offset;
    arena->used = next_used;
    return result;
}

void *qw35_arena_alloc_uninit(qw35_arena_t *arena, size_t count, size_t elem_size, size_t align) {
    size_t total_size;

    if (count == 0U || elem_size == 0U || count > SIZE_MAX / elem_size) {
        return NULL;
    }
    total_size = count * elem_size;
    return qw35_arena_alloc(arena, total_size, align);
}

void *qw35_arena_alloc_zero(qw35_arena_t *arena, size_t count, size_t elem_size, size_t align) {
    size_t total_size;
    void *result;

    result = qw35_arena_alloc_uninit(arena, count, elem_size, align);
    if (result != NULL) {
        total_size = count * elem_size;
        memset(result, 0, total_size);
    }
    return result;
}

size_t qw35_arena_mark(const qw35_arena_t *arena) {
    if (arena == NULL) {
        return 0U;
    }
    return arena->used;
}

void qw35_arena_reset(qw35_arena_t *arena, size_t mark) {
    if (arena == NULL) {
        return;
    }
    arena->used = mark <= arena->used ? mark : arena->used;
}

void qw35_arena_free(qw35_arena_t *arena) {
    if (arena == NULL) {
        return;
    }
    free(arena->raw);
    memset(arena, 0, sizeof(*arena));
}
