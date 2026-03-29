#include "arena.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    qw35_arena_t arena = {0};
    unsigned char *base_before;
    void *first;
    void *second;
    void *third;
    size_t mark;
    char *message;

    assert(qw35_arena_reserve(&arena, 256U, 64U) == QW35_OK);
    first = qw35_arena_alloc(&arena, 24U, 16U);
    second = qw35_arena_alloc(&arena, 32U, 64U);
    assert(first != NULL);
    assert(second != NULL);
    assert(((uintptr_t)first & 15U) == 0U);
    assert(((uintptr_t)second & 63U) == 0U);

    mark = qw35_arena_mark(&arena);
    message = (char *)qw35_arena_alloc(&arena, 6U, 1U);
    assert(message != NULL);
    memcpy(message, "hello", 6U);
    assert(strcmp(message, "hello") == 0);

    qw35_arena_reset(&arena, mark);
    message = (char *)qw35_arena_alloc(&arena, 6U, 1U);
    assert(message != NULL);
    memcpy(message, "world", 6U);
    assert(strcmp(message, "world") == 0);

    mark = qw35_arena_mark(&arena);
    assert(qw35_arena_reserve(&arena, mark + 1600U, 64U) == QW35_OK);
    base_before = arena.base;
    first = qw35_arena_alloc(&arena, 768U, 64U);
    second = qw35_arena_alloc(&arena, 512U, 64U);
    third = qw35_arena_alloc(&arena, 192U, 64U);
    assert(first != NULL);
    assert(second != NULL);
    assert(third != NULL);
    assert(arena.base == base_before);
    memset(first, 0x11, 768U);
    memset(second, 0x22, 512U);
    memset(third, 0x33, 192U);

    qw35_arena_free(&arena);
    return 0;
}
