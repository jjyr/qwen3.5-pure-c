#ifndef QW35_PACK_H
#define QW35_PACK_H

#include "qw35/qw35.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QW35_PACK_MAGIC = 0x515733355041434Bull,
};

typedef struct qw35_pack_header_s {
    uint64_t magic;
    uint64_t version;
    uint64_t tensor_count;
    uint64_t section_count;
} qw35_pack_header_t;

qw35_status_t qw35_pack_read_header(const char *path, qw35_pack_header_t *out);

#ifdef __cplusplus
}
#endif

#endif
