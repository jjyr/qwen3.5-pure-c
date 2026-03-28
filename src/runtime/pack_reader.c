#include "qw35/pack.h"

#include <stdio.h>

qw35_status_t qw35_pack_read_header(const char *path, qw35_pack_header_t *out) {
    FILE *fp;

    if (path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fread(out, sizeof(*out), 1, fp) != 1) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    fclose(fp);

    if (out->magic != QW35_PACK_MAGIC) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    return QW35_OK;
}
