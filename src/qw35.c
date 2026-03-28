#include "qw35/qw35.h"

const char *qw35_version_string(void) {
    return "0.1.0";
}

const char *qw35_status_string(qw35_status_t status) {
    switch (status) {
    case QW35_OK:
        return "QW35_OK";
    case QW35_ERR_INVALID_ARGUMENT:
        return "QW35_ERR_INVALID_ARGUMENT";
    default:
        return "QW35_ERR_UNKNOWN";
    }
}
