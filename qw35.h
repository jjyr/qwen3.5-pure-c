#ifndef QW35_QW35_H
#define QW35_QW35_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qw35_status_e {
    QW35_OK = 0,
    QW35_ERR_INVALID_ARGUMENT = 1,
} qw35_status_t;

const char *qw35_version_string(void);
const char *qw35_status_string(qw35_status_t status);

#ifdef __cplusplus
}
#endif

#endif
