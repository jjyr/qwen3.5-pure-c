#include "qw35/qw35.h"

#include <assert.h>
#include <string.h>

int main(void) {
    assert(strcmp(qw35_version_string(), "0.1.0") == 0);
    assert(strcmp(qw35_status_string(QW35_OK), "QW35_OK") == 0);
    return 0;
}
