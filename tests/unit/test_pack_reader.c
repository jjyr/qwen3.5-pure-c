#include "qw35/pack.h"

#include <assert.h>
#include <stdio.h>

int main(void) {
    FILE *fp = fopen("/tmp/minimal.qw35", "wb");
    assert(fp != NULL);

    {
        uint64_t header[4] = {
            0x515733355041434Bull,
            1ull,
            0ull,
            0ull,
        };
        assert(fwrite(header, sizeof(header), 1, fp) == 1);
    }

    fclose(fp);

    {
        qw35_pack_header_t out = {0};
        assert(qw35_pack_read_header("/tmp/minimal.qw35", &out) == QW35_OK);
        assert(out.version == 1);
    }

    return 0;
}
