#include "qw35/backend.h"

#import <Metal/Metal.h>

extern "C" bool qw35_backend_metal_available(void) {
    return MTLCreateSystemDefaultDevice() != nil;
}
