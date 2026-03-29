#include "backend.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <mutex>

typedef struct qw35_metal_runtime_s {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    int ready;
} qw35_metal_runtime_t;

typedef struct qw35_metal_prefill_scope_s {
    id<MTLBuffer> input_buffer;
    size_t input_capacity;
    id<MTLBuffer> gate_buffer;
    size_t gate_capacity;
    id<MTLBuffer> up_buffer;
    size_t up_capacity;
} qw35_metal_prefill_scope_t;

typedef struct qw35_metal_context_s {
    const qw35_metal_runtime_t *runtime;
    NSMutableDictionary *weight_buffers;
    NSMutableDictionary *matmul_kernels;
    id<MTLBuffer> staging_input;
    size_t staging_input_capacity;
    id<MTLBuffer> staging_output;
    size_t staging_output_capacity;
    const void *mapping_base;
    size_t mapping_size;
    size_t page_size;
    qw35_metal_prefill_scope_t prefill_scope;
} qw35_metal_context_t;

static qw35_metal_runtime_t g_qw35_metal_runtime = {};
static std::once_flag g_qw35_metal_once;

extern "C" bool qw35_backend_metal_use_gemv_default(void) {
    const char *value = getenv("QW35_METAL_GEMV");

    return value != NULL && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
}

extern "C" bool qw35_backend_metal_use_gemm_nt(size_t m, size_t n, size_t k) {
    const char *value = getenv("QW35_METAL_GEMM_NT");

    if (value != NULL && value[0] != '\0') {
        return !(value[0] == '0' && value[1] == '\0');
    }
    if (m < 24U || k == 0U) {
        return false;
    }
    if (k > SIZE_MAX / 3U) {
        return false;
    }
    return n >= 3U * k;
}

extern "C" bool qw35_backend_metal_can_alias_bytes(const void *ptr, size_t bytes, size_t page_size) {
    uintptr_t address;

    if (ptr == NULL || bytes == 0U || page_size == 0U) {
        return false;
    }

    address = (uintptr_t)ptr;
    return address % (uintptr_t)page_size == 0U && bytes % page_size == 0U;
}

extern "C" bool qw35_backend_metal_alias_mapped_range(
    const void *mapping_base,
    size_t mapping_size,
    const void *ptr,
    size_t bytes,
    size_t page_size,
    const void **out_alias_base,
    size_t *out_alias_length,
    size_t *out_alias_offset) {
    uintptr_t mapping_begin;
    uintptr_t mapping_end;
    uintptr_t ptr_begin;
    uintptr_t ptr_end;
    uintptr_t alias_begin;
    size_t alias_offset;
    size_t alias_length;
    size_t rounded;

    if (mapping_base == NULL || ptr == NULL || bytes == 0U || page_size == 0U ||
        out_alias_base == NULL || out_alias_length == NULL || out_alias_offset == NULL) {
        return false;
    }

    mapping_begin = (uintptr_t)mapping_base;
    ptr_begin = (uintptr_t)ptr;
    if (mapping_begin % (uintptr_t)page_size != 0U || ptr_begin < mapping_begin) {
        return false;
    }
    if (mapping_size > (size_t)(UINTPTR_MAX - mapping_begin)) {
        return false;
    }
    mapping_end = mapping_begin + mapping_size;
    if (bytes > (size_t)(UINTPTR_MAX - ptr_begin)) {
        return false;
    }
    ptr_end = ptr_begin + bytes;
    if (ptr_end > mapping_end) {
        return false;
    }

    alias_begin = ptr_begin - (ptr_begin % (uintptr_t)page_size);
    alias_offset = (size_t)(ptr_begin - alias_begin);
    if (alias_offset > SIZE_MAX - bytes) {
        return false;
    }
    rounded = alias_offset + bytes;
    if (rounded > SIZE_MAX - (page_size - 1U)) {
        return false;
    }
    alias_length = ((rounded + page_size - 1U) / page_size) * page_size;
    if (alias_begin < mapping_begin || alias_length > (size_t)(mapping_end - alias_begin)) {
        return false;
    }

    *out_alias_base = (const void *)alias_begin;
    *out_alias_length = alias_length;
    *out_alias_offset = alias_offset;
    return true;
}

static double qw35_backend_profile_start(const qw35_backend_t *backend) {
    if (backend == NULL || backend->profile == NULL || !backend->profile->enabled) {
        return 0.0;
    }
    return qw35_profile_now_seconds();
}

static void qw35_backend_profile_finish(
    const qw35_backend_t *backend,
    qw35_profile_backend_bucket_t bucket,
    double start_time) {
    if (backend == NULL || backend->profile == NULL || !backend->profile->enabled || start_time == 0.0) {
        return;
    }
    qw35_profile_add_backend(backend->profile, bucket, qw35_profile_now_seconds() - start_time);
}

static void qw35_backend_profile_add_metal(
    const qw35_backend_t *backend,
    qw35_profile_metal_bucket_t bucket,
    double seconds) {
    if (backend == NULL || backend->profile == NULL || !backend->profile->enabled || seconds < 0.0) {
        return;
    }
    qw35_profile_add_metal(backend->profile, bucket, seconds);
}

static void qw35_metal_fallback_gemm_f32_nt(
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        (int)m,
        (int)n,
        (int)k,
        1.0f,
        a,
        (int)k,
        b,
        (int)k,
        0.0f,
        c,
        (int)n);
}

static void qw35_metal_fallback_gemv_f32(
    const float *a, const float *x, float *y, size_t m, size_t k) {
    cblas_sgemv(
        CblasRowMajor,
        CblasNoTrans,
        (int)m,
        (int)k,
        1.0f,
        a,
        (int)k,
        x,
        1,
        0.0f,
        y,
        1);
}

static void qw35_metal_bootstrap(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue;

        if (device == nil || !MPSSupportsMTLDevice(device)) {
            return;
        }

        queue = [device newCommandQueue];
        if (queue == nil) {
            return;
        }

        g_qw35_metal_runtime.device = device;
        g_qw35_metal_runtime.queue = queue;
        g_qw35_metal_runtime.ready = 1;
    }
}

static const qw35_metal_runtime_t *qw35_metal_runtime(void) {
    std::call_once(g_qw35_metal_once, qw35_metal_bootstrap);
    return g_qw35_metal_runtime.ready ? &g_qw35_metal_runtime : NULL;
}

static size_t qw35_metal_round_capacity(size_t need) {
    size_t capacity = 4096U;

    if (need == 0U) {
        return 0U;
    }
    while (capacity < need && capacity <= SIZE_MAX / 2U) {
        capacity *= 2U;
    }
    if (capacity < need) {
        capacity = need;
    }
    return capacity;
}

static id<MTLBuffer> qw35_metal_ensure_staging_buffer(
    const qw35_metal_runtime_t *runtime,
    id<MTLBuffer> *slot,
    size_t *capacity,
    size_t need) {
    id<MTLBuffer> replacement;

    if (runtime == NULL || slot == nil || capacity == NULL || need == 0U) {
        return nil;
    }
    if (*slot != nil && *capacity >= need) {
        return *slot;
    }

    replacement = [runtime->device newBufferWithLength:qw35_metal_round_capacity(need)
                                               options:MTLResourceStorageModeShared];
    if (replacement == nil) {
        return nil;
    }

    if (*slot != nil) {
        [*slot release];
    }
    *slot = replacement;
    *capacity = (size_t)[replacement length];
    return replacement;
}

static void qw35_metal_release_scope_buffer(id<MTLBuffer> *slot, size_t *capacity) {
    if (slot == NULL || capacity == NULL) {
        return;
    }
    if (*slot != nil) {
        [*slot release];
        *slot = nil;
    }
    *capacity = 0U;
}

static void qw35_metal_release_prefill_scope(qw35_metal_prefill_scope_t *scope) {
    if (scope == NULL) {
        return;
    }
    qw35_metal_release_scope_buffer(&scope->input_buffer, &scope->input_capacity);
    qw35_metal_release_scope_buffer(&scope->gate_buffer, &scope->gate_capacity);
    qw35_metal_release_scope_buffer(&scope->up_buffer, &scope->up_capacity);
}

static id<MTLBuffer> qw35_metal_get_weight_buffer(
    qw35_metal_context_t *ctx,
    const float *weights,
    size_t bytes,
    NSUInteger *out_offset) {
    NSNumber *key;
    NSDictionary *entry;
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0U;

    if (ctx == NULL || weights == NULL || bytes == 0U || out_offset == NULL) {
        return nil;
    }

    key = [NSNumber numberWithUnsignedLongLong:(unsigned long long)(uintptr_t)weights];
    entry = (NSDictionary *)[ctx->weight_buffers objectForKey:key];
    if (entry != nil) {
        *out_offset = (NSUInteger)[[entry objectForKey:@"offset"] unsignedLongLongValue];
        return (id<MTLBuffer>)[entry objectForKey:@"buffer"];
    }

    {
        const void *alias_base = NULL;
        size_t alias_length = 0U;
        size_t alias_offset = 0U;

        if (qw35_backend_metal_alias_mapped_range(
                ctx->mapping_base,
                ctx->mapping_size,
                weights,
                bytes,
                ctx->page_size,
                &alias_base,
                &alias_length,
                &alias_offset)) {
            buffer = [ctx->runtime->device newBufferWithBytesNoCopy:(void *)alias_base
                                                             length:alias_length
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            offset = (NSUInteger)alias_offset;
        }
    }
    if (buffer == nil && qw35_backend_metal_can_alias_bytes(weights, bytes, ctx->page_size)) {
        buffer = [ctx->runtime->device newBufferWithBytesNoCopy:(void *)weights
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    }
    if (buffer == nil) {
        buffer = [ctx->runtime->device newBufferWithBytes:weights
                                                   length:bytes
                                                  options:MTLResourceStorageModeShared];
        offset = 0U;
    }
    if (buffer == nil) {
        return nil;
    }

    [ctx->weight_buffers setObject:@{
        @"buffer": buffer,
        @"offset": [NSNumber numberWithUnsignedLongLong:(unsigned long long)offset],
    } forKey:key];
    [buffer release];
    entry = (NSDictionary *)[ctx->weight_buffers objectForKey:key];
    *out_offset = (NSUInteger)[[entry objectForKey:@"offset"] unsignedLongLongValue];
    return (id<MTLBuffer>)[entry objectForKey:@"buffer"];
}

static MPSMatrixMultiplication *qw35_metal_get_matmul_kernel(
    qw35_metal_context_t *ctx,
    BOOL transpose_left,
    BOOL transpose_right,
    NSUInteger result_rows,
    NSUInteger result_columns,
    NSUInteger interior_columns) {
    NSString *key;
    MPSMatrixMultiplication *kernel;

    if (ctx == NULL) {
        return nil;
    }

    key = [NSString stringWithFormat:@"%d:%d:%lu:%lu:%lu",
                                     transpose_left ? 1 : 0,
                                     transpose_right ? 1 : 0,
                                     (unsigned long)result_rows,
                                     (unsigned long)result_columns,
                                     (unsigned long)interior_columns];
    kernel = (MPSMatrixMultiplication *)[ctx->matmul_kernels objectForKey:key];
    if (kernel != nil) {
        return kernel;
    }

    kernel = [[MPSMatrixMultiplication alloc] initWithDevice:ctx->runtime->device
                                               transposeLeft:transpose_left
                                              transposeRight:transpose_right
                                                 resultRows:result_rows
                                              resultColumns:result_columns
                                            interiorColumns:interior_columns
                                                       alpha:1.0
                                                        beta:0.0];
    if (kernel == nil) {
        return nil;
    }

    [ctx->matmul_kernels setObject:kernel forKey:key];
    [kernel release];
    return (MPSMatrixMultiplication *)[ctx->matmul_kernels objectForKey:key];
}

static int qw35_metal_run_matrix_multiplication(
    qw35_metal_context_t *ctx,
    MPSMatrixMultiplication *kernel,
    id<MTLBuffer> left_buffer,
    NSUInteger left_offset,
    NSUInteger left_rows,
    NSUInteger left_columns,
    NSUInteger left_row_bytes,
    id<MTLBuffer> right_buffer,
    NSUInteger right_offset,
    NSUInteger right_rows,
    NSUInteger right_columns,
    NSUInteger right_row_bytes,
    id<MTLBuffer> output_buffer,
    NSUInteger output_offset,
    NSUInteger output_rows,
    NSUInteger output_columns,
    NSUInteger output_row_bytes);

static int qw35_metal_encode_matrix_multiplication(
    MPSMatrixMultiplication *kernel,
    id<MTLCommandBuffer> command_buffer,
    id<MTLBuffer> left_buffer,
    NSUInteger left_offset,
    NSUInteger left_rows,
    NSUInteger left_columns,
    NSUInteger left_row_bytes,
    id<MTLBuffer> right_buffer,
    NSUInteger right_offset,
    NSUInteger right_rows,
    NSUInteger right_columns,
    NSUInteger right_row_bytes,
    id<MTLBuffer> output_buffer,
    NSUInteger output_offset,
    NSUInteger output_rows,
    NSUInteger output_columns,
    NSUInteger output_row_bytes) {
    @autoreleasepool {
        MPSMatrixDescriptor *left_desc;
        MPSMatrixDescriptor *right_desc;
        MPSMatrixDescriptor *output_desc;
        MPSMatrix *left_matrix;
        MPSMatrix *right_matrix;
        MPSMatrix *output_matrix;

        if (kernel == nil || command_buffer == nil || left_buffer == nil || right_buffer == nil ||
            output_buffer == nil) {
            return 0;
        }

        left_desc = [MPSMatrixDescriptor matrixDescriptorWithRows:left_rows
                                                          columns:left_columns
                                                         rowBytes:left_row_bytes
                                                         dataType:MPSDataTypeFloat32];
        right_desc = [MPSMatrixDescriptor matrixDescriptorWithRows:right_rows
                                                           columns:right_columns
                                                          rowBytes:right_row_bytes
                                                          dataType:MPSDataTypeFloat32];
        output_desc = [MPSMatrixDescriptor matrixDescriptorWithRows:output_rows
                                                            columns:output_columns
                                                           rowBytes:output_row_bytes
                                                           dataType:MPSDataTypeFloat32];
        left_matrix = [[[MPSMatrix alloc] initWithBuffer:left_buffer
                                                  offset:left_offset
                                              descriptor:left_desc] autorelease];
        right_matrix = [[[MPSMatrix alloc] initWithBuffer:right_buffer
                                                   offset:right_offset
                                               descriptor:right_desc] autorelease];
        output_matrix = [[[MPSMatrix alloc] initWithBuffer:output_buffer
                                                    offset:output_offset
                                                descriptor:output_desc] autorelease];
        if (left_matrix == nil || right_matrix == nil || output_matrix == nil) {
            return 0;
        }

        [kernel encodeToCommandBuffer:command_buffer
                           leftMatrix:left_matrix
                          rightMatrix:right_matrix
                         resultMatrix:output_matrix];
        return 1;
    }
}

static int qw35_metal_run_matrix_multiplication(
    qw35_metal_context_t *ctx,
    MPSMatrixMultiplication *kernel,
    id<MTLBuffer> left_buffer,
    NSUInteger left_offset,
    NSUInteger left_rows,
    NSUInteger left_columns,
    NSUInteger left_row_bytes,
    id<MTLBuffer> right_buffer,
    NSUInteger right_offset,
    NSUInteger right_rows,
    NSUInteger right_columns,
    NSUInteger right_row_bytes,
    id<MTLBuffer> output_buffer,
    NSUInteger output_offset,
    NSUInteger output_rows,
    NSUInteger output_columns,
    NSUInteger output_row_bytes) {
    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer;

        if (ctx == NULL) {
            return 0;
        }

        command_buffer = [ctx->runtime->queue commandBuffer];
        if (command_buffer == nil ||
            !qw35_metal_encode_matrix_multiplication(
                kernel,
                command_buffer,
                left_buffer,
                left_offset,
                left_rows,
                left_columns,
                left_row_bytes,
                right_buffer,
                right_offset,
                right_rows,
                right_columns,
                right_row_bytes,
                output_buffer,
                output_offset,
                output_rows,
                output_columns,
                output_row_bytes)) {
            return 0;
        }
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        return command_buffer.status == MTLCommandBufferStatusCompleted;
    }
}

static qw35_metal_context_t *qw35_metal_context_from_backend(const qw35_backend_t *backend) {
    if (backend == NULL || backend->kind != QW35_BACKEND_METAL || backend->state == NULL) {
        return NULL;
    }
    return (qw35_metal_context_t *)backend->state;
}

extern "C" void qw35_backend_set_pack_mapping(
    qw35_backend_t *backend,
    const void *mapping_base,
    size_t mapping_size,
    size_t page_size) {
    qw35_metal_context_t *ctx = qw35_metal_context_from_backend(backend);

    if (ctx == NULL) {
        return;
    }
    ctx->mapping_base = mapping_base;
    ctx->mapping_size = mapping_size;
    if (page_size > 0U) {
        ctx->page_size = page_size;
    }
}

static void qw35_backend_destroy_metal(qw35_backend_t *backend) {
    qw35_metal_context_t *ctx = (qw35_metal_context_t *)backend->state;

    if (ctx == NULL) {
        return;
    }

    if (ctx->weight_buffers != nil) {
        [ctx->weight_buffers release];
    }
    if (ctx->matmul_kernels != nil) {
        [ctx->matmul_kernels release];
    }
    if (ctx->staging_input != nil) {
        [ctx->staging_input release];
    }
    if (ctx->staging_output != nil) {
        [ctx->staging_output release];
    }
    qw35_metal_release_prefill_scope(&ctx->prefill_scope);
    free(ctx);
    backend->state = NULL;
    backend->destroy = NULL;
}

static void qw35_metal_accelerate_gemm_f32_nt(
    const qw35_backend_t *backend,
    const float *a,
    const float *b,
    float *c,
    size_t m,
    size_t n,
    size_t k) {
    double op_start = qw35_backend_profile_start(backend);

    if (a == NULL || b == NULL || c == NULL || m == 0U || n == 0U || k == 0U) {
        return;
    }

    qw35_metal_fallback_gemm_f32_nt(a, b, c, m, n, k);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM_NT, op_start);
}

static void qw35_metal_gemm_f32_nt_experimental(
    const qw35_backend_t *backend,
    const float *a,
    const float *b,
    float *c,
    size_t m,
    size_t n,
    size_t k) {
    qw35_metal_context_t *ctx = qw35_metal_context_from_backend(backend);
    id<MTLBuffer> activation_buffer;
    id<MTLBuffer> weight_buffer;
    id<MTLBuffer> output_buffer;
    NSUInteger weight_offset = 0U;
    MPSMatrixMultiplication *kernel;
    size_t activation_bytes;
    size_t weight_bytes;
    size_t output_bytes;
    double op_start = qw35_backend_profile_start(backend);
    double start_time;

    if (a == NULL || b == NULL || c == NULL || m == 0U || n == 0U || k == 0U) {
        return;
    }
    if (ctx == NULL || m > NSUIntegerMax || n > NSUIntegerMax || k > NSUIntegerMax) {
        qw35_metal_fallback_gemm_f32_nt(a, b, c, m, n, k);
        return;
    }

    activation_bytes = m * k * sizeof(float);
    weight_bytes = n * k * sizeof(float);
    output_bytes = m * n * sizeof(float);
    activation_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &ctx->staging_input,
        &ctx->staging_input_capacity,
        activation_bytes);
    output_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &ctx->staging_output,
        &ctx->staging_output_capacity,
        output_bytes);
    weight_buffer = qw35_metal_get_weight_buffer(ctx, b, weight_bytes, &weight_offset);
    kernel = qw35_metal_get_matmul_kernel(ctx, NO, YES, (NSUInteger)m, (NSUInteger)n, (NSUInteger)k);

    if (activation_buffer == nil || output_buffer == nil || weight_buffer == nil || kernel == nil) {
        qw35_metal_fallback_gemm_f32_nt(a, b, c, m, n, k);
        return;
    }

    start_time = qw35_profile_now_seconds();
    memcpy([activation_buffer contents], a, activation_bytes);
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_COPY_IN, qw35_profile_now_seconds() - start_time);
    start_time = qw35_profile_now_seconds();
    if (!qw35_metal_run_matrix_multiplication(
            ctx,
            kernel,
            activation_buffer,
            0U,
            (NSUInteger)m,
            (NSUInteger)k,
            (NSUInteger)(k * sizeof(float)),
            weight_buffer,
            weight_offset,
            (NSUInteger)n,
            (NSUInteger)k,
            (NSUInteger)(k * sizeof(float)),
            output_buffer,
            0U,
            (NSUInteger)m,
            (NSUInteger)n,
            (NSUInteger)(n * sizeof(float)))) {
        qw35_metal_fallback_gemm_f32_nt(a, b, c, m, n, k);
        return;
    }
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_SYNC, qw35_profile_now_seconds() - start_time);

    start_time = qw35_profile_now_seconds();
    memcpy(c, [output_buffer contents], output_bytes);
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_COPY_OUT, qw35_profile_now_seconds() - start_time);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM_NT, op_start);
}

static void qw35_metal_gemm_f32_nt_auto(
    const qw35_backend_t *backend,
    const float *a,
    const float *b,
    float *c,
    size_t m,
    size_t n,
    size_t k) {
    if (qw35_backend_metal_use_gemm_nt(m, n, k)) {
        qw35_metal_gemm_f32_nt_experimental(backend, a, b, c, m, n, k);
        return;
    }
    qw35_metal_accelerate_gemm_f32_nt(backend, a, b, c, m, n, k);
}

static void qw35_metal_accelerate_gemv_f32(
    const qw35_backend_t *backend,
    const float *a,
    const float *x,
    float *y,
    size_t m,
    size_t k) {
    double op_start = qw35_backend_profile_start(backend);

    if (a == NULL || x == NULL || y == NULL || m == 0U || k == 0U) {
        return;
    }

    qw35_metal_fallback_gemv_f32(a, x, y, m, k);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV, op_start);
}

static void qw35_metal_gemv_f32_experimental(
    const qw35_backend_t *backend,
    const float *a,
    const float *x,
    float *y,
    size_t m,
    size_t k) {
    qw35_metal_context_t *ctx = qw35_metal_context_from_backend(backend);
    id<MTLBuffer> weight_buffer;
    id<MTLBuffer> vector_buffer;
    id<MTLBuffer> output_buffer;
    NSUInteger weight_offset = 0U;
    MPSMatrixMultiplication *kernel;
    size_t weight_bytes;
    size_t vector_bytes;
    size_t output_bytes;
    double op_start = qw35_backend_profile_start(backend);
    double start_time;

    if (a == NULL || x == NULL || y == NULL || m == 0U || k == 0U) {
        return;
    }
    if (ctx == NULL || m > NSUIntegerMax || k > NSUIntegerMax) {
        qw35_metal_fallback_gemv_f32(a, x, y, m, k);
        return;
    }

    weight_bytes = m * k * sizeof(float);
    vector_bytes = k * sizeof(float);
    output_bytes = m * sizeof(float);
    weight_buffer = qw35_metal_get_weight_buffer(ctx, a, weight_bytes, &weight_offset);
    vector_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &ctx->staging_input,
        &ctx->staging_input_capacity,
        vector_bytes);
    output_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &ctx->staging_output,
        &ctx->staging_output_capacity,
        output_bytes);
    kernel = qw35_metal_get_matmul_kernel(ctx, NO, NO, (NSUInteger)m, 1U, (NSUInteger)k);

    if (weight_buffer == nil || vector_buffer == nil || output_buffer == nil || kernel == nil) {
        qw35_metal_fallback_gemv_f32(a, x, y, m, k);
        return;
    }

    start_time = qw35_profile_now_seconds();
    memcpy([vector_buffer contents], x, vector_bytes);
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_COPY_IN, qw35_profile_now_seconds() - start_time);
    start_time = qw35_profile_now_seconds();
    if (!qw35_metal_run_matrix_multiplication(
            ctx,
            kernel,
            weight_buffer,
            weight_offset,
            (NSUInteger)m,
            (NSUInteger)k,
            (NSUInteger)(k * sizeof(float)),
            vector_buffer,
            0U,
            (NSUInteger)k,
            1U,
            (NSUInteger)sizeof(float),
            output_buffer,
            0U,
            (NSUInteger)m,
            1U,
            (NSUInteger)sizeof(float))) {
        qw35_metal_fallback_gemv_f32(a, x, y, m, k);
        return;
    }
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_SYNC, qw35_profile_now_seconds() - start_time);

    start_time = qw35_profile_now_seconds();
    memcpy(y, [output_buffer contents], output_bytes);
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_COPY_OUT, qw35_profile_now_seconds() - start_time);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV, op_start);
}

extern "C" qw35_status_t qw35_backend_metal_mlp_prefill_batch(
    const qw35_backend_t *backend,
    const float *input,
    size_t count,
    size_t input_dim,
    const float *gate_proj,
    const float *up_proj,
    size_t hidden_dim,
    const float *down_proj,
    size_t output_dim,
    float *output) {
    qw35_metal_context_t *ctx = qw35_metal_context_from_backend(backend);
    qw35_metal_prefill_scope_t *scope;
    id<MTLBuffer> gate_weight_buffer;
    id<MTLBuffer> up_weight_buffer;
    MPSMatrixMultiplication *proj_kernel;
    id<MTLCommandBuffer> command_buffer;
    NSUInteger gate_weight_offset = 0U;
    NSUInteger up_weight_offset = 0U;
    size_t input_bytes;
    size_t hidden_bytes;
    size_t gate_weight_bytes;
    float *gate_ptr;
    float *up_ptr;
    double start_time;
    double sync_seconds;
    size_t i;

    if (ctx == NULL || input == NULL || gate_proj == NULL || up_proj == NULL || down_proj == NULL ||
        output == NULL || count <= 1U || input_dim == 0U || hidden_dim == 0U || output_dim == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (count > SIZE_MAX / input_dim ||
        count > SIZE_MAX / hidden_dim ||
        count > SIZE_MAX / output_dim ||
        hidden_dim > SIZE_MAX / input_dim ||
        output_dim > SIZE_MAX / hidden_dim) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (count > NSUIntegerMax || input_dim > NSUIntegerMax || hidden_dim > NSUIntegerMax || output_dim > NSUIntegerMax) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    scope = &ctx->prefill_scope;
    input_bytes = count * input_dim * sizeof(float);
    hidden_bytes = count * hidden_dim * sizeof(float);
    gate_weight_bytes = hidden_dim * input_dim * sizeof(float);
    scope->input_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &scope->input_buffer,
        &scope->input_capacity,
        input_bytes);
    scope->gate_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &scope->gate_buffer,
        &scope->gate_capacity,
        hidden_bytes);
    scope->up_buffer = qw35_metal_ensure_staging_buffer(
        ctx->runtime,
        &scope->up_buffer,
        &scope->up_capacity,
        hidden_bytes);
    gate_weight_buffer = qw35_metal_get_weight_buffer(ctx, gate_proj, gate_weight_bytes, &gate_weight_offset);
    up_weight_buffer = qw35_metal_get_weight_buffer(ctx, up_proj, gate_weight_bytes, &up_weight_offset);
    proj_kernel = qw35_metal_get_matmul_kernel(ctx, NO, YES, (NSUInteger)count, (NSUInteger)hidden_dim, (NSUInteger)input_dim);

    if (scope->input_buffer == nil || scope->gate_buffer == nil || scope->up_buffer == nil ||
        gate_weight_buffer == nil || up_weight_buffer == nil || proj_kernel == nil) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    start_time = qw35_profile_now_seconds();
    memcpy([scope->input_buffer contents], input, input_bytes);
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_COPY_IN, qw35_profile_now_seconds() - start_time);

    command_buffer = [ctx->runtime->queue commandBuffer];
    if (command_buffer == nil ||
        !qw35_metal_encode_matrix_multiplication(
            proj_kernel,
            command_buffer,
            scope->input_buffer,
            0U,
            (NSUInteger)count,
            (NSUInteger)input_dim,
            (NSUInteger)(input_dim * sizeof(float)),
            gate_weight_buffer,
            gate_weight_offset,
            (NSUInteger)hidden_dim,
            (NSUInteger)input_dim,
            (NSUInteger)(input_dim * sizeof(float)),
            scope->gate_buffer,
            0U,
            (NSUInteger)count,
            (NSUInteger)hidden_dim,
            (NSUInteger)(hidden_dim * sizeof(float))) ||
        !qw35_metal_encode_matrix_multiplication(
            proj_kernel,
            command_buffer,
            scope->input_buffer,
            0U,
            (NSUInteger)count,
            (NSUInteger)input_dim,
            (NSUInteger)(input_dim * sizeof(float)),
            up_weight_buffer,
            up_weight_offset,
            (NSUInteger)hidden_dim,
            (NSUInteger)input_dim,
            (NSUInteger)(input_dim * sizeof(float)),
            scope->up_buffer,
            0U,
            (NSUInteger)count,
            (NSUInteger)hidden_dim,
            (NSUInteger)(hidden_dim * sizeof(float)))) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    start_time = qw35_profile_now_seconds();
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if (command_buffer.status != MTLCommandBufferStatusCompleted) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    sync_seconds = qw35_profile_now_seconds() - start_time;
    qw35_backend_profile_add_metal(backend, QW35_PROFILE_METAL_SYNC, sync_seconds);
    if (backend != NULL && backend->profile != NULL && backend->profile->enabled) {
        qw35_profile_add_backend(backend->profile, QW35_PROFILE_BACKEND_GEMM_NT, sync_seconds * 0.5);
        qw35_profile_add_backend(backend->profile, QW35_PROFILE_BACKEND_GEMM_NT, sync_seconds * 0.5);
    }

    gate_ptr = (float *)[scope->gate_buffer contents];
    up_ptr = (float *)[scope->up_buffer contents];
    if (gate_ptr == NULL || up_ptr == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (backend->ops.silu_f32 != NULL) {
        backend->ops.silu_f32(backend, gate_ptr, gate_ptr, count * hidden_dim);
    } else {
        for (i = 0; i < count * hidden_dim; ++i) {
            gate_ptr[i] = gate_ptr[i] / (1.0f + expf(-gate_ptr[i]));
        }
    }
    if (backend->ops.mul_f32 != NULL) {
        backend->ops.mul_f32(backend, gate_ptr, up_ptr, gate_ptr, count * hidden_dim);
    } else {
        for (i = 0; i < count * hidden_dim; ++i) {
            gate_ptr[i] *= up_ptr[i];
        }
    }
    backend->ops.gemm_f32_nt(backend, gate_ptr, down_proj, output, count, output_dim, hidden_dim);
    return QW35_OK;
}

extern "C" qw35_status_t qw35_backend_init_metal(qw35_backend_t *backend) {
    qw35_metal_context_t *ctx;
    const qw35_metal_runtime_t *runtime = qw35_metal_runtime();
    long page_size;

    if (backend == NULL || runtime == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (backend->state != NULL || backend->destroy != NULL) {
        qw35_backend_destroy(backend);
    }

    ctx = (qw35_metal_context_t *)calloc(1U, sizeof(*ctx));
    if (ctx == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    ctx->runtime = runtime;
    page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0L) {
        ctx->page_size = (size_t)page_size;
    }
    ctx->weight_buffers = [[NSMutableDictionary alloc] init];
    ctx->matmul_kernels = [[NSMutableDictionary alloc] init];
    if (ctx->weight_buffers == nil || ctx->matmul_kernels == nil) {
        if (ctx->weight_buffers != nil) {
            [ctx->weight_buffers release];
        }
        if (ctx->matmul_kernels != nil) {
            [ctx->matmul_kernels release];
        }
        free(ctx);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    qw35_backend_init_accelerate(backend);
    backend->kind = QW35_BACKEND_METAL;
    backend->state = ctx;
    backend->destroy = qw35_backend_destroy_metal;
    backend->ops.gemm_f32_nt = qw35_metal_gemm_f32_nt_auto;
    backend->ops.gemv_f32 = qw35_backend_metal_use_gemv_default()
        ? qw35_metal_gemv_f32_experimental
        : qw35_metal_accelerate_gemv_f32;
    return QW35_OK;
}

extern "C" bool qw35_backend_metal_available(void) {
    return qw35_metal_runtime() != NULL;
}
