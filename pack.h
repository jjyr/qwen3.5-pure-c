#ifndef QW35_PACK_H
#define QW35_PACK_H

#include "model_config.h"
#include "qw35.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QW35_PACK_MAGIC = 0x515733355041434Bull,
};

typedef enum qw35_pack_section_kind_e {
    QW35_PACK_SECTION_METADATA = 1,
    QW35_PACK_SECTION_TENSOR_TABLE = 2,
    QW35_PACK_SECTION_TENSOR_DATA = 3,
    QW35_PACK_SECTION_TOKENIZER = 4,
    QW35_PACK_SECTION_CHAT_TEMPLATE = 5,
} qw35_pack_section_kind_t;

typedef enum qw35_pack_tensor_dtype_e {
    QW35_PACK_TENSOR_DTYPE_F32 = 1,
} qw35_pack_tensor_dtype_t;

typedef enum qw35_pack_storage_kind_e {
    QW35_PACK_STORAGE_NONE = 0,
    QW35_PACK_STORAGE_MALLOC = 1,
    QW35_PACK_STORAGE_MMAP = 2,
} qw35_pack_storage_kind_t;

typedef struct qw35_pack_header_s {
    uint64_t magic;
    uint64_t version;
    uint64_t tensor_count;
    uint64_t section_count;
} qw35_pack_header_t;

typedef struct qw35_pack_section_s {
    uint32_t kind;
    uint32_t reserved;
    uint64_t offset;
    uint64_t size;
} qw35_pack_section_t;

typedef struct qw35_pack_metadata_s {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel_dim;
    uint32_t full_attention_interval;
    uint32_t max_position_embeddings;
    float partial_rotary_factor;
    uint32_t tie_word_embeddings;
    uint32_t attn_output_gate;
    uint32_t mamba_ssm_fp32;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t unk_token_id;
    uint32_t reserved[8];
    uint32_t layer_types[64];
} qw35_pack_metadata_t;

typedef struct qw35_pack_tensor_entry_s {
    char name[64];
    uint32_t dtype;
    uint32_t rank;
    uint64_t dims[4];
    uint64_t data_offset;
    uint64_t data_size;
} qw35_pack_tensor_entry_t;

typedef struct qw35_pack_file_s {
    uint8_t *data;
    size_t size;
    qw35_pack_storage_kind_t storage_kind;
    void *mapping_base;
    size_t mapping_size;
    size_t page_size;
    qw35_pack_header_t header;
    const qw35_pack_section_t *sections;
    const qw35_pack_tensor_entry_t *tensors;
    size_t tensor_count;
    const uint8_t *tensor_data;
    size_t tensor_data_size;
} qw35_pack_file_t;

qw35_status_t qw35_pack_read_header(const char *path, qw35_pack_header_t *out);
qw35_status_t qw35_pack_load(const char *path, qw35_pack_file_t *out);
void qw35_pack_close(qw35_pack_file_t *pack);
const qw35_pack_section_t *qw35_pack_find_section(
    const qw35_pack_file_t *pack, qw35_pack_section_kind_t kind);
const void *qw35_pack_section_data(
    const qw35_pack_file_t *pack, const qw35_pack_section_t *section);
const qw35_pack_tensor_entry_t *qw35_pack_find_tensor(
    const qw35_pack_file_t *pack, const char *name);
const void *qw35_pack_tensor_data(
    const qw35_pack_file_t *pack, const qw35_pack_tensor_entry_t *tensor);
void qw35_pack_metadata_to_config(
    const qw35_pack_metadata_t *metadata, qw35_model_config_t *config);

#ifdef __cplusplus
}
#endif

#endif
