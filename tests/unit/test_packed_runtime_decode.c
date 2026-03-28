#include "qw35/pack.h"
#include "qw35/session.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    QW35_TEST_PACK_MAGIC = 0x515733355041434Bull,
    QW35_TEST_SECTION_METADATA = 1,
    QW35_TEST_SECTION_TENSOR_TABLE = 2,
    QW35_TEST_SECTION_TENSOR_DATA = 3,
    QW35_TEST_SECTION_TOKENIZER = 4,
    QW35_TEST_SECTION_CHAT_TEMPLATE = 5,
    QW35_TEST_TENSOR_F32 = 1,
};

typedef struct qw35_test_section_s {
    uint32_t kind;
    uint32_t reserved;
    uint64_t offset;
    uint64_t size;
} qw35_test_section_t;

typedef struct qw35_test_metadata_s {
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
} qw35_test_metadata_t;

typedef struct qw35_test_tensor_entry_s {
    char name[64];
    uint32_t dtype;
    uint32_t rank;
    uint64_t dims[4];
    uint64_t data_offset;
    uint64_t data_size;
} qw35_test_tensor_entry_t;

static int qw35_write_sectioned_pack(const char *path) {
    static const float embedding[8] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    };
    static const float final_norm_weight[2] = {0.0f, 0.0f};
    static const float lm_head[8] = {
        0.0f, 0.0f,
        0.0f, 0.0f,
        2.0f, 0.0f,
        0.0f, 1.0f,
    };
    static const char tokenizer_blob[] =
        "QW35TOK1\n"
        "vocab_size 4\n"
        "merge_count 0\n"
        "0\t<unk>\n"
        "1\thello\n"
        "2\tworld\n"
        "3\t!\n";
    static const char chat_blob[] = "";
    qw35_test_metadata_t metadata;
    qw35_test_tensor_entry_t tensors[3];
    qw35_test_section_t sections[5];
    FILE *fp;
    uint64_t section_table_offset;
    uint64_t metadata_offset;
    uint64_t tensor_table_offset;
    uint64_t tensor_data_offset;
    uint64_t tokenizer_offset;
    uint64_t chat_offset;
    uint64_t cursor;
    size_t i;

    memset(&metadata, 0, sizeof(metadata));
    metadata.vocab_size = 4;
    metadata.hidden_size = 2;
    metadata.intermediate_size = 4;
    metadata.num_attention_heads = 1;
    metadata.num_key_value_heads = 1;
    metadata.head_dim = 2;
    metadata.linear_num_key_heads = 1;
    metadata.linear_num_value_heads = 1;
    metadata.linear_key_head_dim = 1;
    metadata.linear_value_head_dim = 1;
    metadata.linear_conv_kernel_dim = 2;
    metadata.full_attention_interval = 4;
    metadata.max_position_embeddings = 32;
    metadata.partial_rotary_factor = 0.25f;
    metadata.tie_word_embeddings = 1;
    metadata.attn_output_gate = 1;
    metadata.mamba_ssm_fp32 = 1;
    metadata.unk_token_id = 0;
    metadata.eos_token_id = 2;

    memset(tensors, 0, sizeof(tensors));
    memcpy(tensors[0].name, "embedding", 10);
    tensors[0].dtype = QW35_TEST_TENSOR_F32;
    tensors[0].rank = 2;
    tensors[0].dims[0] = 4;
    tensors[0].dims[1] = 2;
    tensors[0].data_offset = 0;
    tensors[0].data_size = sizeof(embedding);

    memcpy(tensors[1].name, "final_norm.weight", 18);
    tensors[1].dtype = QW35_TEST_TENSOR_F32;
    tensors[1].rank = 1;
    tensors[1].dims[0] = 2;
    tensors[1].data_offset = tensors[0].data_offset + tensors[0].data_size;
    tensors[1].data_size = sizeof(final_norm_weight);

    memcpy(tensors[2].name, "lm_head", 8);
    tensors[2].dtype = QW35_TEST_TENSOR_F32;
    tensors[2].rank = 2;
    tensors[2].dims[0] = 4;
    tensors[2].dims[1] = 2;
    tensors[2].data_offset = tensors[1].data_offset + tensors[1].data_size;
    tensors[2].data_size = sizeof(lm_head);

    section_table_offset = sizeof(uint64_t) * 4U;
    metadata_offset = section_table_offset + sizeof(sections);
    tensor_table_offset = metadata_offset + sizeof(metadata);
    tensor_data_offset = tensor_table_offset + sizeof(tensors);
    tokenizer_offset = tensor_data_offset + sizeof(embedding) + sizeof(final_norm_weight) + sizeof(lm_head);
    chat_offset = tokenizer_offset + sizeof(tokenizer_blob) - 1U;

    memset(sections, 0, sizeof(sections));
    sections[0].kind = QW35_TEST_SECTION_METADATA;
    sections[0].offset = metadata_offset;
    sections[0].size = sizeof(metadata);
    sections[1].kind = QW35_TEST_SECTION_TENSOR_TABLE;
    sections[1].offset = tensor_table_offset;
    sections[1].size = sizeof(tensors);
    sections[2].kind = QW35_TEST_SECTION_TENSOR_DATA;
    sections[2].offset = tensor_data_offset;
    sections[2].size = sizeof(embedding) + sizeof(final_norm_weight) + sizeof(lm_head);
    sections[3].kind = QW35_TEST_SECTION_TOKENIZER;
    sections[3].offset = tokenizer_offset;
    sections[3].size = sizeof(tokenizer_blob) - 1U;
    sections[4].kind = QW35_TEST_SECTION_CHAT_TEMPLATE;
    sections[4].offset = chat_offset;
    sections[4].size = 0;

    fp = fopen(path, "wb");
    if (fp == NULL) {
        return 0;
    }

    assert(fwrite(&(uint64_t){QW35_TEST_PACK_MAGIC}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){1}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){3}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){5}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(sections, sizeof(sections), 1, fp) == 1);
    assert(fwrite(&metadata, sizeof(metadata), 1, fp) == 1);
    assert(fwrite(tensors, sizeof(tensors), 1, fp) == 1);
    assert(fwrite(embedding, sizeof(embedding), 1, fp) == 1);
    assert(fwrite(final_norm_weight, sizeof(final_norm_weight), 1, fp) == 1);
    assert(fwrite(lm_head, sizeof(lm_head), 1, fp) == 1);
    assert(fwrite(tokenizer_blob, sizeof(tokenizer_blob) - 1U, 1, fp) == 1);

    cursor = (uint64_t)ftell(fp);
    for (i = 0; i < (size_t)(chat_offset - cursor); ++i) {
        fputc(0, fp);
    }

    fclose(fp);
    return 1;
}

int main(void) {
    const char *path = "/tmp/sectioned_runtime_model.qw35";
    qw35_pack_file_t pack = {0};
    qw35_session_t session = {0};

    assert(qw35_write_sectioned_pack(path));
    assert(qw35_pack_load(path, &pack) == QW35_OK);
    assert(qw35_pack_find_section(&pack, QW35_PACK_SECTION_METADATA) != NULL);
    assert(qw35_pack_find_section(&pack, QW35_PACK_SECTION_TOKENIZER) != NULL);
    assert(qw35_pack_find_tensor(&pack, "embedding") != NULL);
    assert(qw35_pack_find_tensor(&pack, "lm_head") != NULL);
    qw35_pack_close(&pack);
    assert(qw35_session_open(path, &session) == QW35_OK);
    assert(qw35_session_prefill_text(&session, "hello") == QW35_OK);
    assert(qw35_session_decode_next(&session) == 2);
    qw35_session_close(&session);
    return 0;
}
