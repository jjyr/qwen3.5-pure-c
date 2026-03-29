#include "session.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    QW35_TEST_PACK_MAGIC2 = 0x515733355041434Bull,
    QW35_TEST_SECTION_METADATA2 = 1,
    QW35_TEST_SECTION_TENSOR_TABLE2 = 2,
    QW35_TEST_SECTION_TENSOR_DATA2 = 3,
    QW35_TEST_SECTION_TOKENIZER2 = 4,
    QW35_TEST_SECTION_CHAT_TEMPLATE2 = 5,
    QW35_TEST_TENSOR_F322 = 1,
    QW35_TEST_LAYER_FULL2 = 1,
};

typedef struct qw35_test_section2_s {
    uint32_t kind;
    uint32_t reserved;
    uint64_t offset;
    uint64_t size;
} qw35_test_section2_t;

typedef struct qw35_test_metadata2_s {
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
} qw35_test_metadata2_t;

typedef struct qw35_test_tensor_entry2_s {
    char name[64];
    uint32_t dtype;
    uint32_t rank;
    uint64_t dims[4];
    uint64_t data_offset;
    uint64_t data_size;
} qw35_test_tensor_entry2_t;

static void qw35_fill_tensor(
    qw35_test_tensor_entry2_t *tensor,
    const char *name,
    uint32_t rank,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t data_offset,
    uint64_t data_size) {
    memset(tensor, 0, sizeof(*tensor));
    memcpy(tensor->name, name, strlen(name) + 1U);
    tensor->dtype = QW35_TEST_TENSOR_F322;
    tensor->rank = rank;
    tensor->dims[0] = dim0;
    tensor->dims[1] = dim1;
    tensor->data_offset = data_offset;
    tensor->data_size = data_size;
}

static int qw35_write_full_layer_pack(const char *path) {
    static const float embedding[8] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    };
    static const float zero_vec2[2] = {0.0f, 0.0f};
    static const float q_proj[8] = {
        0.0f, 0.0f,
        0.0f, 0.0f,
        8.0f, 0.0f,
        8.0f, 0.0f,
    };
    static const float k_proj[4] = {
        0.0f, 0.0f,
        0.0f, 0.0f,
    };
    static const float v_proj[4] = {
        0.0f, 0.0f,
        2.0f, 0.0f,
    };
    static const float o_proj[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    static const float zero_mat_2x2[4] = {
        0.0f, 0.0f,
        0.0f, 0.0f,
    };
    static const float lm_head[8] = {
        0.0f, 0.0f,
        0.0f, 0.0f,
        1.5f, 0.0f,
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
    qw35_test_metadata2_t metadata;
    qw35_test_tensor_entry2_t tensors[14];
    qw35_test_section2_t sections[5];
    FILE *fp;
    uint64_t cursor;
    uint64_t section_table_offset;
    uint64_t metadata_offset;
    uint64_t tensor_table_offset;
    uint64_t tensor_data_offset;
    uint64_t tokenizer_offset;
    uint64_t chat_offset;
    size_t i;

    memset(&metadata, 0, sizeof(metadata));
    metadata.vocab_size = 4;
    metadata.hidden_size = 2;
    metadata.intermediate_size = 2;
    metadata.num_hidden_layers = 1;
    metadata.num_attention_heads = 1;
    metadata.num_key_value_heads = 1;
    metadata.head_dim = 2;
    metadata.linear_num_key_heads = 1;
    metadata.linear_num_value_heads = 1;
    metadata.linear_key_head_dim = 1;
    metadata.linear_value_head_dim = 1;
    metadata.linear_conv_kernel_dim = 2;
    metadata.full_attention_interval = 1;
    metadata.max_position_embeddings = 32;
    metadata.partial_rotary_factor = 1.0f;
    metadata.tie_word_embeddings = 1;
    metadata.attn_output_gate = 1;
    metadata.mamba_ssm_fp32 = 1;
    metadata.unk_token_id = 0;
    metadata.eos_token_id = 2;
    metadata.layer_types[0] = QW35_TEST_LAYER_FULL2;

    cursor = 0;
    qw35_fill_tensor(&tensors[0], "embedding", 2, 4, 2, cursor, sizeof(embedding));
    cursor += sizeof(embedding);
    qw35_fill_tensor(&tensors[1], "layers.0.attn_norm.weight", 1, 2, 0, cursor, sizeof(zero_vec2));
    cursor += sizeof(zero_vec2);
    qw35_fill_tensor(&tensors[2], "layers.0.full.q_proj", 2, 4, 2, cursor, sizeof(q_proj));
    cursor += sizeof(q_proj);
    qw35_fill_tensor(&tensors[3], "layers.0.full.k_proj", 2, 2, 2, cursor, sizeof(k_proj));
    cursor += sizeof(k_proj);
    qw35_fill_tensor(&tensors[4], "layers.0.full.v_proj", 2, 2, 2, cursor, sizeof(v_proj));
    cursor += sizeof(v_proj);
    qw35_fill_tensor(&tensors[5], "layers.0.full.o_proj", 2, 2, 2, cursor, sizeof(o_proj));
    cursor += sizeof(o_proj);
    qw35_fill_tensor(&tensors[6], "layers.0.full.q_norm.weight", 1, 2, 0, cursor, sizeof(zero_vec2));
    cursor += sizeof(zero_vec2);
    qw35_fill_tensor(&tensors[7], "layers.0.full.k_norm.weight", 1, 2, 0, cursor, sizeof(zero_vec2));
    cursor += sizeof(zero_vec2);
    qw35_fill_tensor(&tensors[8], "layers.0.mlp_norm.weight", 1, 2, 0, cursor, sizeof(zero_vec2));
    cursor += sizeof(zero_vec2);
    qw35_fill_tensor(&tensors[9], "layers.0.mlp.gate_proj", 2, 2, 2, cursor, sizeof(zero_mat_2x2));
    cursor += sizeof(zero_mat_2x2);
    qw35_fill_tensor(&tensors[10], "layers.0.mlp.up_proj", 2, 2, 2, cursor, sizeof(zero_mat_2x2));
    cursor += sizeof(zero_mat_2x2);
    qw35_fill_tensor(&tensors[11], "layers.0.mlp.down_proj", 2, 2, 2, cursor, sizeof(zero_mat_2x2));
    cursor += sizeof(zero_mat_2x2);
    qw35_fill_tensor(&tensors[12], "final_norm.weight", 1, 2, 0, cursor, sizeof(zero_vec2));
    cursor += sizeof(zero_vec2);
    qw35_fill_tensor(&tensors[13], "lm_head", 2, 4, 2, cursor, sizeof(lm_head));
    cursor += sizeof(lm_head);

    section_table_offset = sizeof(uint64_t) * 4U;
    metadata_offset = section_table_offset + sizeof(sections);
    tensor_table_offset = metadata_offset + sizeof(metadata);
    tensor_data_offset = tensor_table_offset + sizeof(tensors);
    tokenizer_offset = tensor_data_offset + cursor;
    chat_offset = tokenizer_offset + sizeof(tokenizer_blob) - 1U;

    memset(sections, 0, sizeof(sections));
    sections[0].kind = QW35_TEST_SECTION_METADATA2;
    sections[0].offset = metadata_offset;
    sections[0].size = sizeof(metadata);
    sections[1].kind = QW35_TEST_SECTION_TENSOR_TABLE2;
    sections[1].offset = tensor_table_offset;
    sections[1].size = sizeof(tensors);
    sections[2].kind = QW35_TEST_SECTION_TENSOR_DATA2;
    sections[2].offset = tensor_data_offset;
    sections[2].size = cursor;
    sections[3].kind = QW35_TEST_SECTION_TOKENIZER2;
    sections[3].offset = tokenizer_offset;
    sections[3].size = sizeof(tokenizer_blob) - 1U;
    sections[4].kind = QW35_TEST_SECTION_CHAT_TEMPLATE2;
    sections[4].offset = chat_offset;
    sections[4].size = 0;

    fp = fopen(path, "wb");
    if (fp == NULL) {
        return 0;
    }

    assert(fwrite(&(uint64_t){QW35_TEST_PACK_MAGIC2}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){1}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){14}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(&(uint64_t){5}, sizeof(uint64_t), 1, fp) == 1);
    assert(fwrite(sections, sizeof(sections), 1, fp) == 1);
    assert(fwrite(&metadata, sizeof(metadata), 1, fp) == 1);
    assert(fwrite(tensors, sizeof(tensors), 1, fp) == 1);
    assert(fwrite(embedding, sizeof(embedding), 1, fp) == 1);
    assert(fwrite(zero_vec2, sizeof(zero_vec2), 1, fp) == 1);
    assert(fwrite(q_proj, sizeof(q_proj), 1, fp) == 1);
    assert(fwrite(k_proj, sizeof(k_proj), 1, fp) == 1);
    assert(fwrite(v_proj, sizeof(v_proj), 1, fp) == 1);
    assert(fwrite(o_proj, sizeof(o_proj), 1, fp) == 1);
    assert(fwrite(zero_vec2, sizeof(zero_vec2), 1, fp) == 1);
    assert(fwrite(zero_vec2, sizeof(zero_vec2), 1, fp) == 1);
    assert(fwrite(zero_vec2, sizeof(zero_vec2), 1, fp) == 1);
    assert(fwrite(zero_mat_2x2, sizeof(zero_mat_2x2), 1, fp) == 1);
    assert(fwrite(zero_mat_2x2, sizeof(zero_mat_2x2), 1, fp) == 1);
    assert(fwrite(zero_mat_2x2, sizeof(zero_mat_2x2), 1, fp) == 1);
    assert(fwrite(zero_vec2, sizeof(zero_vec2), 1, fp) == 1);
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
    const char *path = "/tmp/sectioned_full_layer_model.qw35";
    int ids[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    qw35_session_t session = {0};

    assert(qw35_write_full_layer_pack(path));
    assert(qw35_session_open(path, &session) == QW35_OK);
    assert(qw35_session_prefill_ids(&session, ids, 8) == QW35_OK);
    assert(qw35_session_decode_next(&session) == 3);
    qw35_session_close(&session);
    return 0;
}
