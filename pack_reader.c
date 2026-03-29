#include "pack.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int qw35_pack_range_valid(size_t total_size, uint64_t offset, uint64_t size) {
    return offset <= total_size && size <= total_size - (size_t)offset;
}

static int qw35_pack_read_full(int fd, void *buffer, size_t size) {
    size_t total = 0U;

    while (total < size) {
        ssize_t count = read(fd, (uint8_t *)buffer + total, size - total);
        if (count <= 0) {
            return 0;
        }
        total += (size_t)count;
    }

    return 1;
}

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

qw35_status_t qw35_pack_load(const char *path, qw35_pack_file_t *out) {
    int fd;
    struct stat st;
    long page_size;
    const qw35_pack_section_t *tensor_data_section;
    size_t i;

    if (path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(out, 0, sizeof(*out));

    fd = open(path, O_RDONLY);
    if (fd < 0) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fstat(fd, &st) != 0 ||
        st.st_size < (off_t)sizeof(qw35_pack_header_t)) {
        close(fd);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    out->size = (size_t)st.st_size;
    page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0L) {
        out->page_size = (size_t)page_size;
    }

    out->mapping_base = mmap(NULL, out->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (out->mapping_base != MAP_FAILED) {
        out->data = (uint8_t *)out->mapping_base;
        out->mapping_size = out->size;
        out->storage_kind = QW35_PACK_STORAGE_MMAP;
    } else {
        out->mapping_base = NULL;
        out->mapping_size = 0U;
        out->data = (uint8_t *)malloc(out->size);
        if (out->data == NULL || lseek(fd, 0, SEEK_SET) < 0 ||
            !qw35_pack_read_full(fd, out->data, out->size)) {
            close(fd);
            qw35_pack_close(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        out->storage_kind = QW35_PACK_STORAGE_MALLOC;
    }

    if (close(fd) != 0) {
        qw35_pack_close(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memcpy(&out->header, out->data, sizeof(out->header));
    if (out->header.magic != QW35_PACK_MAGIC || out->header.version != 1U) {
        qw35_pack_close(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (!qw35_pack_range_valid(
            out->size,
            sizeof(qw35_pack_header_t),
            out->header.section_count * sizeof(qw35_pack_section_t))) {
        qw35_pack_close(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    out->sections = (const qw35_pack_section_t *)(out->data + sizeof(qw35_pack_header_t));
    for (i = 0; i < out->header.section_count; ++i) {
        if (!qw35_pack_range_valid(
                out->size,
                out->sections[i].offset,
                out->sections[i].size)) {
            qw35_pack_close(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    if (out->header.tensor_count > 0U) {
        const qw35_pack_section_t *tensor_table =
            qw35_pack_find_section(out, QW35_PACK_SECTION_TENSOR_TABLE);
        if (tensor_table == NULL ||
            tensor_table->size < out->header.tensor_count * sizeof(qw35_pack_tensor_entry_t)) {
            qw35_pack_close(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        out->tensors = (const qw35_pack_tensor_entry_t *)(out->data + tensor_table->offset);
        out->tensor_count = (size_t)out->header.tensor_count;
    }

    tensor_data_section = qw35_pack_find_section(out, QW35_PACK_SECTION_TENSOR_DATA);
    if (tensor_data_section != NULL) {
        out->tensor_data = out->data + tensor_data_section->offset;
        out->tensor_data_size = (size_t)tensor_data_section->size;
    }

    return QW35_OK;
}

void qw35_pack_close(qw35_pack_file_t *pack) {
    if (pack == NULL) {
        return;
    }

    if (pack->storage_kind == QW35_PACK_STORAGE_MMAP) {
        if (pack->mapping_base != NULL && pack->mapping_size > 0U) {
            munmap(pack->mapping_base, pack->mapping_size);
        }
    } else {
        free(pack->data);
    }
    memset(pack, 0, sizeof(*pack));
}

const qw35_pack_section_t *qw35_pack_find_section(
    const qw35_pack_file_t *pack, qw35_pack_section_kind_t kind) {
    size_t i;

    if (pack == NULL || pack->sections == NULL) {
        return NULL;
    }

    for (i = 0; i < pack->header.section_count; ++i) {
        if (pack->sections[i].kind == (uint32_t)kind) {
            return pack->sections + i;
        }
    }

    return NULL;
}

const void *qw35_pack_section_data(
    const qw35_pack_file_t *pack, const qw35_pack_section_t *section) {
    if (pack == NULL || section == NULL || pack->data == NULL ||
        !qw35_pack_range_valid(pack->size, section->offset, section->size)) {
        return NULL;
    }

    return pack->data + section->offset;
}

const qw35_pack_tensor_entry_t *qw35_pack_find_tensor(
    const qw35_pack_file_t *pack, const char *name) {
    size_t i;

    if (pack == NULL || name == NULL || pack->tensors == NULL) {
        return NULL;
    }

    for (i = 0; i < pack->tensor_count; ++i) {
        if (strncmp(pack->tensors[i].name, name, sizeof(pack->tensors[i].name)) == 0) {
            return pack->tensors + i;
        }
    }

    return NULL;
}

const void *qw35_pack_tensor_data(
    const qw35_pack_file_t *pack, const qw35_pack_tensor_entry_t *tensor) {
    if (pack == NULL || tensor == NULL || pack->tensor_data == NULL ||
        tensor->data_offset > pack->tensor_data_size ||
        tensor->data_size > pack->tensor_data_size - (size_t)tensor->data_offset) {
        return NULL;
    }

    return pack->tensor_data + tensor->data_offset;
}

void qw35_pack_metadata_to_config(
    const qw35_pack_metadata_t *metadata, qw35_model_config_t *config) {
    size_t i;

    if (metadata == NULL || config == NULL) {
        return;
    }

    memset(config, 0, sizeof(*config));
    config->vocab_size = metadata->vocab_size;
    config->hidden_size = metadata->hidden_size;
    config->intermediate_size = metadata->intermediate_size;
    config->num_hidden_layers = metadata->num_hidden_layers;
    config->num_attention_heads = metadata->num_attention_heads;
    config->num_key_value_heads = metadata->num_key_value_heads;
    config->head_dim = metadata->head_dim;
    config->linear_num_key_heads = metadata->linear_num_key_heads;
    config->linear_num_value_heads = metadata->linear_num_value_heads;
    config->linear_key_head_dim = metadata->linear_key_head_dim;
    config->linear_value_head_dim = metadata->linear_value_head_dim;
    config->linear_conv_kernel_dim = metadata->linear_conv_kernel_dim;
    config->full_attention_interval = metadata->full_attention_interval;
    config->max_position_embeddings = metadata->max_position_embeddings;
    config->partial_rotary_factor = metadata->partial_rotary_factor;
    config->rope_theta = 10000.0f;
    if (metadata->reserved[0] != 0U) {
        memcpy(&config->rope_theta, &metadata->reserved[0], sizeof(config->rope_theta));
        if (config->rope_theta <= 0.0f) {
            config->rope_theta = 10000.0f;
        }
    }
    config->tie_word_embeddings = metadata->tie_word_embeddings != 0U;
    config->attn_output_gate = metadata->attn_output_gate != 0U;
    config->mamba_ssm_fp32 = metadata->mamba_ssm_fp32 != 0U;
    for (i = 0; i < 64U; ++i) {
        config->layer_types[i] = (qw35_layer_type_t)metadata->layer_types[i];
    }
}
