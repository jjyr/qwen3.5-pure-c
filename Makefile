CC := clang
OBJCXX := clang++
AR := ar
RM := rm -f

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj

ENABLE_ACCELERATE ?= 1
ENABLE_METAL ?= 1

CPPFLAGS := -I.
CFLAGS := -std=c17 -Wall -Wextra -MMD -MP
OBJCXXFLAGS := -std=c++17 -Wall -Wextra -MMD -MP
LDFLAGS :=
LDLIBS := -lm

COMMON_C_SRCS := \
	arena.c \
	qw35.c \
	backend_ref.c \
	math_ref.c \
	causal_conv1d.c \
	full_attention.c \
	kv_cache.c \
	linear_attention.c \
	mlp.c \
	model.c \
	model_config.c \
	rmsnorm.c \
	rope.c \
	pack_reader.c \
	sampler.c \
	session.c \
	tokenizer.c

ACCELERATE_C_SRCS := backend_accelerate.c
METAL_MM_SRCS := backend_metal.mm
CLI_SRCS := main.c
BENCH_SRCS := bench.c

TEST_SRCS := $(sort $(wildcard test_*.c))

ifeq ($(ENABLE_ACCELERATE),1)
LIB_C_SRCS := $(COMMON_C_SRCS) $(ACCELERATE_C_SRCS)
LDLIBS += -framework Accelerate
else
LIB_C_SRCS := $(COMMON_C_SRCS)
TEST_SRCS := $(filter-out test_backend_parity.c,$(TEST_SRCS))
endif

ifeq ($(ENABLE_METAL),1)
LIB_MM_SRCS := $(METAL_MM_SRCS)
CPPFLAGS += -DQW35_BUILD_METAL=1
LDLIBS += -framework Metal
else
LIB_MM_SRCS :=
TEST_SRCS := $(filter-out test_metal_backend_smoke.c,$(TEST_SRCS))
endif

LIB_C_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(LIB_C_SRCS))
LIB_MM_OBJS := $(patsubst %.mm,$(OBJ_DIR)/%.o,$(LIB_MM_SRCS))
LIB_OBJS := $(LIB_C_OBJS) $(LIB_MM_OBJS)
CLI_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(CLI_SRCS))
BENCH_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(BENCH_SRCS))
TEST_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(TEST_SRCS))
TEST_BINS := $(patsubst %.c,$(BUILD_DIR)/%,$(TEST_SRCS))

LIB := $(BUILD_DIR)/libqw35.a
CLI := $(BUILD_DIR)/qw35_cli
BENCH := $(BUILD_DIR)/qw35_bench
DEPS := $(LIB_OBJS:.o=.d) $(CLI_OBJS:.o=.d) $(BENCH_OBJS:.o=.d) $(TEST_OBJS:.o=.d)

.SECONDARY:

.PHONY: all build help clean test test-unit test-python bench

all: build

build: $(LIB) $(CLI) $(BENCH) $(TEST_BINS)

help:
	@printf "Targets:\\n"
	@printf "  make build       Build libqw35.a, qw35_cli, qw35_bench, and unit tests\\n"
	@printf "  make bench       Build qw35_bench\\n"
	@printf "  make test-unit   Run compiled unit tests\\n"
	@printf "  make test-python Run Python smoke tests\\n"
	@printf "  make test        Run unit and Python tests\\n"
	@printf "  make clean       Remove build artifacts\\n"
	@printf "\\nVariables:\\n"
	@printf "  ENABLE_ACCELERATE=1|0\\n"
	@printf "  ENABLE_METAL=1|0\\n"

$(OBJ_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: %.mm
	@mkdir -p $(dir $@)
	$(OBJCXX) $(CPPFLAGS) $(OBJCXXFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(CLI): $(CLI_OBJS) $(LIB)
	@mkdir -p $(dir $@)
	$(OBJCXX) $(LDFLAGS) -o $@ $(CLI_OBJS) $(LIB) $(LDLIBS)

$(BENCH): $(BENCH_OBJS) $(LIB)
	@mkdir -p $(dir $@)
	$(OBJCXX) $(LDFLAGS) -o $@ $(BENCH_OBJS) $(LIB) $(LDLIBS)

$(BUILD_DIR)/%: $(OBJ_DIR)/%.o $(LIB)
	@mkdir -p $(dir $@)
	$(OBJCXX) $(LDFLAGS) -o $@ $< $(LIB) $(LDLIBS)

bench: $(BENCH)

test-unit: $(TEST_BINS)
	@set -e; \
	for test_bin in $(TEST_BINS); do \
		printf "== %s ==\\n" "$$test_bin"; \
		"$$test_bin"; \
	done

test-python: $(CLI) $(BENCH)
	PYTHONPATH="$(CURDIR)/.tooling/py" python3 -m pytest tests/python -q

test: test-unit test-python

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
