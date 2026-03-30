CC := clang
OBJCXX := clang++
AR := ar
RM := rm -f

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
BUILD_STAMP := $(BUILD_DIR)/.dir-stamp
OBJ_STAMP := $(OBJ_DIR)/.dir-stamp

ENABLE_ACCELERATE ?= 1
ENABLE_METAL ?= 1
MODE ?= debug
BENCH_ARGS ?=
LLAMA_BENCH_MODEL ?= build/model-cache/Qwen3.5-2B-text.qw35
LLAMA_BENCH_PREFILL_BACKEND ?= metal
LLAMA_BENCH_DECODE_BACKEND ?= accelerate
LLAMA_BENCH_KV_TYPE_K ?= bf16
LLAMA_BENCH_KV_TYPE_V ?= f16
LLAMA_BENCH_THREADS ?= 4
LLAMA_BENCH_PP ?= 512
LLAMA_BENCH_TG ?= 128
LLAMA_BENCH_DEPTH ?= 512
LLAMA_BENCH_RUNS ?= 5
LLAMA_BENCH_WARMUP ?= 1
LLAMA_BENCH_EXTRA_ARGS ?=
CHAT_CLI_MODEL ?= $(LLAMA_BENCH_MODEL)
CHAT_CLI_PREFILL_BACKEND ?= $(LLAMA_BENCH_PREFILL_BACKEND)
CHAT_CLI_DECODE_BACKEND ?= $(LLAMA_BENCH_DECODE_BACKEND)
CHAT_CLI_KV_TYPE_K ?= $(LLAMA_BENCH_KV_TYPE_K)
CHAT_CLI_KV_TYPE_V ?= $(LLAMA_BENCH_KV_TYPE_V)
CHAT_CLI_THREADS ?= $(LLAMA_BENCH_THREADS)
CHAT_CLI_MAX_NEW_TOKENS ?= 64
CHAT_CLI_EXTRA_ARGS ?=

CPPFLAGS := -I.
CFLAGS := -std=c17 -Wall -Wextra -MMD -MP
OBJCXXFLAGS := -std=c++17 -Wall -Wextra -MMD -MP
LDFLAGS :=
LDLIBS := -lm

ifeq ($(MODE),release)
CPPFLAGS += -DNDEBUG
CFLAGS += -O3
OBJCXXFLAGS += -O3
endif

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
	profile.c \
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
GEMM_NT_BENCH_SRCS := bench_gemm_nt.c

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
LDLIBS += -framework Foundation -framework Metal -framework MetalPerformanceShaders
else
LIB_MM_SRCS :=
TEST_SRCS := $(filter-out test_metal_backend_smoke.c,$(TEST_SRCS))
endif

LIB_C_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(LIB_C_SRCS))
LIB_MM_OBJS := $(patsubst %.mm,$(OBJ_DIR)/%.o,$(LIB_MM_SRCS))
LIB_OBJS := $(LIB_C_OBJS) $(LIB_MM_OBJS)
CLI_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(CLI_SRCS))
BENCH_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(BENCH_SRCS))
GEMM_NT_BENCH_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(GEMM_NT_BENCH_SRCS))
TEST_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(TEST_SRCS))
TEST_BINS := $(patsubst %.c,$(BUILD_DIR)/%,$(TEST_SRCS))

LIB := $(BUILD_DIR)/libqw35.a
CLI := $(BUILD_DIR)/qw35_cli
BENCH := $(BUILD_DIR)/qw35_bench
GEMM_NT_BENCH := $(BUILD_DIR)/bench_gemm_nt
DEPS := $(LIB_OBJS:.o=.d) $(CLI_OBJS:.o=.d) $(BENCH_OBJS:.o=.d) $(GEMM_NT_BENCH_OBJS:.o=.d) $(TEST_OBJS:.o=.d)

.SECONDARY:

.PHONY: all build help clean test test-unit test-python bench bench-gemm-nt bench-llama-apple chat-cli

all: build

build: $(LIB) $(CLI) $(BENCH) $(GEMM_NT_BENCH) $(TEST_BINS)

help:
	@printf "Targets:\\n"
	@printf "  make build       Build libqw35.a, qw35_cli, qw35_bench, and unit tests\\n"
	@printf "  make bench       Run qw35_bench (pass BENCH_ARGS='...')\\n"
	@printf "  make bench-llama-apple Run apples-to-apples llama-style pp/tg benchmark\\n"
	@printf "  make chat-cli    Start the pure C interactive chat CLI\\n"
	@printf "  make bench-gemm-nt Build bench_gemm_nt\\n"
	@printf "  make test-unit   Run compiled unit tests\\n"
	@printf "  make test-python Run Python smoke tests\\n"
	@printf "  make test        Run unit and Python tests\\n"
	@printf "  make clean       Remove build artifacts\\n"
	@printf "\\nVariables:\\n"
	@printf "  MODE=release|debug\\n"
	@printf "  BENCH_ARGS='--model ...'\\n"
	@printf "  LLAMA_BENCH_MODEL=build/model-cache/Qwen3.5-2B-text.qw35\\n"
	@printf "  LLAMA_BENCH_THREADS=4\\n"
	@printf "  CHAT_CLI_MODEL=$(LLAMA_BENCH_MODEL)\\n"
	@printf "  CHAT_CLI_THREADS=$(LLAMA_BENCH_THREADS)\\n"
	@printf "  ENABLE_ACCELERATE=1|0\\n"
	@printf "  ENABLE_METAL=1|0\\n"

$(BUILD_STAMP):
	@mkdir -p $(BUILD_DIR)
	@touch $@

$(OBJ_STAMP):
	@mkdir -p $(OBJ_DIR)
	@touch $@

$(OBJ_DIR)/%.o: %.c | $(OBJ_STAMP)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: %.mm | $(OBJ_STAMP)
	$(OBJCXX) $(CPPFLAGS) $(OBJCXXFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS) | $(BUILD_STAMP)
	$(AR) rcs $@ $^

$(CLI): $(CLI_OBJS) $(LIB) | $(BUILD_STAMP)
	$(OBJCXX) $(LDFLAGS) -o $@ $(CLI_OBJS) $(LIB) $(LDLIBS)

$(BENCH): $(BENCH_OBJS) $(LIB) | $(BUILD_STAMP)
	$(OBJCXX) $(LDFLAGS) -o $@ $(BENCH_OBJS) $(LIB) $(LDLIBS)

$(GEMM_NT_BENCH): $(GEMM_NT_BENCH_OBJS) $(LIB) | $(BUILD_STAMP)
	$(OBJCXX) $(LDFLAGS) -o $@ $(GEMM_NT_BENCH_OBJS) $(LIB) $(LDLIBS)

$(BUILD_DIR)/%: $(OBJ_DIR)/%.o $(LIB) | $(BUILD_STAMP)
	$(OBJCXX) $(LDFLAGS) -o $@ $< $(LIB) $(LDLIBS)

bench: $(BENCH)
	@if [ -n "$(strip $(BENCH_ARGS))" ]; then \
		./build/qw35_bench $(BENCH_ARGS); \
	else \
		printf "missing BENCH_ARGS\\n"; \
		printf "example: make bench BENCH_ARGS='--backend ref --model tests/fixtures/tiny_model.qw35 --prompt hello --max-new-tokens 1 --runs 1 --warmup 0'\\n"; \
		exit 1; \
	fi

bench-llama-apple: $(BENCH)
	@printf "== pp$(LLAMA_BENCH_PP) ==\\n"
	@/usr/bin/env VECLIB_MAXIMUM_THREADS=$(LLAMA_BENCH_THREADS) ./build/qw35_bench \
		--model $(LLAMA_BENCH_MODEL) \
		--prefill-backend $(LLAMA_BENCH_PREFILL_BACKEND) \
		--decode-backend $(LLAMA_BENCH_DECODE_BACKEND) \
		--kv-type-k $(LLAMA_BENCH_KV_TYPE_K) \
		--kv-type-v $(LLAMA_BENCH_KV_TYPE_V) \
		--n-prompt $(LLAMA_BENCH_PP) \
		--n-gen 0 \
		--runs $(LLAMA_BENCH_RUNS) \
		--warmup $(LLAMA_BENCH_WARMUP) \
		$(LLAMA_BENCH_EXTRA_ARGS)
	@printf "== tg$(LLAMA_BENCH_TG) @ d$(LLAMA_BENCH_DEPTH) ==\\n"
	@/usr/bin/env VECLIB_MAXIMUM_THREADS=$(LLAMA_BENCH_THREADS) ./build/qw35_bench \
		--model $(LLAMA_BENCH_MODEL) \
		--prefill-backend $(LLAMA_BENCH_PREFILL_BACKEND) \
		--decode-backend $(LLAMA_BENCH_DECODE_BACKEND) \
		--kv-type-k $(LLAMA_BENCH_KV_TYPE_K) \
		--kv-type-v $(LLAMA_BENCH_KV_TYPE_V) \
		--n-depth $(LLAMA_BENCH_DEPTH) \
		--n-gen $(LLAMA_BENCH_TG) \
		--runs $(LLAMA_BENCH_RUNS) \
		--warmup $(LLAMA_BENCH_WARMUP) \
		$(LLAMA_BENCH_EXTRA_ARGS)

chat-cli: $(CLI)
	@/usr/bin/env VECLIB_MAXIMUM_THREADS=$(CHAT_CLI_THREADS) ./build/qw35_cli \
		--chat \
		--interactive \
		--stats \
		--model $(CHAT_CLI_MODEL) \
		--prefill-backend $(CHAT_CLI_PREFILL_BACKEND) \
		--decode-backend $(CHAT_CLI_DECODE_BACKEND) \
		--kv-type-k $(CHAT_CLI_KV_TYPE_K) \
		--kv-type-v $(CHAT_CLI_KV_TYPE_V) \
		--max-new-tokens $(CHAT_CLI_MAX_NEW_TOKENS) \
		$(CHAT_CLI_EXTRA_ARGS)

bench-gemm-nt: $(GEMM_NT_BENCH)

test-unit: $(TEST_BINS)
	@set -e; \
	for test_bin in $(TEST_BINS); do \
		printf "== %s ==\\n" "$$test_bin"; \
		"$$test_bin"; \
	done

test-python: $(CLI) $(BENCH)
	@if PYTHONPATH="$(CURDIR):$(CURDIR)/tests/python:$(CURDIR)/.tooling/py" python3 -m pytest --version >/dev/null 2>&1; then \
		PYTHONPATH="$(CURDIR):$(CURDIR)/tests/python:$(CURDIR)/.tooling/py" python3 -m pytest tests/python -q; \
	else \
		UV_CACHE_DIR=/tmp/qw35-uv PYTHONPATH="$(CURDIR):$(CURDIR)/tests/python" uv run --with pytest --with numpy --with safetensors --with transformers pytest tests/python -q; \
	fi

test: test-unit test-python

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
