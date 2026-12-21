VERSION := $(shell cat VERSION 2>/dev/null || echo 0.3.0)
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)

CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic -MMD -MP -pthread -Iinclude -DPHOLLAMA_VERSION=\"$(VERSION)\" -DPHOLLAMA_GIT_SHA=\"$(GIT_SHA)\"

PATH := /opt/homebrew/bin:/usr/local/bin:$(PATH)
UNAME_S := $(shell uname -s)
LDFLAGS ?= -pthread

ifeq ($(UNAME_S),Darwin)
	CXXFLAGS += -DPHOLLAMA_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -DPHOLLAMA_HAS_CURL=1
	LDFLAGS += -framework Accelerate -framework CoreFoundation -lcurl
endif

BUILD_DIR := build
CMAKE_BIN := $(shell PATH="$(PATH)" command -v cmake 2>/dev/null)
NINJA_BIN := $(shell PATH="$(PATH)" command -v ninja 2>/dev/null)
HAS_LLAMACPP := $(wildcard third_party/llama.cpp/CMakeLists.txt)

LIB_SRCS := src/json.cpp src/tensor.cpp src/tokenizer.cpp src/phuf.cpp src/photon.cpp \
            src/grammar.cpp src/safetensors_gguf.cpp src/engine.cpp src/kv_disk_cache.cpp \
            src/image_gen.cpp src/sessions.cpp src/skills.cpp src/mcp_server.cpp \
            src/moe_coactivation.cpp src/planner.cpp src/profiles.cpp src/daemon.cpp \
            src/llama_engine.cpp \
            src/pull.cpp src/registry.cpp src/telemetry.cpp src/tui.cpp src/chat.cpp src/updater.cpp \
            src/security.cpp src/catalog.cpp src/connect.cpp src/mcp.cpp src/tools.cpp src/webui.cpp src/server.cpp
LIB_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(LIB_SRCS))
MAIN_OBJ := $(BUILD_DIR)/main.o
TEST_OBJ := $(BUILD_DIR)/test_all.o
DEPS := $(LIB_OBJS:.o=.d) $(MAIN_OBJ:.o=.d) $(TEST_OBJ:.o=.d)

BIN := $(BUILD_DIR)/Phollama
TEST_BIN := $(BUILD_DIR)/test_all

CMAKE_GEN :=
ifneq ($(NINJA_BIN),)
	CMAKE_GEN := -G Ninja
endif

CMAKE_EXTRA_ARGS ?=
ifeq ($(CUDA),1)
	CMAKE_EXTRA_ARGS += -DPHOLLAMA_ENABLE_CUDA=ON
endif
ifeq ($(HIP),1)
	CMAKE_EXTRA_ARGS += -DPHOLLAMA_ENABLE_HIP=ON
endif
ifeq ($(SYCL),1)
	CMAKE_EXTRA_ARGS += -DPHOLLAMA_ENABLE_SYCL=ON
endif
ifeq ($(VULKAN),1)
	CMAKE_EXTRA_ARGS += -DPHOLLAMA_ENABLE_VULKAN=ON
endif

.PHONY: all test photon-only test-photon-only clean

ifneq ($(and $(CMAKE_BIN),$(HAS_LLAMACPP)),)
all:
	$(CMAKE_BIN) -B $(BUILD_DIR) $(CMAKE_GEN) -DCMAKE_BUILD_TYPE=Release -DPHOLLAMA_ENABLE_LLAMACPP=ON -DPHOLLAMA_ENABLE_CURL=ON $(CMAKE_EXTRA_ARGS)
	$(CMAKE_BIN) --build $(BUILD_DIR) -j

test: all
	./$(TEST_BIN) ./$(BIN)
else
all: $(BIN)

test: $(BIN) $(TEST_BIN)
	./$(TEST_BIN) $(BIN)
endif

photon-only: $(BIN)

test-photon-only: $(BIN) $(TEST_BIN)
	./$(TEST_BIN) $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJ): tests/test_all.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN): $(LIB_OBJS) $(MAIN_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): $(LIB_OBJS) $(TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR) build_photon_only

-include $(DEPS)
