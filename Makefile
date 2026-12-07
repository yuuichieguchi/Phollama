CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic -MMD -MP -pthread -Iinclude

UNAME_S := $(shell uname -s)
LDFLAGS ?= -pthread

ifeq ($(UNAME_S),Darwin)
	CXXFLAGS += -DPHOLLAMA_USE_ACCELERATE -DACCELERATE_NEW_LAPACK
	LDFLAGS += -framework Accelerate
endif

BUILD_DIR := build
LIB_SRCS := src/json.cpp src/tensor.cpp src/tokenizer.cpp src/phuf.cpp src/photon.cpp src/server.cpp
LIB_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(LIB_SRCS))
MAIN_OBJ := $(BUILD_DIR)/main.o
TEST_OBJ := $(BUILD_DIR)/test_all.o
DEPS := $(LIB_OBJS:.o=.d) $(MAIN_OBJ:.o=.d) $(TEST_OBJ:.o=.d)

BIN := $(BUILD_DIR)/Phollama
TEST_BIN := $(BUILD_DIR)/test_all

.PHONY: all test clean

all: $(BIN)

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

test: $(BIN) $(TEST_BIN)
	./$(TEST_BIN) $(BIN)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
