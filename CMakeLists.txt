cmake_minimum_required(VERSION 3.20)
project(Phollama VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

add_library(phollama_core STATIC
    src/json.cpp
    src/tensor.cpp
    src/tokenizer.cpp
    src/phuf.cpp
    src/photon.cpp
    src/server.cpp
)

target_include_directories(phollama_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(phollama_core PUBLIC Threads::Threads)

if(APPLE)
    target_compile_definitions(phollama_core PUBLIC PHOLLAMA_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(phollama_core PUBLIC "-framework Accelerate")
endif()

add_executable(Phollama src/main.cpp)
target_link_libraries(Phollama PRIVATE phollama_core)

enable_testing()
add_executable(phollama_tests tests/test_all.cpp)
target_link_libraries(phollama_tests PRIVATE phollama_core)
add_test(NAME phollama_tests COMMAND phollama_tests $<TARGET_FILE:Phollama>)
