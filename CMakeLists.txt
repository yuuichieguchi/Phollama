cmake_minimum_required(VERSION 3.20)

set(PHOLLAMA_VERSION_STR "0.3.0")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" PHOLLAMA_VERSION_RAW LIMIT_COUNT 1)
    if(PHOLLAMA_VERSION_RAW)
        string(STRIP "${PHOLLAMA_VERSION_RAW}" PHOLLAMA_VERSION_STR)
    endif()
endif()

execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE PHOLLAMA_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE PHOLLAMA_GIT_RES
)
if(NOT PHOLLAMA_GIT_RES EQUAL 0 OR NOT PHOLLAMA_GIT_SHA)
    set(PHOLLAMA_GIT_SHA "unknown")
endif()

project(Phollama VERSION ${PHOLLAMA_VERSION_STR} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PHOLLAMA_ENABLE_LLAMACPP "Enable standard GGUF models via statically linked llama.cpp" ON)
option(PHOLLAMA_ENABLE_CURL "Enable native HuggingFace/HTTP model pull via system libcurl" ON)
option(PHOLLAMA_PORTABLE_BUILD "Disable host-specific native SIMD flags (-march=native / GGML_NATIVE) for portable binary distribution" OFF)
option(PHOLLAMA_BUILD_DESKTOP "Build native PhollamaDesktop WebView shell (WKWebView / WebKitGTK / WebView2)" ON)

find_package(Threads REQUIRED)

add_library(phollama_version STATIC
    src/version.cpp
)
target_include_directories(phollama_version PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(phollama_version PRIVATE
    PHOLLAMA_VERSION="${PHOLLAMA_VERSION_STR}"
    PHOLLAMA_GIT_SHA="${PHOLLAMA_GIT_SHA}"
)
if(MSVC)
    target_compile_options(phollama_version PRIVATE /W3 /utf-8)
else()
    target_compile_options(phollama_version PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(phollama_computer_use STATIC
    src/computer_use.cpp
)
target_include_directories(phollama_computer_use PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(phollama_computer_use PUBLIC Threads::Threads phollama_version)
if(APPLE)
    target_sources(phollama_computer_use PRIVATE src/computer_use_macos.mm)
    set_source_files_properties(src/computer_use_macos.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(phollama_computer_use PUBLIC
        "-framework Cocoa"
        "-framework ApplicationServices"
        "-framework CoreGraphics"
        "-framework Carbon"
        "-weak_framework ScreenCaptureKit"
    )
elseif(WIN32)
    target_sources(phollama_computer_use PRIVATE src/computer_use_windows.cpp)
    target_compile_definitions(phollama_computer_use PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
    target_link_libraries(phollama_computer_use PUBLIC user32 gdi32 ole32 oleaut32 shell32 uuid psapi)
elseif(UNIX)
    target_sources(phollama_computer_use PRIVATE src/computer_use_linux.cpp)
    target_link_libraries(phollama_computer_use PUBLIC ${CMAKE_DL_LIBS})
endif()
if(MSVC)
    target_compile_options(phollama_computer_use PRIVATE /W3 /utf-8 /wd4244 /wd4267 /wd4996)
else()
    target_compile_options(phollama_computer_use PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(phollama_core STATIC
    src/json.cpp
    src/tensor.cpp
    src/tokenizer.cpp
    src/phuf.cpp
    src/photon.cpp
    src/grammar.cpp
    src/safetensors_gguf.cpp
    src/safetensors_vision.cpp
    src/disk_cache_guard.cpp
    src/engine.cpp
    src/fusion.cpp
    src/kv_disk_cache.cpp
    src/nvme_kv_store.cpp
    src/code_verifier.cpp
    src/imatrix.cpp
    src/models/chat_profile.cpp
    src/models/deepseek_chat.cpp
    src/models/qwen_chat.cpp
    src/models/gemma_chat.cpp
    src/models/nemochonk_chat.cpp
    src/models/muse_glimmer_chat.cpp
    src/models/convert_profile.cpp
    src/models/deepseek41_convert.cpp
    src/models/nemochonk_convert.cpp
    src/models/qwen_convert.cpp
    src/models/gemma_convert.cpp
    src/models/muse_glimmer_convert.cpp
    src/models/extra_models_convert.cpp
    src/image_gen.cpp
    src/sessions.cpp
    src/session_runner.cpp
    src/remote.cpp
    src/skills.cpp
    src/mcp_server.cpp
    src/moe_coactivation.cpp
    src/planner.cpp
    src/profiles.cpp
    src/daemon.cpp
    src/llama_engine.cpp
    src/pull.cpp
    src/registry.cpp
    src/telemetry.cpp
    src/tui.cpp
    src/chat.cpp
    src/updater.cpp
    src/security.cpp
    src/catalog.cpp
    src/storage_config.cpp
    src/connect.cpp
    src/mcp.cpp
    src/tools.cpp
    src/webui.cpp
    src/server.cpp
)

target_include_directories(phollama_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(phollama_core PUBLIC Threads::Threads phollama_computer_use)
if(MSVC)
    target_compile_options(phollama_core PRIVATE /W3 /utf-8 /bigobj /wd4244 /wd4267 /wd4996)
else()
    target_compile_options(phollama_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    target_compile_definitions(phollama_core PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _FILE_OFFSET_BITS=64)
    target_link_libraries(phollama_core PUBLIC ws2_32 psapi)
endif()

if(APPLE)
    target_compile_definitions(phollama_core PUBLIC PHOLLAMA_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(phollama_core PUBLIC "-framework Accelerate" "-framework CoreFoundation" "-framework CoreServices")
elseif(UNIX)
    if(NOT PHOLLAMA_PORTABLE_BUILD)
        find_package(ICU COMPONENTS uc QUIET)
        if(ICU_FOUND)
            target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_ICU=1)
            target_link_libraries(phollama_core PUBLIC ICU::uc)
        endif()
    endif()
    if(NOT CMAKE_CROSSCOMPILING AND NOT PHOLLAMA_PORTABLE_BUILD)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-march=native" PHOLLAMA_CXX_HAS_MARCH_NATIVE)
        if(PHOLLAMA_CXX_HAS_MARCH_NATIVE)
            target_compile_options(phollama_core PRIVATE -march=native)
        endif()
    endif()
endif()

if(PHOLLAMA_ENABLE_CURL)
    find_package(CURL)
    if(CURL_FOUND)
        target_link_libraries(phollama_core PUBLIC CURL::libcurl)
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_CURL=1)
    else()
        message(WARNING "PHOLLAMA_ENABLE_CURL=ON, but libcurl was not found; building without pull support.")
    endif()
endif()

if(PHOLLAMA_ENABLE_LLAMACPP AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(STATUS "Phollama: enabling statically linked llama.cpp backend")
    set(PHOLLAMA_LLAMA_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/apply_llama_patches.sh" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama.cpp-mlx-native.patch")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama.cpp-mlx-native.patch")
        set(PHOLLAMA_LLAMA_PATCHED_DIR "${CMAKE_BINARY_DIR}/_patched_llama.cpp")
        execute_process(
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/apply_llama_patches.sh"
                         "${PHOLLAMA_LLAMA_SRC_DIR}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama.cpp-mlx-native.patch"
                         "${PHOLLAMA_LLAMA_PATCHED_DIR}"
            RESULT_VARIABLE PHOLLAMA_PATCH_RES
        )
        if(NOT PHOLLAMA_PATCH_RES EQUAL 0)
            message(FATAL_ERROR "Failed to apply patches/llama.cpp-mlx-native.patch")
        endif()
        set(PHOLLAMA_LLAMA_SRC_DIR "${PHOLLAMA_LLAMA_PATCHED_DIR}")
    endif()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
    set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    if(UNIX AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING AND NOT PHOLLAMA_PORTABLE_BUILD)
        set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    else()
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    endif()
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
    option(PHOLLAMA_ENABLE_CUDA "Enable NVIDIA CUDA backend for llama.cpp" OFF)
    option(PHOLLAMA_ENABLE_VULKAN "Enable Vulkan backend for llama.cpp" OFF)
    option(PHOLLAMA_ENABLE_HIP "Enable AMD ROCm/HIP backend for llama.cpp" OFF)
    option(PHOLLAMA_ENABLE_SYCL "Enable Intel Arc SYCL/Level Zero backend for llama.cpp" OFF)
    option(PHOLLAMA_ENABLE_MTMD "Enable multimodal vision/audio via llama.cpp libmtmd" ON)
    option(PHOLLAMA_ENABLE_IO_URING "Enable Linux io_uring async file reads when liburing is installed" ON)
    if(UNIX AND NOT APPLE AND PHOLLAMA_ENABLE_IO_URING)
        if(PHOLLAMA_PORTABLE_BUILD)
            find_library(PHOLLAMA_LIBURING_LIBRARY NAMES liburing.a uring)
        else()
            find_library(PHOLLAMA_LIBURING_LIBRARY uring)
        endif()
        find_path(PHOLLAMA_LIBURING_INCLUDE_DIR liburing.h)
        if(PHOLLAMA_LIBURING_LIBRARY AND PHOLLAMA_LIBURING_INCLUDE_DIR)
            message(STATUS "Phollama: enabling Linux io_uring backend (${PHOLLAMA_LIBURING_LIBRARY})")
            target_include_directories(phollama_core PRIVATE ${PHOLLAMA_LIBURING_INCLUDE_DIR})
            target_link_libraries(phollama_core PUBLIC ${PHOLLAMA_LIBURING_LIBRARY})
            target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_IO_URING=1)
        endif()
    endif()
    if(APPLE)
        set(GGML_METAL ON CACHE BOOL "" FORCE)
        set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
        set(GGML_ACCELERATE ON CACHE BOOL "" FORCE)
        set(GGML_BLAS ON CACHE BOOL "" FORCE)
        set(GGML_BLAS_VENDOR "Apple" CACHE STRING "" FORCE)
    endif()
    if(PHOLLAMA_ENABLE_CUDA)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_CUDA=1)
        if(PHOLLAMA_PORTABLE_BUILD)
            set(GGML_CUDA_NO_VMM ON CACHE BOOL "" FORCE)
            set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
            set(GGML_CUDA_COMPRESSION_MODE "size" CACHE STRING "" FORCE)
        endif()
    endif()
    if(PHOLLAMA_ENABLE_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_VULKAN=1)
    endif()
    if(PHOLLAMA_ENABLE_HIP)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set_target_properties(phollama_version PROPERTIES POSITION_INDEPENDENT_CODE ON)
        set_target_properties(phollama_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
        set_target_properties(phollama_computer_use PROPERTIES POSITION_INDEPENDENT_CODE ON)
        set(GGML_HIP ON CACHE BOOL "" FORCE)
        set(GGML_HIP_NO_VMM ON CACHE BOOL "" FORCE)
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_HIP=1)
        if(PHOLLAMA_PORTABLE_BUILD AND NOT AMDGPU_TARGETS)
            set(AMDGPU_TARGETS "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1151;gfx1200;gfx1201" CACHE STRING "Portable AMD GPU targets" FORCE)
        endif()
    endif()
    if(PHOLLAMA_ENABLE_SYCL)
        set(GGML_SYCL ON CACHE BOOL "" FORCE)
        set(GGML_SYCL_F16 ON CACHE BOOL "" FORCE)
        set(GGML_SYCL_SUPPORT_LEVEL_ZERO_API ON CACHE BOOL "" FORCE)
        set(GGML_SYCL_TARGET "INTEL" CACHE STRING "" FORCE)
        if(PHOLLAMA_SYCL_DEVICE_ARCH)
            set(GGML_SYCL_DEVICE_ARCH "${PHOLLAMA_SYCL_DEVICE_ARCH}" CACHE STRING "" FORCE)
        endif()
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_SYCL=1)
    endif()
    if(PHOLLAMA_ENABLE_MTMD)
        set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    endif()

    set(PHOLLAMA_SAVED_CXX_STANDARD "${CMAKE_CXX_STANDARD}")
    set(CMAKE_CXX_STANDARD 17)
    add_subdirectory("${PHOLLAMA_LLAMA_SRC_DIR}" "${CMAKE_BINARY_DIR}/third_party/llama.cpp" EXCLUDE_FROM_ALL)
    set(CMAKE_CXX_STANDARD "${PHOLLAMA_SAVED_CXX_STANDARD}")
    if(PHOLLAMA_ENABLE_HIP AND TARGET ggml-hip)
        set_target_properties(ggml-hip PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_compile_options(ggml-hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fPIC>)
    endif()
    target_link_libraries(phollama_core PUBLIC llama)
    target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_LLAMACPP=1)
    if(UNIX AND NOT APPLE AND PHOLLAMA_ENABLE_IO_URING AND PHOLLAMA_LIBURING_LIBRARY AND PHOLLAMA_LIBURING_INCLUDE_DIR)
        target_include_directories(llama PRIVATE ${PHOLLAMA_LIBURING_INCLUDE_DIR})
        target_link_libraries(llama PRIVATE ${PHOLLAMA_LIBURING_LIBRARY})
        target_compile_definitions(llama PRIVATE PHOLLAMA_HAS_IO_URING=1)
    endif()
    if(PHOLLAMA_ENABLE_MTMD AND TARGET mtmd)
        target_link_libraries(phollama_core PUBLIC mtmd)
        target_include_directories(phollama_core PUBLIC "${PHOLLAMA_LLAMA_SRC_DIR}/tools/mtmd")
        target_compile_definitions(phollama_core PUBLIC PHOLLAMA_HAS_MTMD=1)
    endif()
elseif(PHOLLAMA_ENABLE_LLAMACPP)
    message(WARNING "PHOLLAMA_ENABLE_LLAMACPP=ON, but third_party/llama.cpp not found; building PHOTON-only.")
endif()

add_executable(Phollama src/main.cpp)
target_link_libraries(Phollama PRIVATE phollama_core)
set_target_properties(Phollama PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(UNIX AND NOT APPLE AND PHOLLAMA_ENABLE_CUDA AND PHOLLAMA_PORTABLE_BUILD)
    set_target_properties(Phollama PROPERTIES
        BUILD_WITH_INSTALL_RPATH ON
        INSTALL_RPATH "\$ORIGIN/lib:\$ORIGIN/../lib/phollama:\$ORIGIN"
    )
    target_link_options(Phollama PRIVATE -Wl,--disable-new-dtags)
endif()

enable_testing()
add_executable(phollama_test_nvme_vkv
    tests/test_nvme_vkv_main.cpp
    src/nvme_kv_store.cpp
    src/disk_cache_guard.cpp
    src/json.cpp
)
target_include_directories(phollama_test_nvme_vkv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(phollama_test_nvme_vkv PRIVATE Threads::Threads)
if(WIN32)
    target_compile_definitions(phollama_test_nvme_vkv PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(APPLE)
    target_compile_definitions(phollama_test_nvme_vkv PRIVATE PHOLLAMA_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(phollama_test_nvme_vkv PRIVATE "-framework Accelerate" "-framework CoreFoundation")
endif()
if(UNIX AND NOT APPLE AND PHOLLAMA_ENABLE_IO_URING AND PHOLLAMA_LIBURING_LIBRARY AND PHOLLAMA_LIBURING_INCLUDE_DIR)
    target_include_directories(phollama_test_nvme_vkv PRIVATE ${PHOLLAMA_LIBURING_INCLUDE_DIR})
    target_link_libraries(phollama_test_nvme_vkv PRIVATE ${PHOLLAMA_LIBURING_LIBRARY})
    target_compile_definitions(phollama_test_nvme_vkv PRIVATE PHOLLAMA_HAS_IO_URING=1)
endif()
set_target_properties(phollama_test_nvme_vkv PROPERTIES
    OUTPUT_NAME test_nvme_vkv
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME nvme_vkv COMMAND phollama_test_nvme_vkv)

if(WIN32)
    add_test(NAME version COMMAND Phollama --version)
    add_test(NAME doctor COMMAND Phollama doctor --json)
else()
    add_executable(phollama_tests tests/test_all.cpp)
    target_link_libraries(phollama_tests PRIVATE phollama_core)
    set_target_properties(phollama_tests PROPERTIES
        OUTPUT_NAME test_all
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    if(UNIX AND NOT APPLE AND PHOLLAMA_ENABLE_CUDA AND PHOLLAMA_PORTABLE_BUILD)
        set_target_properties(phollama_tests PROPERTIES
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "\$ORIGIN/lib:\$ORIGIN/../lib/phollama:\$ORIGIN"
        )
        target_link_options(phollama_tests PRIVATE -Wl,--disable-new-dtags)
    endif()
    add_test(NAME phollama_tests COMMAND phollama_tests $<TARGET_FILE:Phollama>)
endif()

if(PHOLLAMA_BUILD_DESKTOP)
    set(PHOLLAMA_DESKTOP_COMMON
        desktop/src/server_launcher.cpp
        src/storage_config.cpp
        src/disk_cache_guard.cpp
        src/json.cpp
    )
    if(APPLE)
        add_executable(PhollamaDesktop MACOSX_BUNDLE
            desktop/src/desktop_macos.mm
            ${PHOLLAMA_DESKTOP_COMMON}
        )
        target_include_directories(PhollamaDesktop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/desktop/src)
        target_compile_options(PhollamaDesktop PRIVATE -fobjc-arc)
        target_link_libraries(PhollamaDesktop PRIVATE
            Threads::Threads
            phollama_computer_use
            "-framework Cocoa"
            "-framework WebKit"
            "-framework CoreFoundation"
            "-framework CoreServices"
        )
        set_target_properties(PhollamaDesktop PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
            MACOSX_BUNDLE_BUNDLE_NAME "Phollama"
            MACOSX_BUNDLE_GUI_IDENTIFIER "io.phollama.desktop"
            MACOSX_BUNDLE_SHORT_VERSION_STRING "${PHOLLAMA_VERSION_STR}"
            MACOSX_BUNDLE_BUNDLE_VERSION "${PHOLLAMA_VERSION_STR}"
            MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/desktop/packaging/macos/Info.plist.in"
        )
        if(TARGET Phollama)
            add_dependencies(PhollamaDesktop Phollama)
            add_custom_command(TARGET Phollama POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PhollamaDesktop>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Phollama>" "$<TARGET_FILE_DIR:PhollamaDesktop>/Phollama"
            )
            add_custom_command(TARGET PhollamaDesktop POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Phollama>" "$<TARGET_FILE_DIR:PhollamaDesktop>/Phollama"
            )
        endif()
    elseif(WIN32)
        add_executable(PhollamaDesktop WIN32
            desktop/src/desktop_windows.cpp
            ${PHOLLAMA_DESKTOP_COMMON}
        )
        target_include_directories(PhollamaDesktop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/desktop/src)
        target_compile_definitions(PhollamaDesktop PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
        target_link_libraries(PhollamaDesktop PRIVATE Threads::Threads phollama_computer_use ws2_32 shell32 ole32 oleaut32 user32 gdi32 uuid psapi)
        if(PHOLLAMA_WEBVIEW2_INCLUDE_DIR AND PHOLLAMA_WEBVIEW2_LIB)
            target_include_directories(PhollamaDesktop PRIVATE "${PHOLLAMA_WEBVIEW2_INCLUDE_DIR}")
            target_link_libraries(PhollamaDesktop PRIVATE "${PHOLLAMA_WEBVIEW2_LIB}")
            target_compile_definitions(PhollamaDesktop PRIVATE PHOLLAMA_HAS_WEBVIEW2=1)
        endif()
        set_target_properties(PhollamaDesktop PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    elseif(UNIX)
        find_package(PkgConfig QUIET)
        if(PKG_CONFIG_FOUND)
            pkg_check_modules(PHOLLAMA_WEBKIT QUIET gtk+-3.0 webkit2gtk-4.1)
            if(NOT PHOLLAMA_WEBKIT_FOUND)
                pkg_check_modules(PHOLLAMA_WEBKIT QUIET gtk+-3.0 webkit2gtk-4.0)
            endif()
        endif()
        if(PHOLLAMA_WEBKIT_FOUND)
            add_executable(PhollamaDesktop
                desktop/src/desktop_linux.cpp
                ${PHOLLAMA_DESKTOP_COMMON}
            )
            target_include_directories(PhollamaDesktop PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CMAKE_CURRENT_SOURCE_DIR}/desktop/src
                ${PHOLLAMA_WEBKIT_INCLUDE_DIRS}
            )
            target_link_libraries(PhollamaDesktop PRIVATE Threads::Threads phollama_computer_use ${PHOLLAMA_WEBKIT_LIBRARIES})
            target_compile_options(PhollamaDesktop PRIVATE ${PHOLLAMA_WEBKIT_CFLAGS_OTHER})
            set_target_properties(PhollamaDesktop PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
        else()
            message(STATUS "Phollama: GTK3/WebKitGTK not found; skipping PhollamaDesktop target")
        endif()
    endif()
endif()
