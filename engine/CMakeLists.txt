cmake_minimum_required(VERSION 3.18)
project(argus_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(ARGUS_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ARGUS_LLAMA_SRC "${ARGUS_REPO_ROOT}/scratch/llama.cpp-v240" CACHE PATH "Path to reference llama.cpp source tree")
set(ARGUS_LLAMA_BIN "${ARGUS_LLAMA_SRC}/build-cuda/bin" CACHE PATH "Path to built libllama/libggml shared libraries")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# G2 independent ARGUS native core: ZERO libllama include path or link dependency.
add_library(argus_native_core SHARED
    src/argus_gguf_loader.cpp
    src/argus_gguf_kv.cpp
    src/argus_buffer_pool.cpp
    src/argus_residency.cpp
)

target_compile_options(argus_native_core PRIVATE -Wall -Wextra)
target_include_directories(argus_native_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ARGUS_REPO_ROOT}/argus_cache/csrc"
        "${ARGUS_LLAMA_SRC}/ggml/include"
)
target_link_directories(argus_native_core PRIVATE "${ARGUS_LLAMA_BIN}")
target_link_libraries(argus_native_core PRIVATE ggml-base)
set_target_properties(argus_native_core PROPERTIES
    VERSION 1.0.0
    SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${ARGUS_LLAMA_BIN}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

# G3 independent ARGUS native runtime: ZERO libllama include path or link dependency.
add_library(argus_native_runtime SHARED
    src/argus_arch_desc.cpp
    src/argus_weight_loader.cpp
    src/argus_kv_cache.cpp
    src/argus_qwen2_graph.cpp
    src/argus_qwen2_runner.cpp
    src/argus_tokenizer.cpp
)

target_compile_options(argus_native_runtime PRIVATE -Wall -Wextra)
target_include_directories(argus_native_runtime
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ARGUS_REPO_ROOT}/argus_cache/csrc"
        "${ARGUS_LLAMA_SRC}/ggml/include"
)
target_link_directories(argus_native_runtime PRIVATE "${ARGUS_LLAMA_BIN}")
target_link_libraries(argus_native_runtime PUBLIC argus_native_core PRIVATE ggml ggml-base)
set_target_properties(argus_native_runtime PROPERTIES
    VERSION 1.0.0
    SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${ARGUS_LLAMA_BIN}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

# G3.9 independent ARGUS native C ABI engine: ZERO libllama include path or link dependency!
add_library(argus_native_engine SHARED
    src/argus_native_abi_lifecycle.cpp
    src/argus_native_abi_exec.cpp
)

target_compile_definitions(argus_native_engine PRIVATE ARGUS_ENGINE_BUILD=1)
target_compile_options(argus_native_engine PRIVATE -Wall -Wextra -fvisibility=hidden)
target_link_options(argus_native_engine PRIVATE -Wl,--allow-shlib-undefined)
target_include_directories(argus_native_engine
    PUBLIC
        "${ARGUS_REPO_ROOT}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ARGUS_REPO_ROOT}/argus_cache/csrc"
        "${ARGUS_LLAMA_SRC}/ggml/include"
)
target_link_directories(argus_native_engine PRIVATE "${ARGUS_LLAMA_BIN}")
target_link_libraries(argus_native_engine PRIVATE argus_native_runtime argus_native_core ggml ggml-base)
set_target_properties(argus_native_engine PROPERTIES
    VERSION 1.0.0
    SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${ARGUS_LLAMA_BIN}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

add_library(argus_engine SHARED
    src/llama_ref_lifecycle.cpp
    src/llama_ref_exec.cpp
)

target_compile_definitions(argus_engine PRIVATE ARGUS_ENGINE_BUILD=1)
if(EXISTS "${ARGUS_LLAMA_BIN}/libggml-cuda.so")
    target_compile_definitions(argus_engine PRIVATE ARGUS_CUDA=1)
elseif(EXISTS "${ARGUS_LLAMA_BIN}/libggml-hip.so")
    target_compile_definitions(argus_engine PRIVATE ARGUS_HIP=1)
elseif(EXISTS "${ARGUS_LLAMA_BIN}/libggml-vulkan.so")
    target_compile_definitions(argus_engine PRIVATE ARGUS_VULKAN=1)
endif()
target_compile_options(argus_engine PRIVATE -Wall -Wextra -fvisibility=hidden)
target_link_options(argus_engine PRIVATE -Wl,--allow-shlib-undefined)

target_include_directories(argus_engine
    PUBLIC
        "${ARGUS_REPO_ROOT}/include"
    PRIVATE
        "${ARGUS_REPO_ROOT}/argus_cache/csrc"
        "${ARGUS_LLAMA_SRC}/include"
        "${ARGUS_LLAMA_SRC}/ggml/include"
)

target_link_directories(argus_engine PRIVATE "${ARGUS_LLAMA_BIN}")
target_link_libraries(argus_engine PRIVATE llama ggml ggml-base)

set_target_properties(argus_engine PROPERTIES
    VERSION 1.0.0
    SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${ARGUS_LLAMA_BIN}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
