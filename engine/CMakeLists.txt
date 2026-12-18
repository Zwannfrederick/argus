cmake_minimum_required(VERSION 3.18)
# Product release version (SemVer) is strictly decoupled from the C ABI SONAME/SOVERSION (1.0.0 / 1).
project(zwaan_engine VERSION 0.1.0 LANGUAGES C CXX)
set(ZWAAN_PRODUCT_VERSION "0.1.0-alpha.2")
set(ZWAAN_ABI_SO_VERSION "1.0.0")
set(ZWAAN_ABI_SOVERSION "1")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(ZWAAN_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ARGUS_LLAMA_SRC "${ZWAAN_REPO_ROOT}/scratch/llama.cpp-v240" CACHE PATH "Path to reference llama.cpp source tree")
set(ARGUS_LLAMA_BIN "${ARGUS_LLAMA_SRC}/build-cuda/bin" CACHE PATH "Path to built libllama/libggml shared libraries")
set(ZWAAN_GGML_INCLUDE_DIR "${ARGUS_LLAMA_SRC}/ggml/include" CACHE PATH "Path to GGML headers")
set(ZWAAN_GGML_LIB_DIR "${ARGUS_LLAMA_BIN}" CACHE PATH "Path to built libggml shared libraries")
set(ZWAAN_OUTPUT_DIR "${ZWAAN_GGML_LIB_DIR}" CACHE PATH "Output directory for built shared libraries")

option(ZWAAN_BUILD_REFERENCE "Build temporary llama.cpp reference adapter libraries" ON)
option(ZWAAN_BUILD_LEGACY_ARGUS_LIBS "Build legacy libargus_* compatibility shared libraries" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------- Shared Object Libraries (compile once) ----------

add_library(zwaan_native_core_objs OBJECT
    src/argus_gguf_loader.cpp
    src/argus_gguf_kv.cpp
    src/argus_buffer_pool.cpp
    src/argus_residency.cpp
)
target_compile_options(zwaan_native_core_objs PRIVATE -Wall -Wextra)
target_include_directories(zwaan_native_core_objs
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ZWAAN_REPO_ROOT}/argus_cache/csrc"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

add_library(zwaan_native_runtime_objs OBJECT
    src/argus_arch_desc.cpp
    src/argus_weight_loader.cpp
    src/argus_kv_cache.cpp
    src/argus_qwen2_graph.cpp
    src/argus_qwen2_runner.cpp
    src/argus_tokenizer.cpp
)
target_compile_options(zwaan_native_runtime_objs PRIVATE -Wall -Wextra)
target_include_directories(zwaan_native_runtime_objs
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ZWAAN_REPO_ROOT}/argus_cache/csrc"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

add_library(zwaan_native_abi_objs OBJECT
    src/argus_native_abi_lifecycle.cpp
    src/argus_native_abi_exec.cpp
    src/zwaan_abi_shim.cpp
)
target_compile_definitions(zwaan_native_abi_objs PRIVATE ARGUS_ENGINE_BUILD=1 ZWAAN_ENGINE_BUILD=1)
target_compile_options(zwaan_native_abi_objs PRIVATE -Wall -Wextra -fvisibility=hidden)
target_include_directories(zwaan_native_abi_objs
    PUBLIC
        "${ZWAAN_REPO_ROOT}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_REPO_ROOT}/argus_cache/csrc"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

# ---------- Canonical Zwaan Native Shared Libraries (ZERO libllama dependency) ----------

add_library(zwaan_native_core SHARED $<TARGET_OBJECTS:zwaan_native_core_objs>)
target_link_directories(zwaan_native_core PRIVATE "${ZWAAN_GGML_LIB_DIR}")
target_link_libraries(zwaan_native_core PRIVATE ggml-base)
set_target_properties(zwaan_native_core PROPERTIES
    VERSION ${ZWAAN_ABI_SO_VERSION}
    SOVERSION ${ZWAAN_ABI_SOVERSION}
    LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH TRUE
)

add_library(zwaan_native_runtime SHARED $<TARGET_OBJECTS:zwaan_native_runtime_objs>)
target_link_directories(zwaan_native_runtime PRIVATE "${ZWAAN_GGML_LIB_DIR}")
target_link_libraries(zwaan_native_runtime PUBLIC zwaan_native_core PRIVATE ggml ggml-base ${CMAKE_DL_LIBS})
set_target_properties(zwaan_native_runtime PROPERTIES
    VERSION ${ZWAAN_ABI_SO_VERSION}
    SOVERSION ${ZWAAN_ABI_SOVERSION}
    LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH TRUE
)

add_library(zwaan_native_engine SHARED $<TARGET_OBJECTS:zwaan_native_abi_objs>)
target_link_options(zwaan_native_engine PRIVATE -Wl,--allow-shlib-undefined)
target_link_directories(zwaan_native_engine PRIVATE "${ZWAAN_GGML_LIB_DIR}")
target_link_libraries(zwaan_native_engine PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${CMAKE_DL_LIBS})
set_target_properties(zwaan_native_engine PROPERTIES
    VERSION ${ZWAAN_ABI_SO_VERSION}
    SOVERSION ${ZWAAN_ABI_SOVERSION}
    LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH TRUE
)

# ---------- Legacy ARGUS Compatibility Shared Libraries (transition) ----------

if(ZWAAN_BUILD_LEGACY_ARGUS_LIBS)
    add_library(argus_native_core SHARED $<TARGET_OBJECTS:zwaan_native_core_objs>)
    target_link_directories(argus_native_core PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_core PRIVATE ggml-base)
    set_target_properties(argus_native_core PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    add_library(argus_native_runtime SHARED $<TARGET_OBJECTS:zwaan_native_runtime_objs>)
    target_link_directories(argus_native_runtime PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_runtime PUBLIC argus_native_core PRIVATE ggml ggml-base ${CMAKE_DL_LIBS})
    set_target_properties(argus_native_runtime PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    add_library(argus_native_engine SHARED $<TARGET_OBJECTS:zwaan_native_abi_objs>)
    target_link_options(argus_native_engine PRIVATE -Wl,--allow-shlib-undefined)
    target_link_directories(argus_native_engine PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_engine PRIVATE argus_native_runtime argus_native_core ggml ggml-base ${CMAKE_DL_LIBS})
    set_target_properties(argus_native_engine PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

# ---------- Optional Temporary Reference Adapter (llama.cpp) ----------

if(ZWAAN_BUILD_REFERENCE)
    add_library(zwaan_ref_objs OBJECT
        src/llama_ref_lifecycle.cpp
        src/llama_ref_exec.cpp
        src/zwaan_abi_shim.cpp
    )
    target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_ENGINE_BUILD=1 ZWAAN_ENGINE_BUILD=1)
    if(EXISTS "${ARGUS_LLAMA_BIN}/libggml-cuda.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_CUDA=1)
    elseif(EXISTS "${ARGUS_LLAMA_BIN}/libggml-hip.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_HIP=1)
    elseif(EXISTS "${ARGUS_LLAMA_BIN}/libggml-vulkan.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_VULKAN=1)
    endif()
    target_compile_options(zwaan_ref_objs PRIVATE -Wall -Wextra -fvisibility=hidden)
    target_include_directories(zwaan_ref_objs
        PUBLIC
            "${ZWAAN_REPO_ROOT}/include"
        PRIVATE
            "${ZWAAN_REPO_ROOT}/argus_cache/csrc"
            "${ARGUS_LLAMA_SRC}/include"
            "${ZWAAN_GGML_INCLUDE_DIR}"
    )

    add_library(zwaan_engine SHARED $<TARGET_OBJECTS:zwaan_ref_objs>)
    target_link_options(zwaan_engine PRIVATE -Wl,--allow-shlib-undefined)
    target_link_directories(zwaan_engine PRIVATE "${ARGUS_LLAMA_BIN}")
    target_link_libraries(zwaan_engine PRIVATE llama ggml ggml-base)
    set_target_properties(zwaan_engine PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    if(ZWAAN_BUILD_LEGACY_ARGUS_LIBS)
        add_library(argus_engine SHARED $<TARGET_OBJECTS:zwaan_ref_objs>)
        target_link_options(argus_engine PRIVATE -Wl,--allow-shlib-undefined)
        target_link_directories(argus_engine PRIVATE "${ARGUS_LLAMA_BIN}")
        target_link_libraries(argus_engine PRIVATE llama ggml ggml-base)
        set_target_properties(argus_engine PROPERTIES
            VERSION ${ZWAAN_ABI_SO_VERSION}
            SOVERSION ${ZWAAN_ABI_SOVERSION}
            LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endif()
