llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-layer-shapes.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-kv-room-shadow.cpp
    llama-kv-block.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-pp-scheduler.cpp
    llama-lazy-range-record.cpp
    llama-lazy-storage.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-moe-profile.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-tensor-class.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

find_package(Threads REQUIRED)
function(llama_configure_core target backend)
    set_target_properties(${target} PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 16)
    target_include_directories(${target} PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
    target_include_directories(${target} PUBLIC ../include)
    target_compile_features   (${target} PRIVATE cxx_std_17) # don't bump
    target_link_libraries(${target} PUBLIC ${backend} PRIVATE Threads::Threads)
    if (BUILD_SHARED_LIBS)
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
endfunction()

llama_configure_core(llama ggml)
if (BUILD_SHARED_LIBS)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

# Use the same model unity batches, but not the production dispatcher's DSO
# closure. Only the executable embeds the SYCL backend objects.
if (LLAMA_BUILD_TESTS AND LLAMA_BUILD_COMMON AND TARGET ggml-sycl-private-fixtures AND GGML_SYCL_F16)
    get_target_property(_llama_sources llama SOURCES)
    add_library(llama-q4r STATIC EXCLUDE_FROM_ALL ${_llama_sources})
    llama_configure_core(llama-q4r ggml-private-test-registry)
    target_link_libraries(llama-q4r PUBLIC ggml-cpu)
    target_compile_definitions(llama-q4r PUBLIC GGML_USE_CPU GGML_SYCL_F16)
endif()
