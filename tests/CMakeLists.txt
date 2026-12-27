find_package(Threads REQUIRED)

llama_add_compile_flags()

# Intel's SYCL link step records transient icpx/ocloc objects (written under
# $TMPDIR) in the linker depfile and then deletes them. Ninja sees a dependency
# that no longer exists and relinks the target on every build, forever. Same
# remedy as ggml/src/ggml-sycl/CMakeLists.txt and tools/CMakeLists.txt; it is a
# directory-scoped variable, so each directory holding an icpx-linked target
# needs its own copy. Four targets here link with -fsycl and were permanently
# dirty: test-sycl-fattn-onednn-gates, test-sycl-kernel-profiler,
# test-unified-cache-unpin-event, test-sycl-zone-reset-live-refusal.
# test-sycl-link-depends-coverage.py is the gate that keeps this from being
# forgotten in a fifth directory. See llama.cpp-9ubg.
if (CMAKE_GENERATOR STREQUAL "Ninja" AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set(CMAKE_CXX_LINK_DEPENDS_USE_LINKER FALSE)
endif()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    # Upstream writes several labels as one space-joined string ("model behavior backend"). Split it, so
    # each is a label of its own: kept whole, the anchored `-LE '...|^model$'` of the CLAUDE.md form-2
    # sweep would not match it and the sweep would run a model loader.
    string(REPLACE " " ";" LLAMA_TEST_LABEL "${LLAMA_TEST_LABEL}")
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    # Upstream writes several labels as one space-joined string ("model behavior backend"). Split it, so
    # each is a label of its own: kept whole, the anchored `-LE '...|^model$'` of the CLAUDE.md form-2
    # sweep would not match it and the sweep would run a model loader.
    string(REPLACE " " ";" LLAMA_TEST_LABEL "${LLAMA_TEST_LABEL}")
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Runs a pytest-style Python test file (module-level test_* functions, no
# __main__ guard) under the interpreter given as `target`.
#
# Such a file MUST be handed to pytest: `python3 <file>` would define the test
# functions, call none of them, and exit 0 for any state of the code under
# test. A plain script with a __main__ guard does NOT belong here -- register
# those with llama_test_cmd so they still run on a machine lacking pytest.
#
# Required args:
# - SCRIPT: path to the .py file
# Optional args:
# - NAME: name of the test (defaults to the script file name without extension)
# - LABEL: label(s) for the test (defaults to main)
# - TIMEOUT: per-test timeout in seconds (defaults to ctest's own default)
# - WORKING_DIRECTORY
function(llama_test_pytest target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME SCRIPT TIMEOUT WORKING_DIRECTORY)
    # LABEL is multi-valued so a ";"-joined list survives: ARGN flattens it into
    # separate arguments, and a one-value LABEL would silently keep only the
    # first and drop the rest into UNPARSED_ARGUMENTS.
    set(multiValueArgs LABEL)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_SCRIPT)
        message(FATAL_ERROR "llama_test_pytest: SCRIPT is required")
    endif()
    if (LLAMA_TEST_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "llama_test_pytest: unexpected arguments: ${LLAMA_TEST_UNPARSED_ARGUMENTS}")
    endif()
    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    # Every pytest-run script is a python gate: `ctest -L python` is the census of them, and a registration without the
    # label is invisible to it (llama.cpp-gogg). test-sycl-gate-registration-audit.py --census enforces it.
    if (NOT "python" IN_LIST LLAMA_TEST_LABEL)
        list(APPEND LLAMA_TEST_LABEL python)
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_NAME ${LLAMA_TEST_SCRIPT} NAME_WE)
    endif()

    # Exit 77 (skip) when pytest is not installed, then hand the file to
    # pytest. Probing at run time rather than at configure time keeps the test
    # registered on every machine, so a missing pytest surfaces as ctest
    # "Skipped" -- distinguishable from both "not registered" and "Passed".
    # A configure-time bail-out would instead leave `ctest -N` reporting
    # "Total Tests: 0", byte-identical to the test never having been added.
    #
    # pytest.main's exit code 5 ("no tests collected") is deliberately left as
    # a failure, so a file that stops collecting tests cannot pass vacuously.
    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
            -c [=[
import importlib.util
import sys
if importlib.util.find_spec('pytest') is None:
    sys.exit(77)
import pytest
sys.exit(pytest.main(['-q', sys.argv[1]]))
]=]
            ${LLAMA_TEST_SCRIPT})

    set_tests_properties(${TEST_NAME} PROPERTIES
        LABELS "${LLAMA_TEST_LABEL}"
        SKIP_RETURN_CODE 77)
    if (DEFINED LLAMA_TEST_TIMEOUT)
        set_tests_properties(${TEST_NAME} PROPERTIES TIMEOUT ${LLAMA_TEST_TIMEOUT})
    endif()
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    # Upstream writes several labels as one space-joined string ("model behavior backend"). Split it, so
    # each is a label of its own: kept whole, the anchored `-LE '...|^model$'` of the CLAUDE.md form-2
    # sweep would not match it and the sweep would run a model loader.
    string(REPLACE " " ";" LLAMA_TEST_LABEL "${LLAMA_TEST_LABEL}")
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    # Exit 77 is the skip status, matching llama_test_pytest above and the
    # test-sycl-*-policy.sh family. Without it a test that skips at run time --
    # the model-requiring ones via test_skip_no_model() in tests/test-skip.h --
    # would be reported "Passed", indistinguishable from a run that did the
    # work. Set here rather than per-registration so no future model-requiring
    # test can be added without it (llama.cpp-nwip).
    set_tests_properties(${TEST_TARGET} PROPERTIES
        LABELS "${LLAMA_TEST_LABEL}"
        SKIP_RETURN_CODE 77)
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# llama.cpp-7fmt: the context a load holds KV room for, resolved from llama_model_params::n_ctx_hint: 0 no room, a
# named hint as given (padded), and LLAMA_N_CTX_HINT_DEFAULT the model's default context, n_ctx_train padded as
# llama_context pads it. Header-only (src/llama-n-ctx-hint.h), so it needs no internal export. No model, no device.
llama_build_and_test(test-n-ctx-hint-resolve.cpp)

# llama.cpp-9bww: the KV cache types of a context given none, and the planner hint beside them. No model, no device.
llama_build_and_test(test-kv-type-default.cpp LABEL behavior)

# llama.cpp-d9ds: the tree of drafted candidates and the walk over it (common/draft-tree.h). No model, no device.
llama_build_and_test(test-draft-tree.cpp LABEL behavior)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama llama-common)
    llama_build_and_test(test-sampling-coupled.cpp  LABEL behavior  LINK llama llama-common)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-lazy-mode-resolve.cpp)
    llama_build_and_test(test-cpu-dispatch-buffers.cpp)
    llama_build_and_test(test-host-mem-plan.cpp)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-ngram-copy.cpp LABEL behavior)
    llama_build_and_test(test-kv-size-mirror.cpp LABEL behavior)
    target_include_directories(test-kv-size-mirror PRIVATE ${PROJECT_SOURCE_DIR}/src)
    if (GGML_CPU AND NOT GGML_BACKEND_DL)
        llama_build_and_test(test-inkling2-mix-repeat.cpp LABEL hostonly)
        target_include_directories(test-inkling2-mix-repeat PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/models)
        # Inkling Task 30a (llama.cpp-jhl5): Inkling's rel-bias attention at n_kv 1M, sized by gallocr; no compute, no device
        # needs POSIX mmap and a 64-bit size_t
        if (NOT WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
            llama_build_and_test(test-inkling2-rel-attn-alloc.cpp LABEL hostonly LINK ggml)
        endif()
        # Inkling Task 30c (llama.cpp-39ed) and Inkling Task 30d (llama.cpp-x9fc): ggml_flash_attn_ext_set_rel_bias, its asserts and the CPU kernel; no device.
        # The death cases fork a child (POSIX), so not on Windows.
        if (NOT WIN32)
            llama_build_and_test(test-flash-attn-rel-bias.cpp LABEL hostonly LINK ggml)
        endif()
    endif()
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    if (NOT WIN32)
        # the server's tree drafting (--spec-draft-tree), in this process, on a tiny target and DFlash2 draft written by
        # the test (d9ds). Loads models, so `model`; CPU only
        llama_build_and_test(test-server-draft-tree.cpp LABEL model)
        target_include_directories(test-server-draft-tree PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-server-draft-tree PRIVATE server-context)
        if (GGML_SYCL)
            set_tests_properties(test-server-draft-tree PROPERTIES
                ENVIRONMENT
                "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
        endif()
    endif()
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    # Gates -x/--exclude of test-llama-archs (llama.cpp-fepd). Inside this block, not beside
    # test-archs-table below, because test-archs-exclude.cpp calls llm_arch_all()/llm_arch_name(),
    # internal symbols not exported with LLAMA_API -- the reason for the NOT WIN32 OR NOT
    # BUILD_SHARED_LIBS guard in the first place. (test-llama-archs itself now builds outside
    # the guard: it reaches the arch tables only through the exports in src/llama-ext.h.)
    # It still loads no model and touches no device.
    #
    # On the name: NOT test-llama-archs-exclude. Four CI workflows carry `ctest -E
    # "test-llama-archs"` and -E is an UNANCHORED regex, so that name would be swallowed by the
    # pattern meant for the test it gates, and the gate would silently never run. See the note
    # on test-archs-table below -- this is the same trap, already sprung once.
    llama_build_and_test(test-archs-exclude.cpp)

    if (NOT WIN32)
        # The other half: that main() actually rejects a bad -x, which the unit test above
        # cannot see. Every invocation in the script exits inside argument parsing, so it never
        # reaches the model-loading sweep -- see the warning at the top of the script before
        # adding a probe to it.
        llama_test_cmd(
            bash
            NAME test-archs-exclude-cli
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-archs-exclude-cli.sh $<TARGET_FILE:test-llama-archs>
        )
        # The script exits 77 (skip) when the binary it drives was not built.
        set_tests_properties(test-archs-exclude-cli PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    # H5 of llama.cpp-zhcn (structural arm): init_reserve(s) spans s streams in every memory class.
    # Loads tiny models, so it carries `model`, the label the ctest sweep (form 2 in CLAUDE.md) excludes,
    # and is run by hand pinned to the discrete cards. Inside this block because it uses internal
    # symbols (src/llama-context.h and the memory classes).
    llama_build_and_test(test-context-measure-h5.cpp LABEL model)

    # H3i (2) and (3) of llama.cpp-zhcn: a refused allocation during a memory update reaches the
    # caller as FAILED and as llama_decode() == -2. Loads tiny models and swaps the CPU device's buffer
    # type for a refusing wrapper, so it is `model`-labelled and lead-run like the one above.
    llama_build_and_test(test-context-update-failure.cpp LABEL model)
    # H3i (4): a failed reserve reaches decode and encode as -2; loads a tiny model, so `model` as above.
    llama_build_and_test(test-context-reserve-failure.cpp LABEL model)
    # L6 of the layer shapes (zhcn C7g): the shapes llama publishes equal the tensors each memory kind
    # creates, on tiny CPU models. `model` as above.
    llama_build_and_test(test-layer-shapes.cpp LABEL model)

    # The measure-only llama_context (zhcn C7h): one MEASURE on a scheduler of its own, no allocation, no
    # log lines, the real context's compute peak. CPU only, tiny synthetic models. `model` as above.
    llama_build_and_test(test-measure-context.cpp LABEL model)

    # The match of the DFlash-2 drafter's grouped convolution (llama.cpp-c0a4), on the graph the model builds for a
    # drafter as wide as Muse Glimmer's (metadata only: no weight is allocated or read). CPU only. `model` as above.
    llama_build_and_test(test-sycl-dflash-conv-plan.cpp LABEL "model fusion sycl")
    target_include_directories(test-sycl-dflash-conv-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    if (GGML_SYCL)
        set_tests_properties(test-sycl-dflash-conv-plan PROPERTIES
            ENVIRONMENT
            "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    endif()

    # The k-pool sizes of a per-stream reserve context, on a tiny CPU qwen4exp model. `model` as above.
    llama_build_and_test(test-memory-hybrid-idx-reserve.cpp LABEL model)

    # llama.cpp-gvfm: a device without the K/V row-list op switches it off and attention stays on the device. Tiny
    # synthetic models on a fake device backed by the CPU. `model` as above.
    llama_build_and_test(test-llama-fused-kv-rows.cpp LABEL model)

    # A tree of candidate tokens decoded in one pass, against ordinary chains, on a tiny CPU model (d9ds).
    # `model` as above; "--device NAME" runs the same checks on a GPU, by hand.
    llama_build_and_test(test-llama-tree.cpp LABEL model)

    # A rejected draft leaves no trace in the decode room (1yvn), on a tiny CPU model. `model` as above; with "-m MODEL"
    # the same arms run on a card, by hand.
    llama_build_and_test(test-kv-room-check-arms.cpp LABEL model)
endif()

llama_build(test-llama-archs.cpp)

# Every test from here to test-llama-context loads a model, generates one, or needs a fixture that does, so each
# carries `model`: the label the CLAUDE.md form-2 sweep (-LE '...|^model$') excludes, and the one
# scripts/check-ctest-safety-net.sh counts loaders by. Upstream labels them "main behavior backend"; the helpers
# split that string into separate labels, so `model` here is a label of its own.
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend model"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend model"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend model"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend model"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend model"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL "main model"
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp LABEL "main model" ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend model"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

# The model probes are manual. Only host checks run under CTest.
llama_build(test-fixed-prefix.cpp)
llama_build_and_test(test-fixed-prefix-routes.cpp LABEL "host")

add_executable(test-q4r-dot4-witness test-q4r-dot4-witness.cpp)
target_compile_features(test-q4r-dot4-witness PRIVATE cxx_std_17)
llama_test(test-q4r-dot4-witness LABEL "host")

# The private capture's split policy (llama.cpp-26jm): no backend, device or model.
add_executable(test-q4r-split-policy test-q4r-split-policy.cpp)
target_compile_features(test-q4r-split-policy PRIVATE cxx_std_17)
llama_test(test-q4r-split-policy LABEL "host")

# Do not use llama_build: this probe must neither install nor link llama-common.
if (TARGET llama-common-q4r)
    # Keep the carrier's C++ SYCL flags off the C implementation.
    add_library(q4r-sha256 OBJECT EXCLUDE_FROM_ALL ../vendor/hash/sha256/sha256.c)
    target_include_directories(q4r-sha256 PRIVATE ../vendor/hash)
    add_executable(test-q4r-history EXCLUDE_FROM_ALL test-q4r-history.cpp $<TARGET_OBJECTS:q4r-sha256>)
    target_compile_features(test-q4r-history PRIVATE cxx_std_17)
    target_link_libraries(test-q4r-history PRIVATE vendor::nlohmann)
    add_executable(test-q4r-fixed-prefix EXCLUDE_FROM_ALL test-fixed-prefix.cpp $<TARGET_OBJECTS:q4r-sha256>)
    target_include_directories(test-q4r-fixed-prefix PRIVATE ../src)
    target_compile_features(test-q4r-fixed-prefix PRIVATE cxx_std_17)
    target_compile_definitions(test-q4r-fixed-prefix PRIVATE GGML_SYCL_Q4R_PRIVATE=1)
    target_link_libraries(test-q4r-fixed-prefix PRIVATE llama-common-q4r ggml-sycl-private-fixtures)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(q4r_carriers test-q4r-fixed-prefix)
        if (TARGET test-sycl-f16-dot4)
            add_executable(test-q4r-dot4-device EXCLUDE_FROM_ALL test-sycl-f16-dot4.cpp)
            target_compile_features(test-q4r-dot4-device PRIVATE cxx_std_17)
            target_compile_definitions(test-q4r-dot4-device PRIVATE GGML_SYCL_Q4R_FIXTURE=1 GGML_SYCL_PRIVATE_TESTING=1)
            target_link_libraries(test-q4r-dot4-device PRIVATE ggml-sycl-private-fixtures ggml-cpu)
            list(APPEND q4r_carriers test-q4r-dot4-device)
        endif()
        if (TARGET ggml-sycl-private-fixtures)
            # The split policy's one guarded B70 check (llama.cpp-26jm). Manual: never under CTest.
            add_executable(test-q4r-split-policy-device EXCLUDE_FROM_ALL test-q4r-split-policy-device.cpp)
            target_compile_features(test-q4r-split-policy-device PRIVATE cxx_std_17)
            target_compile_definitions(test-q4r-split-policy-device PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
            target_link_libraries(test-q4r-split-policy-device PRIVATE ggml-sycl-private-fixtures ggml-cpu)
            list(APPEND q4r_carriers test-q4r-split-policy-device)
        endif()
        foreach(carrier IN LISTS q4r_carriers)
            add_custom_command(TARGET ${carrier} POST_BUILD
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-private-carrier-linkage.py
                        $<TARGET_FILE:${carrier}>
                VERBATIM)
        endforeach()
    endif()
endif()

# Gates the results table of test-llama-archs against the log output it shares a stream with
# (llama.cpp-to9m). Registered unconditionally and outside the block above: it drives the
# emitter in test-archs-table.h directly, so it loads no model, touches no device, and
# needs neither a vocab nor a backend.
#
# NOT named test-llama-archs-table, however obvious that name looks. Four CI workflows carry
# `ctest -E "test-llama-archs"` (build-apple.yml, build-openvino.yml x3) to disable the test
# this one gates, and `-E` is an UNANCHORED regex -- so that name is swallowed by the same
# pattern and the gate would silently never run. Measured: `ctest -N -E "test-llama-archs"`
# listed neither, `-E "^test-llama-archs$"` listed the gate. Anchoring the workflows would
# also fix it, but they are upstream files that a rebase reverts without a word, and the cost
# of losing that fix is a gate nobody knows has stopped running. A name the pattern cannot
# catch needs no upstream cooperation. Do not "tidy" this back.
llama_build_and_test(test-archs-table.cpp)

# Host-only gate for the batched-MoE MUL_MAT_ID coverage tables (llama.cpp-gx30).
# Deliberately built unconditionally and NOT under a SYCL guard: it includes only
# ggml.h plus a SYCL-free header, so it runs on any machine and needs no oneAPI
# and no GPU. Guarding it behind GGML_SYCL would make the one check that catches
# an over-advertised capability unavailable to exactly the agents who cannot
# build the backend.
llama_build_and_test(test-sycl-moe-mmvq-tables.cpp)
set_tests_properties(test-sycl-moe-mmvq-tables PROPERTIES LABELS "sycl;moe;source;hostonly")

# Host-only gate for the column-split form of the Q8_0 matvec: which shapes take it (few rows, long rows) on the two
# cards' compute-unit counts, and that its chunks read every quant of a row exactly once. Unguarded for the same reason
# as the table gate above: mmvq-launch-geometry.hpp includes nothing, so this needs no oneAPI and no GPU.
llama_build_and_test(test-sycl-mmvq-column-split-rule.cpp)
set_tests_properties(test-sycl-mmvq-column-split-rule PROPERTIES LABELS "sycl;mmvq;hostonly")
target_include_directories(test-sycl-mmvq-column-split-rule PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# MoE route-table stamp: pure invalidation-decision logic (perf-recovery epic,
# track B, llama.cpp-s6ac). No device or oneDNN dependency in the tested
# portion -- see ggml-sycl/moe-route-table.hpp. The header's only backend
# include is mem-handle.hpp, which pulls in <sycl/sycl.hpp>, so (unlike
# test-sycl-moe-mmvq-tables.cpp above) this target needs the SYCL include dir
# and -fsycl even though the tested logic itself touches no device. The WHOLE
# registration is gated -- not just the extra include/compile wiring -- so the
# target and its ctest entry simply don't exist on a GGML_SYCL=OFF or
# GGML_BACKEND_DL=ON configure; mirrors test-unified-cache-unpin-event's
# pattern below, but links no backend library since the header's inline
# function is self-contained.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-route-table-stamp.cpp)
    set_tests_properties(test-sycl-route-table-stamp PROPERTIES LABELS "sycl;moe;route-table")
    target_include_directories(test-sycl-route-table-stamp PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-route-table-stamp PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-route-table-stamp PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-route-table-stamp PRIVATE "-fsycl")
        target_link_options(test-sycl-route-table-stamp PRIVATE "-fsycl")
    endif()
endif()

# VRAM external headroom: pure default/floor arithmetic for the arena's
# driver-reserved headroom (perf-recovery epic, track D, llama.cpp-seno). No
# device or oneDNN dependency -- ggml-sycl/vram-headroom.hpp includes only
# <algorithm>/<cstddef>/<cstdlib>, not even mem-handle.hpp, so unlike
# test-sycl-route-table-stamp above this target needs neither the SYCL
# include dir nor -fsycl. Still registered under the same guard, adjacent to
# test-sycl-route-table-stamp, for consistency with the rest of this epic's
# SYCL-labelled test family.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-vram-headroom.cpp)
    set_tests_properties(test-sycl-vram-headroom PROPERTIES LABELS "sycl;vram-arena;headroom")
    target_include_directories(test-sycl-vram-headroom PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# MoE batch-1 decode host path (llama.cpp-yx28): the direct-dispatch admission
# and stamp decisions. ggml-sycl/moe-decode-hostpath.hpp includes only
# <cstdint>, so like test-sycl-vram-headroom it needs no SYCL wiring.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-decode-hostpath.cpp)
    set_tests_properties(test-sycl-moe-decode-hostpath PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-decode-hostpath PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# The event-chained hybrid decode route's record bookkeeping: why a held record's stamp misses, and the per-token
# count GGML_SYCL_MOE_HYBRID_RECORD_TRACE prints. ggml-sycl/moe-hybrid-record.hpp includes the standard library,
# moe-storage-change-log.hpp (the standard library alone) and moe-decode-hostpath.hpp (which needs ggml.h for its
# types only), so the test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-moe-hybrid-record test-sycl-moe-hybrid-record.cpp)
    target_include_directories(test-sycl-moe-hybrid-record PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src
                                                                   ${CMAKE_SOURCE_DIR}/ggml/include)
    add_test(NAME test-sycl-moe-hybrid-record COMMAND test-sycl-moe-hybrid-record)
    set_tests_properties(test-sycl-moe-hybrid-record PROPERTIES LABELS "sycl;moe;hostonly" TIMEOUT 30)
endif()

# Which MXFP4 MoE passes of a few rows take the decode expert route (llama.cpp-g7v8), and the decode state the row
# count keys. ggml-sycl/moe-rows-decode.hpp takes only enum values from ggml.h, so the test links nothing.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-moe-rows-decode test-sycl-moe-rows-decode.cpp)
    target_include_directories(test-sycl-moe-rows-decode PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src
                                                                 ${CMAKE_SOURCE_DIR}/ggml/include)
    add_test(NAME test-sycl-moe-rows-decode COMMAND test-sycl-moe-rows-decode)
    set_tests_properties(test-sycl-moe-rows-decode PROPERTIES LABELS "sycl;moe;hostonly" TIMEOUT 30)
endif()

# The same route from a prompt: a last micro-batch of a few rows after full ones. It loads a GPT-OSS model onto the GPU
# (argument or LLAMACPP_TEST_MODELFILE; skips without one), so it carries the model label and no sweep runs it.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-rows-prompt-tail.cpp LABEL "model sycl moe g7v8")
endif()

# The copy-on-write chunked vector the placement plan's entries live in: a copy shares its chunks, a write clones only
# the chunk it lands in, and a const read clones nothing. ggml-sycl/cow-chunked-vector.hpp includes only the standard
# library, so the test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-cow-chunked-vector test-sycl-cow-chunked-vector.cpp)
    target_include_directories(test-sycl-cow-chunked-vector PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    add_test(NAME test-sycl-cow-chunked-vector COMMAND test-sycl-cow-chunked-vector)
    set_tests_properties(test-sycl-cow-chunked-vector PROPERTIES LABELS "sycl;hostonly" TIMEOUT 30)
endif()

# Which Qwen4 MoE blocks the one-launch decode chain takes and why it declines the others (ggml-sycl/qwen4-decode-moe.hpp).
# The plan part needs no SYCL, so the test builds graphs and links ggml-base only: no SYCL runtime, no device.
llama_build_and_test(test-sycl-qwen4-decode-moe-plan.cpp LABEL "sycl hostonly" LINK ggml-base)
target_include_directories(test-sycl-qwen4-decode-moe-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src
                                                                  ${PROJECT_SOURCE_DIR}/ggml/src/ggml-sycl)

# The same for the two fused ranges of a resident Qwen4 recurrent layer (ggml-sycl/qwen4-decode-gdn.hpp), and their
# kernels' arithmetic against the ggml CPU ops, which needs ggml-cpu.
llama_build_and_test(test-sycl-qwen4-decode-gdn-plan.cpp LABEL "sycl hostonly" LINK ggml-cpu ggml-base)
target_include_directories(test-sycl-qwen4-decode-gdn-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src
                                                                  ${PROJECT_SOURCE_DIR}/ggml/src/ggml-sycl)

# An NVFP4 KV cache (llama.cpp-o6kh): the block ggml-sycl/nvfp4-row.hpp computes against ggml's quantizer, and the
# planner's bytes for a quantized layer. It loads the backend library and opens no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build(test-sycl-kv-nvfp4-plan.cpp)
    target_include_directories(test-sycl-kv-nvfp4-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src
                                                               ${PROJECT_SOURCE_DIR}/ggml/src/ggml-sycl)
    target_link_libraries(test-sycl-kv-nvfp4-plan PRIVATE ggml-sycl)
    target_compile_definitions(test-sycl-kv-nvfp4-plan PRIVATE $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-kv-nvfp4-plan PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-kv-nvfp4-plan PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-kv-nvfp4-plan PRIVATE "-fsycl")
        target_link_options(test-sycl-kv-nvfp4-plan PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-kv-nvfp4-plan)
    set_tests_properties(test-sycl-kv-nvfp4-plan PROPERTIES
        LABELS "sycl;hostonly"
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 120)
endif()

# The in-place compaction the unified cache's deferred-free walks drop their ready entries with: one pass, survivors in
# order, each drop destroyed as soon as its visit returns true. ggml-sycl/vector-compact.hpp includes only the standard
# library, so the test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-vector-compact test-sycl-vector-compact.cpp)
    target_include_directories(test-sycl-vector-compact PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    add_test(NAME test-sycl-vector-compact COMMAND test-sycl-vector-compact)
    set_tests_properties(test-sycl-vector-compact PROPERTIES LABELS "sycl;hostonly" TIMEOUT 30)
endif()

# The keyed handle bag the MoE pointer table's per-expert leases live in: every lease on one cache entry comes out by
# an index lookup, not a walk of the bag. ggml-sycl/keyed-handle-bag.hpp includes only the standard library, so the
# test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-keyed-handle-bag test-sycl-keyed-handle-bag.cpp)
    target_include_directories(test-sycl-keyed-handle-bag PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    add_test(NAME test-sycl-keyed-handle-bag COMMAND test-sycl-keyed-handle-bag)
    set_tests_properties(test-sycl-keyed-handle-bag PROPERTIES LABELS "sycl;hostonly" TIMEOUT 30)
endif()

# The CPU expert pool trace's per-job stamp sums and per-job line (llama.cpp-j6jf).
# ggml-sycl/cpu-expert-pool-stamps.hpp includes only the standard library, so the
# test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-cpu-expert-pool-stamps test-sycl-cpu-expert-pool-stamps.cpp)
    target_include_directories(test-sycl-cpu-expert-pool-stamps PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    add_test(NAME test-sycl-cpu-expert-pool-stamps COMMAND test-sycl-cpu-expert-pool-stamps)
    set_tests_properties(test-sycl-cpu-expert-pool-stamps PROPERTIES LABELS "sycl;moe;hostonly" TIMEOUT 30)
endif()

# The book of the CPU expert job signal ring (llama.cpp-qwn5): an entry's host-signalled device event is reset and
# reused only after its job signalled it, the pending scatter's half is gone, and the host waited a flush at least as
# late as the one that made the device wait on it. ggml-sycl/cpu-job-signal.hpp includes only the standard library,
# so the test links nothing: no SYCL runtime is loaded and no device is opened.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-cpu-job-signal-book test-sycl-cpu-job-signal-book.cpp)
    target_include_directories(test-sycl-cpu-job-signal-book PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    add_test(NAME test-sycl-cpu-job-signal-book COMMAND test-sycl-cpu-job-signal-book)
    set_tests_properties(test-sycl-cpu-job-signal-book PROPERTIES LABELS "sycl;moe;hostonly" TIMEOUT 30)
endif()

# Host-expert MoE result scatter (llama.cpp-cre6): the compact form (one copy into the planned scratch, one kernel
# placing rows by slot) against the per-run copies it replaces, on synthetic routings. ggml-sycl/moe-host-scatter.hpp
# includes only the standard library, so this needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-host-scatter.cpp)
    set_tests_properties(test-sycl-moe-host-scatter PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-host-scatter PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# The copy plan of the prompt's CPU island: how host-expert activation and result rows cross the device in
# blocks. ggml-sycl/moe-host-island.hpp includes the standard library, ggml.h and two SYCL-free headers, so this
# needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-host-island.cpp)
    set_tests_properties(test-sycl-moe-host-island PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-host-island PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# The per-(block, expert) routed-expert counters of the MoE hybrid decode and prompt routes, their hit-rate and
# top-N coverage summaries and their CSV text. ggml-sycl/moe-route-counts.hpp includes only the standard library, so
# this loads no model and needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-route-counts.cpp)
    set_tests_properties(test-sycl-moe-route-counts PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-route-counts PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# The expert swap policy of the MoE expert cache: decayed usage per (block, expert) from the route counts, and the
# resident/host pairs to exchange at a graph boundary. ggml-sycl/moe-swap-policy.hpp includes only the standard
# library, so this loads no model and needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-swap-policy.cpp)
    set_tests_properties(test-sycl-moe-swap-policy PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-swap-policy PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# The decode-boundary swap driver of the MoE expert cache: the policy, the pending admits, the restores and open
# slots, the host-room trim and the two summary lines, against a fake transaction. ggml-sycl/moe-swap-driver.hpp
# includes only the policy header and the standard library, so this loads no model and needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-swap-driver.cpp)
    set_tests_properties(test-sycl-moe-swap-driver PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-swap-driver PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# Decode/prompt classification of a scheduler split (llama.cpp-7pm2): MUL_MAT_ID is batch evidence and a split with
# no matmul keeps the previous phase. ggml-sycl/graph-phase.hpp includes only ggml.h; the test builds synthetic
# graphs on a no-alloc ggml context, so it needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-graph-phase.cpp)
    set_tests_properties(test-sycl-graph-phase PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-graph-phase PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# Per-split segmented-graph slots (llama.cpp-7pm2): the slot key (signature, names, storage identity) and the
# warmup/record/replay/direct state machine with LRU retirement and the churn guard.
# ggml-sycl/graph-segment-cache.hpp includes only standard headers, so the test needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-graph-segment-cache.cpp)
    set_tests_properties(test-sycl-graph-segment-cache PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-graph-segment-cache PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# MoE graph preload memo (llama.cpp-7pm2): per-tensor, per-device stamps of the preload outcome, and the verdict that
# lets an all-host expert tensor stay a direct node. ggml-sycl/moe-graph-preload-stamp.hpp includes only
# <cstddef>/<cstdint>, so the test needs no SYCL wiring.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-moe-graph-preload-stamp.cpp)
    set_tests_properties(test-sycl-moe-graph-preload-stamp PROPERTIES LABELS "sycl;moe;hostonly")
    target_include_directories(test-sycl-moe-graph-preload-stamp PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# KV cache tensor name -> layer id (llama.cpp-4ot7): the tiered KV buffer remaps each tensor onto its
# layer's allocation by this id, and a name-tagged cache ("cache_idx_k_l3") used to parse as no layer.
# ggml-sycl/kv-cache-tensor-name.hpp includes only <climits>/<cstring>: no SYCL, no ggml, no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-kv-cache-tensor-name.cpp)
    set_tests_properties(test-sycl-kv-cache-tensor-name PROPERTIES LABELS "sycl;kv;hostonly")
    target_include_directories(test-sycl-kv-cache-tensor-name PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# oneDNN SDPA query-row chunking (llama.cpp-jwjz): one execute's Graph scratch is H_q x rows x n_kv x 6 bytes,
# so the route splits an op's query rows to keep every execute under a budget. ggml-sycl/fattn-onednn-chunk.hpp
# includes only standard headers, so the test needs no device. test-sycl-fattn-onednn-chunk-source (registered
# with the other oneDNN source gates below) pins that the dispatcher uses it at half the DIRECT cap.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-fattn-onednn-chunk.cpp)
    set_tests_properties(test-sycl-fattn-onednn-chunk PROPERTIES LABELS "sycl;onednn;hostonly")
    target_include_directories(test-sycl-fattn-onednn-chunk PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# Causal row tiles of the oneDNN FlashAttention route: the predicate that proves a mask is the start-0 causal mask
# and the tile arithmetic. ggml-sycl/fattn-causal-tile.hpp includes only standard headers, so the test needs no device.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-fattn-causal-tile.cpp)
    set_tests_properties(test-sycl-fattn-causal-tile PROPERTIES LABELS "sycl;onednn;hostonly")
    target_include_directories(test-sycl-fattn-causal-tile PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
endif()

# WOQ-MXFP4 capability spike: does this device's oneDNN build a matmul with
# f16 src, f4_e2m1 weights, and e8m0 grouped-{32,1} scales directly (perf-
# recovery epic, track C gate, llama.cpp-4m9p)? Unlike test-sycl-route-table-
# stamp above, this one calls real oneDNN entry points (primitive_desc,
# sycl_interop::make_engine/make_stream, prim.execute), so it needs actual
# DNNL::dnnl symbols, not just headers. That imported target is created by
# ggml/src/ggml-sycl/CMakeLists.txt's find_package(DNNL), which is directory-
# scoped to that subtree and not visible from here; re-issuing find_package
# (DNNL) in this directory is the standard fix -- the search itself is
# cached, so the second call is cheap, and it creates the target locally so
# it can be linked here. Exit codes: 0 = supported & numerics match (rel err
# <= 2e-2), 42 = primitive creation refused (documented RED outcome), 1 =
# wrong numerics, 43 = dnnl runtime error after primitive creation, 77 = no
# GPU (inherited SKIP_RETURN_CODE from llama_build_and_test).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-onednn-woq-mxfp4.cpp)
    set_tests_properties(test-onednn-woq-mxfp4 PROPERTIES LABELS "sycl;onednn;woq;mxfp4;tdd")
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-onednn-woq-mxfp4 PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-onednn-woq-mxfp4 PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-onednn-woq-mxfp4 PRIVATE "-fsycl")
        target_link_options(test-onednn-woq-mxfp4 PRIVATE "-fsycl")
    endif()
    find_package(DNNL QUIET)
    if (TARGET DNNL::dnnl)
        target_link_libraries(test-onednn-woq-mxfp4 PRIVATE DNNL::dnnl)
        # ggml-sycl/dnnl-deterministic.hpp: the attribute production builds with.
        target_include_directories(test-onednn-woq-mxfp4 PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    else()
        message(WARNING "test-onednn-woq-mxfp4: DNNL::dnnl not found in this directory scope; the target will fail to link")
    endif()
endif()

# NVFP4 weight-only-quantisation probe: does this device's oneDNN run f16 x f4_e2m1 with f8_e4m3 scales grouped {16,1}
# (NVFP4's stored bits, its UE4M3 scales sanitised), in 2-D and in the 3-D batched form, and does the 3-D MXFP4 form
# work with groups {32,1} where the backend's opt-in 3-D arm passes {1,32,1}? Two more arms widen the NVFP4 scales to
# f16, the fallback if f8_e4m3 scales are refused. Each arm prints "PROBE <name> <PASS|FAIL|UNSUPPORTED> <detail>",
# and the binary exits 0 once every arm has run, whatever it found. Built, not registered: a ctest must be able to
# fail, and no shipped path relies on an arm yet (the NVFP4 prompt executor runs its F16 arm; the weight-only arm is
# later work). The lead runs it by hand on the B50 and reads the PROBE lines:
#   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-onednn-woq-nvfp4
# With --bench it runs no probe arm and instead times dequant + f16 GEMM against repack + WOQ GEMM at Inkling's expert
# shapes in device time, printing "NUMERICS <arm> ..." per arm and shape, "BENCH <arm> ..." per arm and grid point and
# "PIPELINE ..." per shape, B and M (plan Task 26a). A BENCH line ends in "timing=BADSPAN" or "timing=FAIL" when its
# timing produced no figure, and a "WARN ... device time exceeds wall time" line flags timestamps not to trust; PIPELINE
# prints "ratio=BADNUM" when an input arm failed its check and "form=none ratio=nan" when no WOQ form passed. At every
# grid point and at three XCHECK-only points it prints "XCHECK <arm> ... ref_nonfinite= zero_cols=<n> of <B*N>
# PASS|FAIL impl=" for woq-3d-ba-diag and woq-3d-f16s against f16-gemm's output, after an "XCHECK-ERROR <arm> ..." line
# when that arm or f16-gemm could not run, and "SCRATCHPAD woq-3d-ba-diag ... user_bytes=" for that primitive in user
# scratchpad mode, then one "XCHECK_SUMMARY pass= fail=" line; XCHECK failures do not change the exit status. woq-repack
# writes both scale planes, so woq_best pays for the plane its form does not read: about 10% of the repack's bytes when
# woq_best is an e4m3 form, about 5% when it is an f16-scale form.
# Same build shape as test-onednn-woq-mxfp4 above (oneDNN and SYCL only, no backend).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build(test-sycl-onednn-woq-nvfp4.cpp)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-onednn-woq-nvfp4 PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-onednn-woq-nvfp4 PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-onednn-woq-nvfp4 PRIVATE "-fsycl")
        target_link_options(test-sycl-onednn-woq-nvfp4 PRIVATE "-fsycl")
    endif()
    find_package(DNNL QUIET)
    if (TARGET DNNL::dnnl)
        target_link_libraries(test-sycl-onednn-woq-nvfp4 PRIVATE DNNL::dnnl)
        # ggml-sycl/dnnl-deterministic.hpp: the attribute production builds with.
        target_include_directories(test-sycl-onednn-woq-nvfp4 PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    else()
        message(WARNING "test-sycl-onednn-woq-nvfp4: DNNL::dnnl not found in this directory scope; "
                        "the target will fail to link")
    endif()
endif()

if (GGML_SYCL AND GGML_SYCL_GRAPH AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-q4-projections.cpp LABEL "sycl quant gpu-serial" LINK ggml-sycl ggml-base)
    target_include_directories(test-sycl-q4-projections PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include)
    target_compile_definitions(test-sycl-q4-projections PRIVATE GGML_SYCL_GRAPH GGML_SYCL_WARP_SIZE=32)
    target_compile_options(test-sycl-q4-projections PRIVATE "-fsycl")
    target_link_options(test-sycl-q4-projections PRIVATE "-fsycl")
    set_tests_properties(test-sycl-q4-projections PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77)
endif()

# The fused Qwen4 decode MoE block on a device (ggml-sycl/qwen4-decode-moe.cpp) against the separate kernels and a float
# reference. Synthetic Q8_0 weights in the shipped shapes, no model load; about 2 GB of device memory.
if (GGML_SYCL AND GGML_SYCL_GRAPH AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-qwen4-decode-moe.cpp LABEL "sycl gpu-serial" LINK ggml-sycl ggml-base)
    target_include_directories(test-sycl-qwen4-decode-moe PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src
                                                                  ${CMAKE_SOURCE_DIR}/ggml/src/ggml-sycl
                                                                  ${CMAKE_SOURCE_DIR}/ggml/include)
    target_compile_definitions(test-sycl-qwen4-decode-moe PRIVATE GGML_SYCL_GRAPH GGML_SYCL_WARP_SIZE=32)
    target_compile_options(test-sycl-qwen4-decode-moe PRIVATE "-fsycl")
    target_link_options(test-sycl-qwen4-decode-moe PRIVATE "-fsycl")
    set_tests_properties(test-sycl-qwen4-decode-moe PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77)
endif()

# The fused ranges of a resident Qwen4 recurrent layer (ggml-sycl/qwen4-decode-gdn.cpp) on a device against the separate
# kernels and the CPU backend. Synthetic weights in the shipped shapes, no model load. The --swap control must exit 3.
if (GGML_SYCL AND GGML_SYCL_GRAPH AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-qwen4-decode-gdn.cpp LABEL "sycl gpu-serial" LINK ggml-sycl ggml-cpu ggml-base)
    target_include_directories(test-sycl-qwen4-decode-gdn PRIVATE ${CMAKE_SOURCE_DIR}/ggml/include)
    target_compile_definitions(test-sycl-qwen4-decode-gdn PRIVATE GGML_SYCL_GRAPH GGML_SYCL_WARP_SIZE=32)
    target_compile_options(test-sycl-qwen4-decode-gdn PRIVATE "-fsycl")
    target_link_options(test-sycl-qwen4-decode-gdn PRIVATE "-fsycl")
    set_tests_properties(test-sycl-qwen4-decode-gdn PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77)
endif()

# Exercise the real Q4_K AOS converter, including its aligned Xe2 path and scalar-reference checks.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-q4-k-f16.cpp LABEL "sycl quant gpu-serial" LINK ggml-sycl)
    target_include_directories(test-sycl-q4-k-f16 PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include)
    target_compile_options(test-sycl-q4-k-f16 PRIVATE "-fsycl")
    target_link_options(test-sycl-q4-k-f16 PRIVATE "-fsycl")
    set_tests_properties(test-sycl-q4-k-f16 PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77)
endif()

# SOA MXFP4 -> WOQ repack kernel device test (perf-recovery epic, track C,
# llama.cpp-8rug): the production repack_mxfp4_soa_to_woq (ggml-sycl/convert.
# cpp/.hpp) must reproduce a CPU reference of the nibble de-interleave +
# transpose byte-for-byte. Links the real ggml-sycl library (not just headers)
# to call the production kernel, mirroring test-unified-cache-unpin-event's
# pattern below rather than test-onednn-woq-mxfp4 above (that one only needs
# DNNL::dnnl + SYCL headers; this one needs an actual backend symbol).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-mxfp4-woq-repack.cpp)
    set_tests_properties(test-sycl-mxfp4-woq-repack PROPERTIES LABELS "sycl;moe;mxfp4;woq;tdd")
    target_include_directories(test-sycl-mxfp4-woq-repack PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-mxfp4-woq-repack PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-mxfp4-woq-repack PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-mxfp4-woq-repack PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-mxfp4-woq-repack PRIVATE "-fsycl")
        target_link_options(test-sycl-mxfp4-woq-repack PRIVATE "-fsycl")
    endif()
    # Pin off the measurement card (see test-unified-cache-unpin-event above for
    # why this is load-bearing, not decorative: an unqualified run otherwise
    # lands on whatever device SYCL enumerates first).
    set_tests_properties(test-sycl-mxfp4-woq-repack PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    )
endif()

# llama.cpp-hz8c: the Q8_0 SOA -> row-major FP16 converter (ggml-sycl/convert.cpp) dispatches to the sg4 kernel for
# eligible shapes and must stay bit-identical to the scalar kernel and a host oracle, guards and event included.
# Model-free USM test on one device; links the real ggml-sycl library like test-sycl-mxfp4-woq-repack above. Pinned
# to the B50; exit 77 (ctest SKIP) when no GPU is visible. `--timing [rounds]` is the manual scalar/sg4 A/B.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-q8-soa-fp16-sg4.cpp)
    target_include_directories(test-sycl-q8-soa-fp16-sg4 PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-q8-soa-fp16-sg4 PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-q8-soa-fp16-sg4 PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-q8-soa-fp16-sg4 PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-q8-soa-fp16-sg4 PRIVATE "-fsycl")
        target_link_options(test-sycl-q8-soa-fp16-sg4 PRIVATE "-fsycl")
    endif()
    set_tests_properties(test-sycl-q8-soa-fp16-sg4 PROPERTIES
        LABELS "sycl;quant;soa;device"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    )
endif()

# llama.cpp-hz8c: eligibility of that sg4 kernel (q8-soa-fp16-sg4.hpp), host only: the probe's shapes with their
# off-by-one block counts and alignments. No SYCL, no device, no ggml link.
llama_build_and_test(test-sycl-q8-soa-fp16-sg4-eligible.cpp)
target_include_directories(test-sycl-q8-soa-fp16-sg4-eligible PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
set_tests_properties(test-sycl-q8-soa-fp16-sg4-eligible PROPERTIES LABELS "main;sycl;quant;soa;host")

# llama.cpp-ppzd: the Q8_0 SOA read of MUL_MAT's fp32 dequant arm (ggml-sycl/q8-soa-f32-rows.hpp) against ggml's own
# Q8_0 dequantisation. It builds the kernel for itself and runs it on the SYCL CPU device: no model, no card and no
# backend library. The op through the backend is in test-sycl-q8-0-soa-kbn-backend. Do not link ggml here: that
# brings in libggml-sycl, whose image of this inline kernel has the same name and carries a GPU-only build option
# that the CPU compiler rejects.
if (GGML_SYCL)
    add_executable(test-sycl-q8-soa-f32-rows test-sycl-q8-soa-f32-rows.cpp)
    target_link_libraries(test-sycl-q8-soa-f32-rows PRIVATE ggml-base)
    target_include_directories(test-sycl-q8-soa-f32-rows PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_options(test-sycl-q8-soa-f32-rows PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q8-soa-f32-rows PRIVATE "-fsycl")
    add_test(NAME test-sycl-q8-soa-f32-rows COMMAND $<TARGET_FILE:test-sycl-q8-soa-f32-rows>)
    set_tests_properties(test-sycl-q8-soa-f32-rows PROPERTIES
        LABELS "sycl;quant;soa;hostonly"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
endif()

# Stored NVFP4 -> stored-order WOQ repack kernel device test (Inkling Task
# 26b-1, llama.cpp-7mub): the production repack_nvfp4_to_woq_nk_batched
# (ggml-sycl/convert.cpp/.hpp) must write the nibble and f16 scale planes
# oneDNN reads as {B,K,N} strides {K*N,1,K}, byte for byte. Links the real
# ggml-sycl library, as test-sycl-mxfp4-woq-repack above does.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-nvfp4-woq-repack.cpp)
    set_tests_properties(test-sycl-nvfp4-woq-repack PROPERTIES LABELS "sycl;moe;nvfp4;woq;tdd")
    target_include_directories(test-sycl-nvfp4-woq-repack PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-nvfp4-woq-repack PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-nvfp4-woq-repack PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-nvfp4-woq-repack PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-nvfp4-woq-repack PRIVATE "-fsycl")
        target_link_options(test-sycl-nvfp4-woq-repack PRIVATE "-fsycl")
    endif()
    # Pin off the measurement card -- see test-sycl-mxfp4-woq-repack above.
    set_tests_properties(test-sycl-nvfp4-woq-repack PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    )
endif()

# XMX_TILED MXFP4 -> WOQ repack kernel device test (perf-recovery epic, track
# C2b Option T, llama.cpp-ntfx): the production repack_mxfp4_xmx_tiled_to_woq
# (ggml-sycl/convert.cpp/.hpp) must invert the tiled materializer's byte
# layout into the same WOQ destination format as repack_mxfp4_soa_to_woq
# above, checked byte-for-byte against both a hand fixture and an
# independent-writer randomized fixture. Same gated pattern as
# test-sycl-mxfp4-woq-repack above (links the real ggml-sycl library).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-mxfp4-woq-tiled-repack.cpp)
    set_tests_properties(test-sycl-mxfp4-woq-tiled-repack PROPERTIES LABELS "sycl;moe;mxfp4;woq;tdd")
    target_include_directories(test-sycl-mxfp4-woq-tiled-repack PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-mxfp4-woq-tiled-repack PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-mxfp4-woq-tiled-repack PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-mxfp4-woq-tiled-repack PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-mxfp4-woq-tiled-repack PRIVATE "-fsycl")
        target_link_options(test-sycl-mxfp4-woq-tiled-repack PRIVATE "-fsycl")
    endif()
    # Pin off the measurement card -- see test-sycl-mxfp4-woq-repack above.
    set_tests_properties(test-sycl-mxfp4-woq-tiled-repack PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    )
endif()

# Regression gate for llama.cpp-yke2 -- see dpct/helper.hpp's
# create_queue_impl() comment for the interposition mechanism this fixes,
# and the test file's own header comment for why it has two phases. Links
# the real ggml-sycl library (like test-sycl-mxfp4-woq-repack above) to
# exercise the actual ggml_backend_sycl_context::stream() path, not a
# private workaround queue.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-profiling-queue-property.cpp)
    set_tests_properties(test-sycl-profiling-queue-property PROPERTIES LABELS "sycl;profiler;gpu-serial")
    target_include_directories(test-sycl-profiling-queue-property PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-profiling-queue-property PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-profiling-queue-property PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-profiling-queue-property PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-profiling-queue-property PRIVATE "-fsycl")
        target_link_options(test-sycl-profiling-queue-property PRIVATE "-fsycl")
    endif()
    # RUN_SERIAL and the LD_LIBRARY_PATH addition mirror
    # test-sycl-two-context-ownership above: a direct (non-ctest) invocation
    # of a SYCL test binary without oneAPI's redist lib on LD_LIBRARY_PATH
    # prints SKIP with exit 0 (CLAUDE.md: "a SYCL test binary run WITHOUT
    # sourcing setvars.sh prints SKIP and exits 0") -- ctest supplies it here
    # so a `ctest -R` run does not silently pass for the wrong reason.
    set_tests_properties(test-sycl-profiling-queue-property PROPERTIES
        RUN_SERIAL TRUE
        TIMEOUT 300
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
endif()

# The staging probe's verdict table, host-only: the classification is a pure function in
# tests/sycl-staging-probe-verdict.h of three host clocks (busy, return, done), driven here over the
# readings that separate its outcomes and every threshold edge, so a change to the verdict's reading
# fails on a host with no device.
llama_build_and_test(test-sycl-staging-probe-verdict.cpp)
set_tests_properties(test-sycl-staging-probe-verdict PROPERTIES LABELS "sycl;host-only")

# Cross-device staging probe (llama.cpp-23mk, design row 113 / G0): does the submit of a leg that
# depends on another queue's event return before that event completes? Needs two devices and the
# backend's own queues, so it links the real ggml-sycl library like test-sycl-profiling-queue-property
# above. Lead-run only (two-device GPU work, one at a time); it exits 77 with fewer than two devices.
# `mem-handle` keeps it out of the full-sweep form of "Running Tests", and the default selector pins the
# two discrete cards. It carries no ONEAPI_DEVICE_SELECTOR of its own beyond that pin.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-staging-probe.cpp)
    set_tests_properties(test-sycl-staging-probe PROPERTIES LABELS "sycl;gpu-serial;mem-handle")
    target_include_directories(test-sycl-staging-probe PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-staging-probe PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-staging-probe PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-staging-probe PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-staging-probe PRIVATE "-fsycl")
        target_link_options(test-sycl-staging-probe PRIVATE "-fsycl")
    endif()
    set_tests_properties(test-sycl-staging-probe PROPERTIES
        RUN_SERIAL TRUE
        TIMEOUT 120
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
endif()

# WOQ repack kernel microbench (perf-recovery epic, track D, llama.cpp-0vqt):
# NOT a ctest -- it is a device-event throughput measurement, not a
# correctness gate (that's test-sycl-mxfp4-woq-{,tiled-}repack above), so it
# uses add_executable directly rather than llama_build_and_test. Build with
# `./scripts/sycl-build.sh test-sycl-mxfp4-woq-repack-bench` and run manually
# (see the file header for the full command, device selector required).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-mxfp4-woq-repack-bench test-sycl-mxfp4-woq-repack-bench.cpp)
    target_include_directories(test-sycl-mxfp4-woq-repack-bench PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include)
    target_link_libraries(test-sycl-mxfp4-woq-repack-bench PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-mxfp4-woq-repack-bench PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-mxfp4-woq-repack-bench PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-mxfp4-woq-repack-bench PRIVATE "-fsycl")
        target_link_options(test-sycl-mxfp4-woq-repack-bench PRIVATE "-fsycl")
    endif()
endif()

# oneDNN int8-with-grouped-scales matmul probe + microbench (track prefill of
# epic llama.cpp-xihy, llama.cpp-ovkn): a capability/perf probe, NOT a
# correctness gate and NOT a ctest -- it opens a GPU device and must never run
# inside a ctest sweep, so add_executable only (no llama_build_and_test, no
# add_test). Standalone like test-onednn-woq-mxfp4 above (dnnl + sycl headers
# only, no ggml/backend deps), so it needs the same directory-local
# find_package(DNNL) re-issue and IntelSYCL::SYCL_CXX/-fsycl fallback --
# copied from that block -- plus GGML_SYCL_DNNL=1 so the file's `#if
# GGML_SYCL_DNNL` guard compiles the real probe body instead of the SKIP
# stub. Build with `./scripts/sycl-build.sh test-sycl-onednn-int8-grouped-
# probe` and run manually (see the file header for the full command, device
# selector required).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-onednn-int8-grouped-probe test-sycl-onednn-int8-grouped-probe.cpp)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-onednn-int8-grouped-probe PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-onednn-int8-grouped-probe PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-onednn-int8-grouped-probe PRIVATE "-fsycl")
        target_link_options(test-sycl-onednn-int8-grouped-probe PRIVATE "-fsycl")
    endif()
    find_package(DNNL QUIET)
    if (TARGET DNNL::dnnl)
        target_link_libraries(test-sycl-onednn-int8-grouped-probe PRIVATE DNNL::dnnl)
        # ggml-sycl/dnnl-deterministic.hpp: the attribute production builds with.
        target_include_directories(test-sycl-onednn-int8-grouped-probe PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
        target_compile_definitions(test-sycl-onednn-int8-grouped-probe PRIVATE GGML_SYCL_DNNL=1)
    else()
        message(WARNING "test-sycl-onednn-int8-grouped-probe: DNNL::dnnl not found in this directory scope; the target will fail to link")
    endif()
endif()

# Custom PP GEMM activation-format microbench (llama.cpp-iikr, stage 1):
# same rationale as the repack bench above -- a device-event throughput
# measurement, not a correctness gate, so add_executable directly. Build
# with `./scripts/sycl-build.sh test-sycl-mxfp4-woq-gemm-bench` and run
# manually (see the file header for the full command, device selector
# required).
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-mxfp4-woq-gemm-bench test-sycl-mxfp4-woq-gemm-bench.cpp)
    target_include_directories(test-sycl-mxfp4-woq-gemm-bench PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include)
    target_link_libraries(test-sycl-mxfp4-woq-gemm-bench PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-mxfp4-woq-gemm-bench PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-mxfp4-woq-gemm-bench PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-mxfp4-woq-gemm-bench PRIVATE "-fsycl")
        target_link_options(test-sycl-mxfp4-woq-gemm-bench PRIVATE "-fsycl")
    endif()
endif()

# MoE routing device-vs-CPU correctness oracle (llama.cpp-iikr, device-
# routing pivot stage i, owner ruling task comment c-cgta): a correctness
# gate, not a throughput measurement, but registered add_executable-only
# like the two SYCL benches above rather than via llama_build_and_test --
# it needs GGML_SYCL_MOE_ROUTING_DEVICE semantics (set internally by the
# test itself before any SYCL call, see the file header) and RED/GREEN
# verification on real hardware by hand, not a default ctest sweep run.
# Uses only the portable ggml-backend API (ggml_backend_cpu_init/
# ggml_backend_sycl_init/ggml_backend_graph_compute) -- no raw SYCL/oneDNN
# code in the test file itself, so it needs llama-common's link surface
# (same as test-onednn-woq-mxfp4 above) but none of that test's
# IntelSYCL::SYCL_CXX / -fsycl compile-flag handling.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-moe-routing-device-oracle test-sycl-moe-routing-device-oracle.cpp)
    target_link_libraries(test-sycl-moe-routing-device-oracle PRIVATE llama-common)
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

option(LLAMA_SYCL_G1_STRICT "Make missing G1 acceptance prerequisites fail instead of skip" OFF)
if (LLAMA_SYCL_G1_STRICT AND NOT GGML_SYCL)
    message(FATAL_ERROR "LLAMA_SYCL_G1_STRICT requires GGML_SYCL=ON")
endif()
find_package(Python3 QUIET COMPONENTS Interpreter)
if (LLAMA_SYCL_G1_STRICT AND NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR "LLAMA_SYCL_G1_STRICT requires a Python 3 interpreter")
endif()
if (Python3_Interpreter_FOUND)
    add_test(NAME test-backend-count-get-null-census
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-backend-count-get-null-census.py)
    set_tests_properties(test-backend-count-get-null-census PROPERTIES
        LABELS "backend;lifecycle;source;host;python" TIMEOUT 30)
    # llama.cpp-ttws: the host-weight registry must classify a name collision
    # (tied token_embd/output alias vs a genuine conflict) before it warns.
    # Structural gate on the print site in ggml-sycl.cpp; the classifier's own
    # behaviour is covered by sycl-host-weight-alias (ggml/src/ggml-sycl).
    add_test(NAME test-sycl-host-weight-alias-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-weight-alias-source.py)
    set_tests_properties(test-sycl-host-weight-alias-source PROPERTIES
        LABELS "sycl;registry;source;source-contract;hostonly;python" TIMEOUT 30)
    # An expert family's per-expert scale (".scale", ".input_scale") is MOE_INTERMEDIATE to the name rule and to
    # the weight-usage registry through one predicate, so the planner's dense entry and the S1 preload agree and a
    # card layer's scale is staged to the card (Inkling 2 Task 8i). Run WITH --self-test so each pin is proven to
    # catch its mutant.
    add_test(NAME test-sycl-moe-expert-scale-usage-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-expert-scale-usage-source.py --self-test)
    set_tests_properties(test-sycl-moe-expert-scale-usage-source PROPERTIES
        LABELS "sycl;moe;registry;source;source-contract;hostonly;python" TIMEOUT 30)
    # The dispatcher, the fusion, the buffer walks and the planner ask the dense route record, and nothing applies a
    # route rule beside it (llama.cpp-17wy). WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-dense-route-readers-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-dense-route-readers-source.py --self-test)
    set_tests_properties(test-sycl-dense-route-readers-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 30)
    # llama.cpp-qeld: this gate sat unregistered, so nothing noticed when the h9uv
    # weight_ext split (ed8ef61b3) moved the fields it pins. Text-only, no device.
    add_test(NAME test-sycl-moe-ptr-table-retention-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-ptr-table-retention-source.py)
    set_tests_properties(test-sycl-moe-ptr-table-retention-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # The pointer-table lease census in sycl-memory-design.md, pinned in source. The setter retains the replaced
    # leases behind a barrier on its stream on the path that returns (the doc grades its exception exit). Counted: the
    # bag's writers; the table sources and their callers; the table takers (header functions with a pointer-table
    # parameter) and their calls; the table reads and the readers' snapshots, each retained; R5d's dead read; R12's
    # owner chain; R13's lease chain, its exits and its lease hold; R5b's retention guard, whose sites are
    # its one object; the holds of the table's cached bundle in R1, R2, R5a and R8-R10, taken before the dispatch and
    # handed the kernels' event or a barrier; the cached bundle's builder, which takes every slot's handle; each slot
    # writer's drop of that bundle; and the text of every other slot site. Text-only. The second test runs --self-test:
    # each named mutant must fail its own check, every check must be some mutant's, and each benign edit (re-wrap,
    # comment, log string) must pass. It applies over a hundred mutants, so its TIMEOUT leaves room for a loaded host.
    add_test(NAME test-sycl-moe-ptr-table-lease-census-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-ptr-table-lease-census-source.py)
    set_tests_properties(test-sycl-moe-ptr-table-lease-census-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    add_test(NAME test-sycl-moe-ptr-table-lease-census-source-self-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-ptr-table-lease-census-source.py
                --self-test)
    set_tests_properties(test-sycl-moe-ptr-table-lease-census-source-self-test PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 240)
    # The in-flight-kernel lease cases of test-mem-handle-eviction run on the cards they are registered on or
    # fail: no skip path, a device-USM gate opened from a second queue, and a ctest that fails any skipped case.
    # Text-only, no device.
    add_test(NAME test-sycl-mem-handle-eviction-gate-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-handle-eviction-gate-source.py)
    set_tests_properties(test-sycl-mem-handle-eviction-gate-source PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 30)
    # The same contract's mutants: each must fail at its named check and the real sources must pass, so no
    # pin above passes vacuously.
    add_test(NAME test-sycl-mem-handle-eviction-gate-source-self-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-handle-eviction-gate-source.py
            --self-test)
    set_tests_properties(test-sycl-mem-handle-eviction-gate-source-self-test PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 120)
    # A direct-stage fill from a cache-entry source must hold the source's lease to the
    # fill's event, or a reclaim could free it under the copy. Text-only, no device.
    add_test(NAME test-sycl-direct-stage-source-lease-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-direct-stage-source-lease-source.py)
    set_tests_properties(test-sycl-direct-stage-source-lease-source PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 30)
    # The same contract's positive control: it builds mutants of the real source and
    # requires each to fail at its named checks, so a stale pin cannot pass silently.
    # It rescans the backend for every mutant, hence the longer limit.
    add_test(NAME test-sycl-direct-stage-source-lease-source-self-test
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-direct-stage-source-lease-source.py --self-test)
    set_tests_properties(test-sycl-direct-stage-source-lease-source-self-test PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 120)
    # A model-scoped reclaim returns the room queued when it is called, in the same call, after waiting each queued
    # free's own event. Text-only, no device.
    add_test(NAME test-sycl-model-reclaim-release-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-model-reclaim-release-source.py)
    set_tests_properties(test-sycl-model-reclaim-release-source PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 30)
    # The same contract's mutants: each must fail it, and the real sources must pass.
    add_test(NAME test-sycl-model-reclaim-release-source-self-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-model-reclaim-release-source.py
            --self-test)
    set_tests_properties(test-sycl-model-reclaim-release-source-self-test PROPERTIES
        LABELS "sycl;handle;source;source-contract;hostonly;python" TIMEOUT 30)
    # An over-capacity CPU expert dispatch must fall back, not abort (llama.cpp-sfal).
    # Run WITH --self-test: a text-only check whose anchors stop matching real code
    # passes vacuously, and --self-test requires its 5 mutants to still be caught.
    add_test(NAME test-sycl-cpu-expert-pool-capacity-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-expert-pool-capacity-source.py --self-test)
    set_tests_properties(test-sycl-cpu-expert-pool-capacity-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # CpuExpertPool is a thread pool and owns no memory: its four staging ring
    # slots had no callers and were removed (llama.cpp-b2jc). Run WITH --self-test
    # so each ring name, allocation and init() parameter is proven to be caught.
    add_test(NAME test-sycl-cpu-expert-pool-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-expert-pool-source.py --self-test)
    set_tests_properties(test-sycl-cpu-expert-pool-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # CpuExpertPool defaults to one worker: every job's row loop shares the pool's
    # one row-worker set, and the layer chain already orders the jobs (llama.cpp-w4e9).
    # Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-cpu-expert-pool-default-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-expert-pool-default-source.py --self-test)
    set_tests_properties(test-sycl-cpu-expert-pool-default-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # A CpuExpertPool job runs its row loop on the pool's own row workers, which poll for a
    # bounded spin budget (GGML_SYCL_CPU_ROW_SPIN_US) between jobs and then block
    # (llama.cpp-w4e9). WITH --self-test.
    add_test(NAME test-sycl-cpu-row-workers-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-row-workers-source.py --self-test)
    set_tests_properties(test-sycl-cpu-row-workers-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # The CPU row kernels and cpu_mul_mat's vec_dot path ask cpu_dispatch_src1_q_fits, the one
    # src1_q bound, before they quantize activations into it. WITH --self-test.
    add_test(NAME test-sycl-cpu-dispatch-src1-q-bound-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-dispatch-src1-q-bound-source.py --self-test)
    set_tests_properties(test-sycl-cpu-dispatch-src1-q-bound-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 30)
    # Every CPU expert pool job stamp is taken inside a trace guard, the trace line
    # carries the six per-token sums, and =2 is the only per-job printer
    # (llama.cpp-j6jf). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-cpu-expert-pool-stamps-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-expert-pool-stamps-source.py --self-test)
    # TIMEOUT: its mutant self-test took 29.5 s wall at host load 43, against the old 30 s.
    set_tests_properties(test-sycl-cpu-expert-pool-stamps-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The token-start stamps of a replayed MoE decode token (backend entry, replay begin, per-block enqueue, PLE
    # gather, logits wait) sit inside the trace flag's branch, add no wait, event query or allocation, and keep the
    # per-block stamps in a fixed buffer. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-token-start-stamps-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-token-start-stamps-source.py --self-test)
    set_tests_properties(test-sycl-token-start-stamps-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The decode prologue memo of a graph llama reuses (GGML_SYCL_GRAPH_PROLOGUE_MEMO): its key, the uid-0 rule,
    # mode 0 as the full walks, the prestage replay and its failure handling, every invalidation point, the verify
    # comparison and the teardown line. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-graph-prologue-memo-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-graph-prologue-memo-source.py --self-test)
    set_tests_properties(test-sycl-graph-prologue-memo-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # GGML_SYCL_UNIFIED_CACHE_MODE is read once per process (every cache lookup asks for the mode) while
    # set_unified_cache_mode() keeps working. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-unified-cache-mode-env-once-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-unified-cache-mode-env-once-source.py --self-test)
    set_tests_properties(test-sycl-unified-cache-mode-env-once-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # CPU expert job joins go on the cache's join-only queue behind GGML_SYCL_MOE_JOIN_QUEUE, after the latest
    # recorded host task, and the scatter still depends on them (llama.cpp-wfsl). Run WITH --self-test so each
    # pin is proven to catch its mutant.
    add_test(NAME test-sycl-moe-join-queue-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-join-queue-source.py --self-test)
    set_tests_properties(test-sycl-moe-join-queue-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The host-expert scatter waits on the CPU job's own device event where the device may, every way a job ends
    # signals it, and no wrapper outlives its flush or is reset before its stream was waited (llama.cpp-qwn5). Run
    # WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-moe-cpu-job-device-signal-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-cpu-job-device-signal-source.py --self-test)
    set_tests_properties(test-sycl-moe-cpu-job-device-signal-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # A returning whole-queue wait of the graph code, every CPU expert batch and every host-recipe expert batch tick
    # the [SYCL-WATCHDOG], so a slow prompt graph is not stopped while it advances (llama.cpp-ff00). Run WITH
    # --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-watchdog-progress-tick-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-watchdog-progress-tick-source.py --self-test)
    set_tests_properties(test-sycl-watchdog-progress-tick-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Every retained-handle record takes the gates of every live ring's CPU expert jobs from one snapshot that waits on
    # nothing, and a gate list cannot drop a running job's gate: the drain worker must not reach a driver wait in front
    # of a job that has not started (llama.cpp-42zj). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-retained-record-gates-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-retained-record-gates-source.py --self-test)
    set_tests_properties(test-sycl-retained-record-gates-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The CPU expert pool worker waits a job's inputs on a device-written marker with host loads and makes no driver
    # call but the job's device signal; a refused arm is waited on the submitting thread (llama.cpp-42zj). Run WITH
    # --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-cpu-job-input-wait-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-job-input-wait-source.py --self-test)
    set_tests_properties(test-sycl-cpu-job-input-wait-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The input marker's word is a persistent owner in the WEIGHT host zone, never in the boundary-swept STAGING or
    # SCRATCH zones, and a refused host-zone boundary check walks the allocation registry only for the diagnostics it
    # still prints or an active zone audit (llama.cpp-nqbe). The five host-zone owner checks run in their boundary
    # functions after their owners' releases, and the two host dispatch intercepts count before any staging
    # (llama.cpp-xfj3). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-host-zone-boundary-owner-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-zone-boundary-owner-source.py --self-test)
    set_tests_properties(test-sycl-host-zone-boundary-owner-source PROPERTIES
        LABELS "sycl;allocator;source;source-contract;hostonly;python" TIMEOUT 120)
    # The per-op source chain skips the ready events its own in-order stream produced, behind
    # GGML_SYCL_CHAIN_SAME_QUEUE_SKIP, and queries every other one as before (llama.cpp-wfsl). Run WITH
    # --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-chain-same-queue-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-chain-same-queue-source.py --self-test)
    set_tests_properties(test-sycl-chain-same-queue-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Asynchronous SYCL errors fail closed at the graph boundaries (llama.cpp-kjoc). Run WITH --self-test so each pin
    # is proven to catch its mutant.
    add_test(NAME test-sycl-async-failure-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-async-failure-source.py --self-test)
    set_tests_properties(test-sycl-async-failure-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Every ggml_sycl::execution::error maps to a C result and a name, and -Wswitch is an error across both switches.
    # Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-execution-result-map-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-execution-result-map-source.py --self-test)
    set_tests_properties(test-sycl-execution-result-map-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 30)
    # Every queue and context the backend constructs carries the async-failure handler, and the last drain before an
    # early-destroyed queue delivers (llama.cpp-kjoc). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-async-handler-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-async-handler-source.py --self-test)
    set_tests_properties(test-sycl-async-handler-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Every drain of an auxiliary backend queue delivers that queue's asynchronous errors to the latch
    # (llama.cpp-kjoc). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-async-drain-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-async-drain-source.py --self-test)
    set_tests_properties(test-sycl-async-drain-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # The f16 dequant arm reads an SOA plane through the owner the resolver names, and a refusal inside MUL_MAT's
    # op call fails the graph instead of aborting. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-f16-arm-owner-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-f16-arm-owner-source.py --self-test)
    set_tests_properties(test-sycl-f16-arm-owner-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # get_tensor decides the order of the bytes it reads from extra->own_data_layout, which only the writers of those
    # bytes set; a cache-side copy never changes it (Inkling plan, Task 6f-7). Run WITH --self-test so each pin is
    # proven to catch its mutant.
    add_test(NAME test-sycl-own-data-layout-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-own-data-layout-source.py --self-test)
    set_tests_properties(test-sycl-own-data-layout-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Every synchronous wait mem_copy_submit makes is counted by kind and by the copy's caller under the MoE trace,
    # and the [MOE-HOSTPATH-WAITS] line prints the census (llama.cpp-qwn5). Run WITH --self-test so each pin is
    # proven to catch its mutant.
    add_test(NAME test-sycl-mem-ops-staged-wait-census-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-ops-staged-wait-census-source.py --self-test)
    set_tests_properties(test-sycl-mem-ops-staged-wait-census-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # The SYCL backend does not execute a node without GGML_TENSOR_FLAG_COMPUTE (an unselected branch of
    # ggml_build_forward_select, whose inputs the scheduler never uploads): every dispatch site consults the rule, the
    # persistent TG plans are keyed to the selection, and the graph signature mixes the flags. Run WITH --self-test so
    # each pin is proven to catch its mutant.
    add_test(NAME test-sycl-compute-flag-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-compute-flag-source.py --self-test)
    set_tests_properties(test-sycl-compute-flag-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # mem_copy_submit asks a host endpoint's retained owner whether it is host USM before the pointer registry,
    # which never sees pinned-pool chunks, and the MoE ids stage is fresh per call because its H2D now reads it in
    # place (llama.cpp-qwn5). Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-mem-ops-host-provenance-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-ops-host-provenance-source.py --self-test)
    set_tests_properties(test-sycl-mem-ops-host-provenance-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # A copy from a file mapping to a device goes through one pinned stage, its own or one its caller minted, and one
    # body makes the read and the submission for both: it waits for no event, never sleeps, reports a missing stage
    # instead of aborting, and keeps every owner it reads until the copy's event. A GPU run shows only that the bytes
    # arrive. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-mem-copy-mapped-bounce-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-copy-mapped-bounce-source.py --self-test)
    set_tests_properties(test-sycl-mem-copy-mapped-bounce-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # Host MoE experts must read the activation row of their own slot, not row 0
    # (llama.cpp-4hg7: GPT-OSS down-projection decode garbage under host-tiered
    # experts). Run WITH --self-test so each anchor is proven load-bearing.
    add_test(NAME test-sycl-moe-cpu-activation-row-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-cpu-activation-row-source.py --self-test)
    # TIMEOUT: the 96-mutant self-test took 52 s wall at host load 10-11.
    set_tests_properties(test-sycl-moe-cpu-activation-row-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 180)
    # The prompt's CPU island (dispatch_host_expert_groups) copies by its plan: each distinct activation row once in
    # runs, results in destination order, no per-row copy loop, and its rows in the order the plan indexes them. The
    # only gate on the lambda's copies and row order. Run WITH --self-test so each mutant is caught by the pin it
    # names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-host-island-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-host-island-source.py --self-test)
    set_tests_properties(test-sycl-moe-host-island-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 60)
    # Where the routed-expert counts are taken: the decode count in the hybrid route's pool-worker lambda on the gate
    # op only, keyed by block number, before the ids are overwritten with flags; the prompt count from the ids
    # snapshot; the WARN summary and the CSV guard; the table's size and lifetime. Run WITH --self-test so each
    # mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-route-counts-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-route-counts-source.py --self-test)
    set_tests_properties(test-sycl-moe-route-counts-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 180)
    # How the event-chained hybrid decode route keeps its per-tensor record current: the lookup's one stamp
    # classification, and the GGML_SYCL_MOE_HYBRID_RECORD_TRACE count at every exit, WARN, read once. Run WITH
    # --self-test so each mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-hybrid-record-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-hybrid-record-source.py --self-test)
    set_tests_properties(test-sycl-moe-hybrid-record-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The fused gate_up expert role (its enum slot, classifier order, switches, claim, the ring's weight lookup,
    # paired-path exclusions, ring consumer and loader name test) and the seam where the direct MMID route steps aside
    # for the batched prompt executor and takes a node back only while the executor has submitted nothing. Run WITH
    # --self-test so each mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-gate-up-role-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gate-up-role-source.py --self-test)
    set_tests_properties(test-sycl-moe-gate-up-role-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # A load drops a PP MoE oneDNN scratch ring that serves resident layers only and displaced experts: the one
    # decision the stage and the plan dry run call, the stage's order (no ring, the planner terms put back, the RUNTIME
    # surplus given back, one more plan), the drop held for the load, and the cache's give-back. Run WITH --self-test so
    # each mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-ring-drop-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-ring-drop-source.py --self-test)
    set_tests_properties(test-sycl-moe-ring-drop-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # A target's plan leaves room for the draft model the process was started with (llama.cpp-wr5u): the announcement
    # common/ makes, the one rule in the planner, and every later figure that leaves the kept room out. Run WITH
    # --self-test so each mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-draft-room-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-draft-room-source.py --self-test)
    set_tests_properties(test-sycl-draft-room-source PROPERTIES
        LABELS "sycl;tensor-placement;source;source-contract;hostonly;python" TIMEOUT 120)
    # The swap policy header is plain host code: standard includes only, and no mutable state outside the struct the
    # caller owns. Run WITH --self-test so each pin is shown to catch its mutant.
    add_test(NAME test-sycl-moe-swap-policy-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-swap-policy-source.py --self-test)
    set_tests_properties(test-sycl-moe-swap-policy-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 60)
    # The swap driver runs once per synchronize boundary, after the refill and gated, never waits and never holds a
    # lock across its policy; its switch is read once, its summaries log at WARN, and a named evict's host copy never
    # grows the pinned host zone. Run WITH --self-test so each pin is shown to catch its mutant. Text only.
    add_test(NAME test-sycl-moe-swap-driver-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-swap-driver-source.py --self-test)
    set_tests_properties(test-sycl-moe-swap-driver-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 180)
    # The named expert move's admit: no wait, the device storage minted at the staged size before the inventory lock,
    # refused while triplets are lent, the padded tail filled before the one publish, the ledger untouched, and one
    # production caller, the swap driver. Run WITH --self-test so each pin is shown to catch its mutant. Text only.
    add_test(NAME test-sycl-moe-expert-admit-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-expert-admit-source.py --self-test)
    set_tests_properties(test-sycl-moe-expert-admit-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 180)
    # Every dnnl::primitive_attr the backend builds goes through the one helper that asks oneDNN for a deterministic
    # implementation, behind one default-ON switch read once (GGML_SYCL_ONEDNN_DETERMINISTIC). Without it identical
    # inputs gave different bits run to run. Run WITH --self-test so each mutant is caught by the pin it names. Text
    # only: no device, no model. TIMEOUT: the self-test runs one full check of the scanned sources per mutant,
    # about 0.6 s of CPU each on this host, so its time grows with the mutant list; 120 s leaves room for the
    # host's permanent load and for more mutants. Raise it when a self-test run comes near it.
    add_test(NAME test-sycl-onednn-deterministic-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-deterministic-source.py --self-test)
    set_tests_properties(test-sycl-onednn-deterministic-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
    # The legacy expert ranking is gone: no warmup profile, gate-norm placement, periodic rerank, runtime or adaptive
    # prestage, hash-keyed rank or eviction frequency term is left in the backend, while the planner's block-keyed rank
    # API and its one writer stay, and the down-I8 hot set ranks by usage score and that rank alone. Run WITH
    # --self-test so each mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-legacy-ranking-removed-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-legacy-ranking-removed-source.py
            --self-test)
    set_tests_properties(test-sycl-moe-legacy-ranking-removed-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 300)
    # The opt-in spread order of routed experts: both orders go through one comparator, the switch is read once and
    # reaches the planner only through the inventory intake, the planner writes no popularity rank, the spread sort runs
    # before the ring room and the pack, and the swap headroom is a WEIGHT zone term. Run WITH --self-test so each
    # mutant is caught by the pin it names. Text only: no device, no model.
    add_test(NAME test-sycl-moe-spread-placement-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-spread-placement-source.py
            --self-test)
    set_tests_properties(test-sycl-moe-spread-placement-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # The q8_0 matvec's column-split form: production asks the shape rule with the card's compute units, the row form
    # still launches unchanged for every other shape, and the split kernels keep the barrier-before-sum order a single
    # device run cannot show. Run WITH --self-test so each pin is shown to catch its mutant.
    add_test(NAME test-sycl-mmvq-q8-0-column-split-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmvq-q8-0-column-split-source.py --self-test)
    set_tests_properties(test-sycl-mmvq-q8-0-column-split-source PROPERTIES
        LABELS "sycl;mmvq;source;source-contract;hostonly;python" TIMEOUT 60)
    # llama.cpp-36j0 Task 4: the MoE executor knobs' literals, log formats, env-report rows and teardown summary.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-exec-knobs-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-exec-knobs-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # llama.cpp-8epx (Task 3 of llama.cpp-a2xb): the batched prompt executor reads a claimed layer's host experts from
    # ring windows, one window per phase, bracketed by window_begin and window_done.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-exec-window-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-exec-window-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # The ring windows' timing line is printed only at GGML_SYCL_MOE_EXEC_TRACE=2. Its device times come from marker
    # kernels on a queue the ring builds only at that level, not from the copies: copy events read for their times made
    # the unified cache's copy queue a profiling queue, and a traced prefill stalled in the runtime below this backend.
    # The pin guards that the copy queue is never profiled, the marks' placement and figures (readers_wait_us as the
    # gate's command_end minus the free mark's, start_lag_us as the start mark's minus the gate's), and that below
    # level 2 the cost stays one branch per site.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-exec-window-timing-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-exec-window-timing-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # llama.cpp-348c: the batched oneDNN prompt executor is type-keyed: one support table that the device test
    # covers, claimed prompts reaching the executor ahead of the Q4_K D2H fallback by route precedence (the fallback
    # itself unchanged), one refusal enum whose post-claim causes warn by default, one [PP-MOE] line per (device,
    # type, layout), byte-identical MXFP4 labels.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-pp-batched-types-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-pp-batched-types-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # Task 8g (Inkling 2 Mini): BF16 experts run on the device that holds every expert at AOS, through one predicate
    # that supports_op and the route both ask, from the cached full-local table and the device ids, with no host ids,
    # no host wait and no MMID workspace; a refusal fails the graph at its boundary, never re-routes or aborts.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-bf16-direct-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-bf16-direct-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # An NVFP4 decode node whose experts the plan puts all on its card at AOS runs from the full-local expert table and
    # the device ids with no host wait, workspace or host task: its predicate, the plan memo's key, the ready event,
    # the declines, the shared MMVQ geometry and the retention that keeps every handle alive under submitted work.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-nvfp4-resident-decode-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-nvfp4-resident-decode-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;moe;source;source-contract;hostonly;python"
        TIMEOUT 60)
    # A hybrid MoE CPU-expert dispatch must never drop host-expert rows when its
    # staging allocation fails, and the registry must not fail an allocation on a
    # stale RELEASING row at a recycled address (llama.cpp-93tw). WITH --self-test.
    add_test(NAME test-sycl-moe-cpu-dispatch-fail-closed-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-cpu-dispatch-fail-closed-source.py --self-test)
    set_tests_properties(test-sycl-moe-cpu-dispatch-fail-closed-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # The opt-in per-call-site memcpy census (llama.cpp-th86,
    # GGML_SYCL_MEMCPY_SITE_CENSUS): gated on the env through one static bool,
    # the caller's file:line forwarded from mem_copy_async/mem_copy and the
    # generic copy wrappers into mem_copy_direct_submit, the host-host branch
    # tagged H2H, printed to stderr at backend free and at exit. A second pytest
    # case runs the self-test (25 mutants, 1 harmless probe).
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-memcpy-site-census-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-memcpy-site-census-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;source;source-contract;hostonly;python"
        TIMEOUT 120)
    # The host-expert MoE decode levers (llama.cpp-z4kd): the GLU of a host-expert
    # layer asks moe_glu_input_host_produced (not the stale MUL_MAT_ID walk), the
    # wait census times B1 around the id readback and classifies only when on,
    # pending_any reads every scatter slot, the graph-entry drain resets a slot's
    # job future only while the slot is inactive, and the retired
    # GGML_SYCL_PIPELINE_CPU warns at init. WITH --self-test (26 mutants and
    # 1 harmless probe, ~28 s at load 16-20).
    add_test(NAME test-sycl-moe-hostpath-levers-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-hostpath-levers-source.py --self-test)
    set_tests_properties(test-sycl-moe-hostpath-levers-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 120)
    # After the ids readback, the hybrid MUL_MAT_ID branch and the CPU scatter
    # flushes it calls must not block the submitting thread: the CPU jobs' input
    # waits run on the pool worker and their joins are host_tasks on the queue
    # (llama.cpp-z4kd). WITH --self-test so each anchor is proven load-bearing.
    add_test(NAME test-sycl-moe-hostpath-no-host-wait-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-hostpath-no-host-wait-source.py --self-test)
    # The self-test re-scans the whole backend, callees included, for each of 47 mutants (~27 s at load 4-10).
    set_tests_properties(test-sycl-moe-hostpath-no-host-wait-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 180)
    # TOP_K runs on the device for every k <= ncols: one shape selector decides the
    # kernel for supports_op and dispatch alike (llama.cpp-1b6u). A pytest case runs
    # the mutant self-test.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-topk-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-topk-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;source;source-contract;hostonly;python"
        TIMEOUT 120)
    # A hybrid MXFP4 xmx_tiled expert must be decoded by a kernel that reads
    # xmx_tiled: the grouped executor accepts partial cover, and the per-expert
    # direct path refuses layouts it cannot decode (llama.cpp-4hg7). WITH --self-test.
    add_test(NAME test-sycl-xmx-tiled-partial-cover-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-xmx-tiled-partial-cover-source.py --self-test)
    set_tests_properties(test-sycl-xmx-tiled-partial-cover-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # A prompt-phase MoE layout over a MIXED tensor (a few experts in VRAM, the
    # rest host-planned) is admitted by the loaded layout plus the host entries
    # the CPU runs, at every prompt admission site (llama.cpp-f6zo: the
    # [GRAPH-MOE-LAYOUT] "incomplete executable layout" abort at PCT<100).
    # WITH --self-test so each pin is proven load-bearing.
    add_test(NAME test-sycl-moe-prompt-hybrid-layout-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-prompt-hybrid-layout-source.py --self-test)
    set_tests_properties(test-sycl-moe-prompt-hybrid-layout-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # A MoE host-expert dispatch must bridge a storage-handle miss, not kill the
    # graph (llama.cpp-srti). Also runs WITH --self-test: the per-site checks are
    # anchored on refusal-message text, so a renamed site would silently stop
    # being checked -- the mutants prove each anchor is still load-bearing.
    add_test(NAME test-sycl-moe-cpu-dispatch-storage-bridge-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-cpu-dispatch-storage-bridge-source.py --self-test)
    set_tests_properties(test-sycl-moe-cpu-dispatch-storage-bridge-source PROPERTIES
        LABELS "sycl;moe;source;source-contract;hostonly;python" TIMEOUT 30)
    # Consumer-side half of the MMVQ coverage invariant (llama.cpp-gx30). The C++
    # gate checks capability against the launchers that EXIST; this checks it
    # against what each consumer's own switch ENUMERATES. Census 9b died in the
    # gap between those two readings.
    add_test(NAME test-sycl-moe-mmvq-consumer-coverage
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-mmvq-consumer-coverage.py)
    set_tests_properties(test-sycl-moe-mmvq-consumer-coverage PROPERTIES
        LABELS "sycl;moe;source;hostonly;python" TIMEOUT 30)
    # Q2_0 has every SYCL piece it is admitted on: dequant, vec_dot, the dense and _id MMVQ arms,
    # the MUL_MAT allowlist entry, and a GET_ROWS predicate that still declines it (llama.cpp-s36q
    # phase 4). The numerics are test-sycl-q2-0-kernels; this is the structural half.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-q2-0-wiring-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-q2-0-wiring-source.py
        LABEL "sycl;quant;source;hostonly;python"
        TIMEOUT 30)
    # Which decode the NVFP4 dot product uses; the bits are test-sycl-nvfp4-decode-host's.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-nvfp4-decode-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-nvfp4-decode-source.py
        LABEL "sycl;quant;source;hostonly;python"
        TIMEOUT 30)
    # The opt-in ESIMD Q4_0 mmq kernels crash ocloc 26.35 / IGC 2.41 and are compiled out unless the CMake option
    # GGML_SYCL_MMQ_ESIMD is ON (llama.cpp-xtvl). Structural half; the proof is that the device link succeeds.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mmq-esimd-compile-out-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmq-esimd-compile-out-source.py
        LABEL "sycl;quant;source;hostonly;python"
        TIMEOUT 30)
    add_test(NAME test-sycl-lifecycle-g1-harness
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lifecycle-g1-harness.py)
    set_tests_properties(test-sycl-lifecycle-g1-harness PROPERTIES
        LABELS "sycl;lifecycle;g1;python"
        TIMEOUT 30)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-device-uuid-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-uuid-source.py
        LABEL "sycl;api;source;host"
        TIMEOUT 30)
    # WOQ scratch-slot byte formula must match between its two independent
    # sites (plan-time src/llama-model.cpp, per-dispatch ggml-sycl.cpp) --
    # they cannot share a helper, so this is the only thing keeping them
    # from drifting apart. llama.cpp-sr83, quality review coverage gap (a).
    #
    # llama_test_cmd rather than llama_test_pytest: this is a plain script
    # with top-level checks, not pytest test_ functions (see
    # llama_test_pytest's own doc comment above; matches
    # test-sycl-zone-reset-audit-source's own llama_test_cmd registration
    # further below in this file -- test-sycl-pp-moe-scratch-source.py is
    # NOT a llama_test_cmd precedent, it is registered via a bare add_test
    # in ggml/src/ggml-sycl/CMakeLists.txt instead). Host-only -- reads four
    # source files as text (the plan, the backend sizing, the planned-model
    # fixture and ggml-common.h, for MXFP4's e8m0 and NVFP4's f16 scale
    # planes), builds nothing, touches no device.
    llama_test_cmd(
        ${Python3_EXECUTABLE}
        NAME test-sycl-woq-slot-formula-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-woq-slot-formula-source.py
    )
    set_tests_properties(test-sycl-woq-slot-formula-source PROPERTIES
        LABELS "sycl;moe;woq;source;hostonly;python"
        TIMEOUT 30)
endif()

if (GGML_SYCL)
    set(LLAMA_SYCL_G1_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/sycl-lifecycle-fixtures.json" CACHE FILEPATH
        "Canonical G1 fixture JSON (lead-populated external file is recommended)")
    llama_build(test-sycl-lifecycle-gpu-sequential.cpp)
    target_include_directories(test-sycl-lifecycle-gpu-sequential PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME sycl-lifecycle-g1-parser
        COMMAND test-sycl-lifecycle-gpu-sequential --self-test-parser)
    set_tests_properties(sycl-lifecycle-g1-parser PROPERTIES LABELS "sycl;lifecycle;g1;host")

    set(G1_LAUNCH_ARGS --fixture ${LLAMA_SYCL_G1_FIXTURE})
    if (LLAMA_SYCL_G1_STRICT)
        list(PREPEND G1_LAUNCH_ARGS --strict)
    endif()
    # Exact lab gate:
    # cmake -S . -B build -DGGML_SYCL=ON -DLLAMA_SYCL_G1_STRICT=ON \
    #   -DLLAMA_SYCL_G1_FIXTURE=/absolute/path/g1-canonical.json
    # ctest --test-dir build -R '^sycl-lifecycle-gpu-sequential$' --output-on-failure
    # The test name is intentionally identical in normal and strict modes.
    if (Python3_Interpreter_FOUND)
        add_test(NAME sycl-lifecycle-gpu-sequential
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lifecycle-g1-aba.py
                    ${G1_LAUNCH_ARGS} $<TARGET_FILE:test-sycl-lifecycle-gpu-sequential>)
        set_tests_properties(sycl-lifecycle-gpu-sequential PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            RESOURCE_LOCK sycl-lifecycle-device
            TIMEOUT 950
            # `model`: it loads the models its G1 fixture names, so the documented
            # sweep (-LE '...|^model$') leaves it out and scripts/check-ctest-safety-net.sh
            # counts it as a loader.
            LABELS "sycl;lifecycle;g1;hash-pinned;model")
    endif()
endif()

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

# `model`: it loads the downloaded model, so the form-2 sweep must leave it out (it is also excluded by name there).
llama_build_and_test(test-thread-safety.cpp  LABEL "main backend model"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)
# NOTE (llama.cpp-u7vj): this test used to pin GGML_SYCL_DISABLE_GRAPH=1 here.
# That pin was a workaround for a production defect, and the comment justifying
# it blamed the wrong mechanism -- it read as though graph replay itself held
# the execution registry's per-device invocation. It did not. The invocation was
# acquired on every path but submitted on only one: thirteen bypass paths in
# ggml_backend_sycl_graph_compute_unchecked() ran the compute and returned early,
# leaving the graph SEALED rather than COMPLETE, so release_invocation() refused
# it forever and every other context's first decode was refused DEVICE_BUSY. Two
# of those bypasses were not even graph-gated, so disabling replay was never
# general immunity -- it only steered past the ones this workload happened to hit.
#
# The pairing is fixed in ggml-sycl.cpp (execution_tail_guard), so this test now
# runs the DEFAULT configuration, and running it unpinned is the regression test
# for that fix: a regression reappears as "error=DEVICE_BUSY" in the log and a
# failure of every context after the first. Do not re-add the pin to make a
# failure go away -- it would hide exactly the defect this test now covers.

# Two live contexts on one model, different n_ctx, interleaved decodes, each
# step compared against a single-context reference (llama.cpp-32dg8.15.1). This
# is the executable half of docs/design/sycl-memory-ownership-table.md. It
# LOADS A MODEL, so it carries the "cache" label on purpose: CLAUDE.md's
# full-sweep form excludes `-LE 'residency|mem-handle|cache'` and runs that
# family serially -- an unlabelled model-loading test slips past that filter.
# The selector pin is what keeps the iGPU out of the run (llama.cpp-403s).
# Guarded by GGML_SYCL so a build without the SYCL backend compiled in never
# tries to build/register this test at all (precedent:
# test-sycl-model-lifecycle-hooks below). That is all this CMake guard claims:
# a SYCL build that enumerates no GPU device, or whose backend init silently
# falls back to CPU, is instead caught at RUNTIME by the
# llama_supports_gpu_offload() check inside the test itself, which exits 77
# (skip) rather than passing vacuously.
if (GGML_SYCL)
    llama_build_and_test(test-sycl-two-context-ownership.cpp ARGS "${MODEL_DEST}" -ngl 99 --ctx-a 256 --ctx-b 512)
    set_tests_properties(test-sycl-two-context-ownership PROPERTIES
        FIXTURES_REQUIRED test-download-model
        LABELS "main;sycl;cache;ownership;two-context"
        RUN_SERIAL TRUE
        TIMEOUT 300
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
endif()

# llama.cpp-tsfl (F-lead-1, orphan-deliverable fix): calls
# ggml_backend_sycl_probe_runtime_context_for_model() on a live GPT-OSS 20B
# context -- the Task 2 plan's own acceptance criterion ("probe(512) on B50
# GPT-OSS returns accepted ...; probe(8192) returns refused ... (lead-run)")
# had no caller anywhere in the tree before this harness. Guarded the same
# way test-quantize-stats.cpp is above (NOT GGML_BACKEND_DL): this harness
# includes the private src/llama-model.h AND calls ggml-sycl.h functions
# directly (not merely referencing their types the way
# test-sycl-lifecycle-public-api.cpp's ABI gate does), both of which require
# ggml-sycl to be linked in statically rather than loaded as a
# GGML_BACKEND_DL module. The model is LOCAL (not the downloaded fixture),
# so unlike test-sycl-two-context-ownership above, no FIXTURES_REQUIRED.
if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-sycl-runtime-context-probe.cpp ARGS /models/gpt-oss-20b-mxfp4.gguf)
    set_tests_properties(test-sycl-runtime-context-probe PROPERTIES
        LABELS "main;sycl;cache;probe"
        RUN_SERIAL TRUE
        TIMEOUT 600
        SKIP_RETURN_CODE 77
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
endif()

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
# llama.cpp-y8xv quality round 1, Q5: host-only test for the -ub range
# parser hoisted into tools/llama-bench/llama-bench-parse.hpp -- pulls in
# only that header, not llama-bench itself.
llama_build_and_test(test-llama-bench-parse.cpp)
target_include_directories(test-llama-bench-parse PRIVATE ${PROJECT_SOURCE_DIR}/tools/llama-bench)
# Builds a tiny llama model with llama_model_init_from_user (devices = { nullptr }) and quantizes it: CPU only, but it
# initialises the backend registry and runs the model loader, so it carries `model` like the loaders above.
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend model quantize"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-alloc-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-alloc-policy.sh
    )
    # The script exits 77 (skip) when neither ripgrep nor GNU grep is available
    # (e.g. macOS BSD grep runners); treat that as a skip, not a failure.
    #
    # This wrapper is the registration of scripts/check-sycl-alloc-usage.sh: it
    # runs the checker on ggml/src/ggml-sycl, then on every planted fixture. With
    # only the default "main" label, lane sets that select policy or host-only
    # gates by label never ran it, so a violation merged unseen. Labels match
    # test-sycl-handle-policy plus "hostonly": it is bash and grep, no device.
    # Setting LABELS replaces the default "main", so `ctest -L main` no longer
    # selects it; host-only tests in this fork do not carry "main".
    set_tests_properties(test-sycl-alloc-policy PROPERTIES
        LABELS "sycl;policy;hostonly"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
endif()

if (NOT WIN32)
    # bench-guard preflight/postflight unit tests (perf-recovery epic, track A,
    # llama.cpp-r780): refuses measurement on a throttled/tenant-occupied/
    # Shmem-elevated host and stamps every archived log VALID/SUSPECT. Pure
    # bash against a fake sysfs/meminfo tree via overridable --sysfs-card/
    # --meminfo/--pgrep-cmd/--journalctl-cmd roots -- no GPU, safe at any
    # parallelism. See docs/backend/sycl-perf-baselines.md "Measurement
    # protocol" for the mandate this enforces.
    llama_test_cmd(
        bash
        NAME test-bench-guard
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-bench-guard.sh
    )
    # NOT `LABEL "sycl;source"` on the llama_test_cmd call above -- same
    # llama_test_cmd single-valued-LABEL caveat as test-sycl-decode-mode-
    # capture's own registration below.
    set_tests_properties(test-bench-guard PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # The GPU host-backing instrument (Shmem + meminfo remainder) against two recorded
    # snapshots. Reads files only: allocates nothing, no GPU, no model, safe at any parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-host-backing
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-backing.sh
    )
    set_tests_properties(test-sycl-host-backing PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # The census run's watchdog ceiling variable: refusals that exit before anything launches.
    llama_test_cmd(
        bash
        NAME test-sycl-qwen4exp-census-run-env
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-qwen4exp-census-run-env.sh
    )
    set_tests_properties(test-sycl-qwen4exp-census-run-env PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # Scoring and arm shape of the qwen35 multi-ubatch perplexity gate (llama.cpp-rb2h). Fixture logs and
    # --dry-run only: no GPU, no model, safe at any parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-qwen35-ppl-gate
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-qwen35-ppl-gate.sh
    )
    set_tests_properties(test-sycl-qwen35-ppl-gate PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # sycl-gpu-preflight unit tests (llama.cpp-o4fs): the live B50 PCI-
    # address derivation sycl_preflight_b50_pci_address/
    # sycl_preflight_b50_sysfs_bad now share with bench-guard.sh via
    # scripts/sycl-gpu-sysfs.sh (above), instead of the fixed
    # /sys/bus/pci/devices/0000:07:00.0 address this file hardcoded before.
    # Pure bash against a fake DRM/PCI sysfs tree via
    # SYCL_PREFLIGHT_DRM_ROOT/SYCL_PREFLIGHT_PCI_ROOT env overrides -- no
    # GPU, safe at any parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-gpu-preflight
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gpu-preflight.sh
    )
    # NOT `LABEL "sycl;source"` on the llama_test_cmd call above -- same
    # llama_test_cmd single-valued-LABEL caveat as test-sycl-decode-mode-
    # capture's own registration below.
    set_tests_properties(test-sycl-gpu-preflight PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    if (Python3_Interpreter_FOUND)
        add_test(NAME test-sycl-gpu-recovery
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gpu-recovery.py)
        set_tests_properties(test-sycl-gpu-recovery PROPERTIES LABELS "python;sycl;source;hostonly")
    endif()

    # sycl-decode-mode-capture unit tests (plan task S4, llama.cpp-gvu7): the
    # one-run freq/throttle/RssAnon timeline + kprof capture for the B70
    # GPT-OSS decode slow mode. Invokes bench-guard.sh (above) as a child for
    # all host-corruption preflight; this suite exercises only the capture
    # script itself, against a fake sysfs tree and a fake bench command --
    # no GPU, safe at any parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-decode-mode-capture
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-decode-mode-capture.sh
    )
    # NOT `LABEL "sycl;source"` on the llama_test_cmd call above:
    # llama_test_cmd's LABEL is a single-valued (oneValueArgs) argument, so
    # the embedded ";" in "sycl;source" splits into two separate arguments
    # when cmake_parse_arguments consumes it -- LABEL takes only "sycl", and
    # "source" silently falls into UNPARSED_ARGUMENTS, which the function
    # never reads. llama_test_pytest's own LABEL is multi-valued precisely
    # to avoid this (see its own doc comment above), which is why an earlier
    # round of this comment cited a llama_test_pytest call as precedent for
    # llama_test_cmd's LABEL argument -- llama_test_pytest is a different
    # function with a different LABEL, and the precedent didn't transfer
    # (round-3 review, llama.cpp-gvu7). No fixed TIMEOUT is set here despite
    # the neighbouring test-sycl-handle-policy registration carrying one:
    # this suite's own runtime varies with host load by design (see its own
    # file header), and a fixed timeout tuned for a quiet host would flake
    # under load the same way an under-provisioned test fixture already did
    # once (quality review, finding 8).
    set_tests_properties(test-sycl-decode-mode-capture PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # sycl-prefill-scaling unit tests (plan task L3, llama.cpp-dfo0): the
    # pp128/512/1024/2048 markdown-table parser and the ratio1024=pp1024/
    # pp512 >= 0.9 scaling-collapse verdict, for all six model/card pairs.
    # Invokes bench-guard.sh (above) as a child for all host-corruption
    # preflight, exactly like test-sycl-decode-mode-capture above; this
    # suite exercises only the parser and verdict logic, against a fake
    # sysfs tree and a fake `llama-bench` -- no GPU, safe at any
    # parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-prefill-scaling
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-prefill-scaling.sh
    )
    # Same LABEL caveat as test-sycl-decode-mode-capture above applies here
    # (llama_test_cmd's LABEL is single-valued) -- set via
    # set_tests_properties instead.
    set_tests_properties(test-sycl-prefill-scaling PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )

    # MoE executor gate script (llama.cpp-x6zo, plan Task 15 of llama.cpp-36j0): the scoring of
    # scripts/sycl-moe-exec-gate.sh against fixture logs and csv (Q_pp pass / fail / ring-refused, the staged-ring
    # trace, the decode arms, the GPT-OSS echo-line control), --dry-run, --help and the refusals. Pure bash: it
    # loads no model, touches no device and takes no GPU.lock, so it is safe at any parallelism.
    llama_test_cmd(
        bash
        NAME test-sycl-moe-exec-gate-script
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-exec-gate-script.sh
    )
    set_tests_properties(test-sycl-moe-exec-gate-script PROPERTIES
        LABELS "sycl;source"
        SKIP_RETURN_CODE 77
    )
endif()

if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-build-oneccl-discovery
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-build-oneccl-discovery.sh
    )
    set_tests_properties(test-sycl-build-oneccl-discovery PROPERTIES
        LABELS "sycl;build;hostonly"
        TIMEOUT 30
    )
endif()

# llama.cpp-vuy0: the SYCL device-link launcher (private TMPDIR removed on
# exit or signal, toolchain-keyed ocloc cache, inventory recorder), exercised
# against a mock compiler and ocloc; the list-only report of temporaries
# earlier, unwrapped links stranded; sycl-build.sh's multi-target build and
# private TMPDIR, against a mock cmake; the device-image inventory comparison;
# and a check on the generated Ninja files
# that every device-linking edge actually runs under that launcher and pool.
if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-device-link-launcher
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-link-launcher.sh
    )
    set_tests_properties(test-sycl-device-link-launcher PROPERTIES
        LABELS "sycl;build;hostonly"
        TIMEOUT 60
    )
    llama_test_cmd(
        bash
        NAME test-sycl-tmp-leak-report
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-tmp-leak-report.sh
    )
    # Scans all of /proc twice; 33 s measured at load 51.
    set_tests_properties(test-sycl-tmp-leak-report PROPERTIES
        LABELS "sycl;build;hostonly"
        TIMEOUT 180
    )
    llama_test_cmd(
        bash
        NAME test-sycl-build-targets
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-build-targets.sh
    )
    set_tests_properties(test-sycl-build-targets PROPERTIES
        LABELS "sycl;build;hostonly"
        TIMEOUT 30
    )
    llama_test_cmd(
        bash
        NAME test-sycl-device-image-inventory
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-image-inventory.sh
    )
    set_tests_properties(test-sycl-device-image-inventory PROPERTIES
        LABELS "sycl;build;hostonly"
        TIMEOUT 30
    )
endif()
# Embedded in a parent project, the device-link routing must leave the
# parent's own targets alone. Configures small fixtures with the host C
# compiler; the routing module needs CMake 3.21, as in ggml-sycl.
if (NOT WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
    llama_test_cmd(
        bash
        NAME test-sycl-device-link-embedding
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-link-embedding.sh
             "${CMAKE_COMMAND}" "${CMAKE_GENERATOR}" "${CMAKE_MAKE_PROGRAM}"
    )
    set_tests_properties(test-sycl-device-link-embedding PROPERTIES
        LABELS "sycl;build;hostonly"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()
if (GGML_SYCL AND Python3_Interpreter_FOUND)
    # The checker for a GGML_SYCL_GRAPH_DIAG=1 run log: every Q4_K prompt path ran, nothing was declined.
    add_test(NAME test-sycl-q4-prompt-paths-check
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/check-q4-prompt-paths.py --self-test)
    set_tests_properties(test-sycl-q4-prompt-paths-check PROPERTIES
        LABELS "sycl;hostonly;python"
        TIMEOUT 60
    )
endif()

# Every device command of the SYCL op files carries a kernel profiler label, and the decode ledger that reads those
# names. Text and canned captures only: no device, no model.
if (Python3_Interpreter_FOUND)
    add_test(NAME test-sycl-kernel-labels
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-labels.py)
    add_test(NAME test-qwen4-decode-ledger
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-qwen4-decode-ledger.py)
    set_tests_properties(test-sycl-kernel-labels test-qwen4-decode-ledger PROPERTIES
        LABELS "sycl;hostonly;python"
        TIMEOUT 30
    )
endif()
if (GGML_SYCL AND NOT WIN32 AND CMAKE_GENERATOR MATCHES "Ninja" AND Python3_Interpreter_FOUND)
    add_test(NAME test-sycl-device-link-routing
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-link-routing.py ${CMAKE_BINARY_DIR})
    set_tests_properties(test-sycl-device-link-routing PROPERTIES
        LABELS "sycl;build;hostonly;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
    # Tests that read repo sources must find the tree without an absolute
    # __FILE__, which ccache base_dir (scripts/sycl-build.sh's default) takes
    # away (llama.cpp-vuy0).
    add_test(NAME test-sycl-source-root-anchor
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-source-root-anchor.py ${CMAKE_BINARY_DIR})
    set_tests_properties(test-sycl-source-root-anchor PROPERTIES
        LABELS "sycl;build;hostonly;source-contract;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()
# The commit id and build number must stay off every edge command that does not
# need them, or each commit reruns those edges (llama.cpp-vuy0). The script
# reads build.ninja, so single-config Ninja only, and it checks ggml-base's
# compiles, which a LLAMA_USE_SYSTEM_GGML build does not have.
if (CMAKE_GENERATOR STREQUAL "Ninja" AND NOT LLAMA_USE_SYSTEM_GGML AND Python3_Interpreter_FOUND)
    add_test(NAME test-build-info-scope
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-build-info-scope.py ${CMAKE_BINARY_DIR})
    set_tests_properties(test-build-info-scope PROPERTIES
        LABELS "build;hostonly;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()

if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-handle-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-handle-policy.sh
    )
    set_tests_properties(test-sycl-handle-policy PROPERTIES
        LABELS "sycl;policy"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

# ensure_cached_alloc() is a TEST-ONLY seam whose enforcement was, until now,
# the zero-production-caller state itself plus a grep written into
# unified-cache.hpp's declaration comment -- a convention nothing executed
# (llama.cpp-kwwv, following llama.cpp-og9dt). This runs that grep.
#
# LABELS avoid the throttled sweep's -LE 'residency|mem-handle|cache' denylist
# (rule 2 in ggml/src/ggml-sycl/CMakeLists.txt): the script greps text, opens no
# device and allocates nothing, so it must not be filtered out of the sweep --
# which is the only thing that would ever run it.
if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-ensure-cached-alloc-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ensure-cached-alloc-policy.sh
    )
    set_tests_properties(test-sycl-ensure-cached-alloc-policy PROPERTIES
        LABELS "sycl;policy;source-contract;hostonly"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

if (NOT WIN32)
    # Source assertion, so it is registered here rather than under the SYCL
    # backend's own test guard: the code it checks lives inside
    # #ifdef GGML_SYCL_XMX_GEMM (OFF by default, and not independently buildable
    # -- llama.cpp-d6d6), so a gate that needed that code compiled could never
    # run. Grepping the source sidesteps both.
    llama_test_cmd(
        bash
        NAME test-sycl-xmx-threshold-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-xmx-threshold-policy.sh
    )
    set_tests_properties(test-sycl-xmx-threshold-policy PROPERTIES
        LABELS "sycl;policy"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

if (NOT WIN32)
    # Source assertion for the ggml_tensor_extra_gpu device-index invariant. A
    # member added without a bounds check compiles, links and passes every
    # runtime gate -- nothing executes the out-of-range path -- so only the
    # source can be interrogated.
    llama_test_cmd(
        bash
        NAME test-sycl-device-index-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-index-policy.sh
    )
    # Labels deliberately match the siblings: neither "sycl" nor "policy" is in
    # the residency|mem-handle|cache denylist, so this stays inside the throttled
    # sweep that is the only suite routinely running it. A test can be correctly
    # registered and still never execute.
    #
    # The script's own skip condition is `command -v awk`, NOT the siblings'
    # "no ripgrep and no GNU grep". That is deliberate: those scripts depend on
    # GNU-specific regex behavior and this one does not, being POSIX awk plus a
    # plain grep -c. Copying their wider condition would skip on machines where
    # the check runs fine -- a vacuous pass in the opposite direction.
    set_tests_properties(test-sycl-device-index-policy PROPERTIES
        LABELS "sycl;policy"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

if (NOT WIN32)
    # Source assertion for the oneDNN SDPA scale invariant (llama.cpp-4jlv).
    # Guards the half a unit test structurally cannot: a suite is green both
    # when the execute-time GGML_ASSERT is present-and-unreached and when
    # somebody deletes it. Only the source distinguishes those two.
    #
    # Registered HERE rather than in ggml/src/ggml-sycl/CMakeLists.txt, which is
    # what the requesting task asked for so that it would run in a non-SYCL
    # configure. That placement would not have achieved it: the SYCL
    # CMakeLists is only add_subdirectory'd when the backend is enabled, so a
    # test registered anywhere in that file -- inside the XMX guard or outside
    # it -- does not exist in a non-SYCL build. tests/CMakeLists.txt is always
    # processed, so this is the location that delivers the stated intent.
    #
    # The registered script is the tests/ WRAPPER, not
    # scripts/check-sycl-fattn-onednn-scale-gate.sh directly -- same arrangement
    # as test-sycl-device-guard-symmetry-policy below, and for a sharper reason
    # here. The wrapper's controls include a case that runs the real invariant
    # 30x and requires identical statuses, which exists because the checker had
    # an INTERMITTENT defect a single-shot assertion structurally cannot see:
    # `printf '%s\n' "$VAR" | grep -q PAT` under `set -o pipefail` lets grep -q
    # exit early, printf takes SIGPIPE (141), and pipefail promotes that -- so a
    # MATCH intermittently read as a FAILURE. Registering the checker directly
    # would enforce the invariant but never exercise those controls.
    #
    # Labels match the siblings: neither "sycl" nor "policy" is in the throttled
    # sweep's -LE 'residency|mem-handle|cache' denylist.
    llama_test_cmd(
        bash
        NAME test-sycl-fattn-onednn-scale-gate
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_SOURCE_DIR}/tests/test-sycl-fattn-onednn-scale-gate.sh
    )
    set_tests_properties(test-sycl-fattn-onednn-scale-gate PROPERTIES
        LABELS "sycl;policy"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

if (NOT WIN32)
    # Source assertion for the device-index guard SYMMETRY invariant
    # (llama.cpp-vvcq). Sibling of test-sycl-device-index-policy, which asks a
    # different question: that one asks "is this subscript bound-checked at
    # all", this one asks "does this guard check BOTH ends". A guard that
    # checks only the lower bound compiles, links and passes every runtime
    # gate -- and is not merely cosmetic: the instance this was written for
    # answered TRUE for a device that does not exist, in GLOBAL unified-cache
    # mode, which is what AUTO resolves to on every single-GPU gate run.
    #
    # The registered script is the tests/ wrapper, not scripts/check-sycl-
    # device-guard-symmetry.sh directly. They are not duplicates: the wrapper
    # invokes the checker and asserts an EXACT exit status, because this is an
    # assertion of ABSENCE and such a check passes cleanly against an empty or
    # restructured file. "Non-zero" and "zero" are each reachable for the wrong
    # reason here, so both are pinned.
    #
    # SKIP_RETURN_CODE matches the script's own narrow `command -v awk` guard,
    # not the wider "no ripgrep and no GNU grep" condition two of its siblings
    # use -- this one is POSIX awk plus a plain grep, so the wider condition
    # would skip on machines where it runs fine, a vacuous pass in the opposite
    # direction. Labels match the siblings and are denylist-safe.
    llama_test_cmd(
        bash
        NAME test-sycl-device-guard-symmetry-policy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-guard-symmetry-policy.sh
    )
    set_tests_properties(test-sycl-device-guard-symmetry-policy PROPERTIES
        LABELS "sycl;policy"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

# sycl-canonical-gates (llama.cpp-rou3): the two prose gates in CLAUDE.md
# ("Verification Commands & Correctness Gates" -- the Mistral completion gate
# and the GPT-OSS chat gate) as ONE executable, ctest-registered runner. Not
# guarded by `if (GGML_SYCL)`: the whole point of the script's own
# CMakeCache/ldd precondition check is to catch a build where GGML_SYCL was
# silently reset OFF (CLAUDE.md: this happened 2026-07-25 and the Mistral
# gate still passed, on the CPU fallback, at ~8.38 tok/s instead of ~108). If
# registration itself were gated on the CMake-configure-time GGML_SYCL
# variable, that exact scenario would make this test vanish from `ctest -N`
# instead of failing loudly -- so it is registered unconditionally (mirroring
# the test-sycl-*-policy.sh family above) and fails closed (rc=1) at runtime
# instead.
#
# LABELS "gpu;model-loading": this test loads two real models on a real GPU
# (llama-completion, llama-cli), which the never-loop / GPU-serialization
# rules in CLAUDE.md forbid running unpinned, in a subagent, or concurrently
# with any other GPU-allocating test. Neither "gpu" nor "model-loading" is in
# CLAUDE.md's documented safe-sweep denylist (`-LE
# 'residency|mem-handle|cache'`) as written today -- that denylist must grow
# a `|gpu` term before any documented "safe" sweep can be trusted not to
# schedule this test (flagged on the tracking epic, llama.cpp-97yn).
# RESOURCE_LOCK gpu-ttm-memory: llama.cpp-ezfm's fail-closed GPU/TTM
# serialization policy had not landed a shared resource-lock name as of this
# commit; adopt ezfm's wrapper here once it exists instead of this literal.
#
# OPT-IN (llama.cpp-9hz0, 2026-09-02). The paragraph above correctly identified
# that neither of this test's labels is in CLAUDE.md's documented safe-sweep
# denylist, and deferred the fix. Deferring it shipped the hazard: a plain
# `ctest --test-dir build` or the documented "safe" form
# (-LE 'residency|mem-handle|cache' -E '^test-backend-ops$') selected this test
# and started TWO real model loads, and scripts/check-ctest-safety-net.sh --
# which exists to police exactly this -- checks only for backend-ops and then
# prints "safety net intact". CLAUDE.md measures a single model-loading test at
# 195-206 GB of 255 GB and states that two do not fit; this host has been
# OOM-killed by that class twice.
#
# So registration is now behind an explicit opt-in that defaults OFF. This
# preserves the fail-loudly-on-a-CPU-fallback-build intent above: the script's
# own CMakeCache/ldd precondition check still runs and still fails closed --
# it simply only runs for someone who asked for it, e.g.
#     cmake -B build -DLLAMA_SYCL_CANONICAL_GATES=ON && ctest -R sycl-canonical-gates
# The proper fix is to make the denylist label-driven (add gpu|model-loading to
# CLAUDE.md's documented sweep AND to check-ctest-safety-net.sh, and make that
# script fail when any GPU-labelled test survives the documented sweep). That
# edits an owner-owned file, so it is tracked on llama.cpp-9hz0 rather than done
# here. Note the stub test sycl-canonical-gates-script below is UNAFFECTED and
# still runs in every sweep -- it is CPU-only and is what keeps the gate script
# itself from being decorative.
option(LLAMA_SYCL_CANONICAL_GATES
       "Register the canonical Mistral/GPT-OSS gates as a ctest test (loads two real models on a real GPU; off by default so no sweep can schedule it)"
       OFF)
if (NOT WIN32 AND LLAMA_SYCL_CANONICAL_GATES)
    llama_test_cmd(
        bash
        NAME sycl-canonical-gates
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${PROJECT_SOURCE_DIR}/scripts/sycl-canonical-gates.sh
             --build-dir ${CMAKE_BINARY_DIR} --gate all --selector level_zero:1
    )
    set_tests_properties(sycl-canonical-gates PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        RESOURCE_LOCK gpu-ttm-memory
        ENVIRONMENT ONEAPI_DEVICE_SELECTOR=level_zero:1
        TIMEOUT 1800
        # `model` (exact): the documented sweep excludes -LE '^model$', which
        # "model-loading" does not match, so an opted-in build would otherwise
        # sweep these two model loads.
        LABELS "gpu;model-loading;model"
    )
endif()

# sycl-canonical-gates-script: the stub-driven unit test of the gate script's
# OWN logic (tests/test-sycl-canonical-gates-script.sh) -- fail-closed
# preconditions, the no-device probe, and both pass/fail digit checks, all
# against fake llama-completion/llama-cli executables. CPU-only, no GPU
# label: this is what stops the gate script itself from being decorative,
# and it must run in every sweep that the real gpu-labelled test above is
# excluded from.
if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME sycl-canonical-gates-script
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-canonical-gates-script.sh
    )
    set_tests_properties(sycl-canonical-gates-script PROPERTIES
        LABELS "sycl;policy"
        TIMEOUT 120
    )
endif()

# sycl-inkling-profile-script: stub test of the Inkling profile runner. --dry-run covers the argument, command and
# environment cases; the real-run path (lock, Shmem wait, setvars, child, signals, markers) runs against stub
# binaries, a fake lock directory and a fake meminfo. It never locks the real GPU or loads a model. The race and
# group-signal cases sleep for seconds, hence the longer timeout.
if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME sycl-inkling-profile-script
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-inkling-profile-script.sh
    )
    set_tests_properties(sycl-inkling-profile-script PROPERTIES
        LABELS "sycl;policy"
        TIMEOUT 300
    )

    # sycl-lock: the take/holder/release contract of scripts/sycl-lock.sh against a fake lock directory and PATH
    # shims for a mkdir that succeeds on an existing directory and a foreign holder that appears mid-take.
    llama_test_cmd(
        bash
        NAME sycl-lock
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lock.sh
    )
    set_tests_properties(sycl-lock PROPERTIES
        LABELS "sycl;policy"
        TIMEOUT 120
    )
endif()

if (NOT WIN32)
    # Python source-assertion test for the decode-timeline profiling pipeline.
    # Registered because tasks that modify sycl-gptoss-decode-timeline-profile.sh
    # or parse-sycl-timeline.py need a gate the lead can run; tests/ holds dozens
    # of unregistered .py tests and this is the first one wired to ctest (see
    # llama.cpp-t5a2).
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
        set(LLAMA_PYTHON3 ${Python3_EXECUTABLE})
    else()
        # Register anyway. A configure-time bail-out would leave `ctest -N`
        # reporting "Total Tests: 0", which is byte-identical to the test never
        # having been registered at all -- the failure this whole block exists
        # to prevent. Fall back to PATH and let a genuinely missing python3
        # fail loudly at run time, as test-sycl-alloc-policy above would if
        # bash were missing.
        set(LLAMA_PYTHON3 python3)
    endif()

    # Parser census gate: runs `scripts/audit-sycl-static-storage.py
    # --check-classification` against the COMMITTED inventory. It fails when a
    # static object is added, removed or reclassified, and passes a line-only
    # drift with a note (llama.cpp-6upb): line and evidence columns move with
    # every unrelated SYCL edit. Its positive control is a planted
    # reclassified row; a planted line shift is the control that it passes.
    # It also generates a matching inventory in a temp tree and proves, on
    # copies of it, that a blank line near the top of an input passes
    # --check-classification while the byte-exact --check (the regen verifier)
    # still rejects it, and that an added namespace-scope static fails
    # --check-classification by name. The plain unittest script exits 77 when
    # g++ or pinned parser packages are unavailable, so dependency absence is
    # visible as Skipped rather than a vacuous pass. Each census parse costs
    # about a CPU-minute; the test runs nine in three waves (3 concurrent, then
    # 1 generate, then 5 concurrent), so TIMEOUT allows for this host's
    # permanent load (one parse took 6 min wall at load average ~125).
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-static-storage-audit
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-static-storage-audit.py
    )
    set_tests_properties(test-sycl-static-storage-audit PROPERTIES
        LABELS "sycl;policy;audit;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 3600
    )

    # Wiring gate for the Phase 0 zone-reset escape audit (llama.cpp-iiff). The
    # audit is env-gated instrumentation whose output IS the deliverable, and its
    # characteristic failure is silent: a reset site carrying no hook contributes
    # nothing to the capture, and a capture missing a site looks exactly like a
    # site with no escapes. It also encodes the canonical §12.5 lock order --
    # the audit mutex is isolated D and stays clear of the L4/L5 allocator locks
    # only through the declaration order of a stack guard, which is invisible at
    # the call site and easy to "tidy" away.
    #
    # llama_test_cmd rather than llama_test_pytest: this is a plain script with
    # top-level checks, not pytest test_ functions (see llama_test_pytest's own
    # doc comment above). --self-test is passed so the positive controls for the
    # order- and absence-based checks run in CI, not only by hand: those checks
    # pass vacuously on any tree that never had the defect.
    #
    # Host-only -- reads sources, builds nothing, loads no model, touches no
    # device. Labels deliberately avoid residency/mem-handle/cache so the
    # documented `-LE` throttled sweep still runs it.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-zone-reset-audit-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zone-reset-audit-source.py --self-test
    )
    set_tests_properties(test-sycl-zone-reset-audit-source PROPERTIES
        LABELS "sycl;policy;audit;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )

    # Source contract for the tracked-execution abort/drain path. It existed
    # unregistered since the abort work and so had never run in CI; llama.cpp-2dgc
    # is exactly the defect it is shaped to catch (a begin/submit/release ordering
    # invariant that no GPU-free test can reach at run time), so it is wired up
    # here rather than left to be run by hand.
    #
    # llama_test_cmd rather than llama_test_pytest: a plain script with top-level
    # checks, not pytest test_ functions (see llama_test_pytest's doc comment).
    #
    # Host-only -- reads sources, builds nothing, loads no model, touches no
    # device. Labels deliberately avoid residency/mem-handle/cache so the
    # documented `-LE` throttled sweep still runs it.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-execution-abort-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-execution-abort-source.py
    )
    set_tests_properties(test-sycl-execution-abort-source PROPERTIES
        LABELS "sycl;execution;policy;python"
        TIMEOUT 120
    )

    llama_test_pytest(
        ${LLAMA_PYTHON3}
        NAME test-sycl-decode-timeline-profile-script
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-decode-timeline-profile-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;profiling;tdd"
        TIMEOUT 120
    )

    # Placement gate for the one-shot SYCL timeline flush. Unregistered until
    # llama.cpp-sacs, which is why the first-step-wins decode capture shipped:
    # both call sites were individually asserted here, their composition was
    # not, and nothing ran the file at all.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-flush-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;profiling;tdd"
        TIMEOUT 120
    )

    # Coverage gate for CMAKE_CXX_LINK_DEPENDS_USE_LINKER. The variable is
    # directory-scoped, so every directory holding an icpx-linked target needs
    # its own copy; for a long time only ggml/src/ggml-sycl/ had one and nine
    # targets across four other directories were relinked on every build,
    # silently -- nothing failed and nothing warned, builds were merely never
    # incremental (llama.cpp-9ubg). This asserts directory five fails loudly.
    #
    # Registered rather than left to pytest-by-hand for the reason this file's
    # own llama_test_pytest doc comment gives: an unregistered pytest-style
    # file exits 0 for any state of the code under test, which would make a
    # gate against vacuous passes itself a vacuous pass.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-link-depends-coverage.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;build;policy"
        TIMEOUT 120
    )

    # Coverage gate for src/CMakeLists.txt's add_library(llama ...) source
    # list: every tracked top-level src/*.cpp must appear in it (src/models/
    # is exempted -- it is covered by a `file(GLOB ...)`, checked separately
    # by the same script). llama.cpp-habh: an upstream-merge conflict
    # resolution (ff333a570) silently dropped four fork-local modules from
    # this list -- they kept compiling into stale build trees for months
    # (build-13qq, build_no_f16) while HEAD's own build silently linked
    # without them. A source present on disk but absent from the build fails
    # at LINK time in whatever *test* happens to need its symbols, which
    # names the wrong culprit -- see this script's module docstring.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-src-cmake-coverage.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "build;policy"
        TIMEOUT 60
    )

    # Gate for the skip policy itself: a test that skips must exit 77, and
    # llama_build_and_test() must keep SKIP_RETURN_CODE 77 so ctest scores that
    # as "Skipped" rather than "Passed" (or, for a test that already exits 77
    # deliberately like test-llama-archs, rather than "Failed"). llama.cpp-nwip:
    # get_model_or_exit() exited EXIT_SUCCESS, so three model-requiring tests
    # reported green in 0.18 s having loaded nothing. Both halves of the fix are
    # one edit from gone -- tests/get-model.cpp is upstream code a rebase can
    # revert, and the property is a single line here -- so this asserts the
    # source text AND runs a binary to check the exit code. Needs no model and
    # no GPU: the skip path returns before llama is touched.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-skip-policy.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "build;policy"
        TIMEOUT 180
    )
    # Resolved at generate time, so the target may be declared further down this
    # file. Passing the path beats having the script guess a build directory --
    # it cannot know which one ctest is running from.
    set_property(TEST test-skip-policy PROPERTY
        ENVIRONMENT "LLAMA_TEST_SKIP_BINARY=$<TARGET_FILE:test-autorelease>")

    # Gate for the single _gzip exclusion predicate in ui/apps/chat/CMakeLists.txt,
    # which is consumed by both list(FILTER ... REGEX) and if(... MATCHES). It
    # was two hand-written patterns and they drifted, so a real directory merely
    # beginning "_gzip" was silently dropped from the watch while its files
    # stayed declared -- see llama.cpp-9ubg.
    #
    # Driven with cmake -P rather than pytest because the property under test is
    # CMake's own regex behaviour under those two operators; Python's `re` is a
    # different engine and would agree only by luck. Needs no build and no
    # dist/ fixture -- it reads the pattern out of the file and runs it against
    # a synthetic path list, including a negative control that re-runs the same
    # cases against the known-bad pattern and requires them to be rejected.
    llama_test_cmd(
        ${CMAKE_COMMAND}
        NAME test-ui-gzip-exclude
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS -DUI_CMAKE=${PROJECT_SOURCE_DIR}/ui/apps/chat/CMakeLists.txt
             -P ${CMAKE_CURRENT_SOURCE_DIR}/test-ui-gzip-exclude.cmake
    )
    set_tests_properties(test-ui-gzip-exclude PROPERTIES
        LABELS "build;policy"
        TIMEOUT 60
    )

    # Gate for the UI bundle version order in ui/apps/chat/ui-version.cmake: env
    # overrides, then the committed pin, then the build-number derivation. Without
    # the pin the build embeds the floating bundle, which can stop matching this
    # tree's server code at any time.
    llama_test_cmd(
        ${CMAKE_COMMAND}
        NAME test-ui-version-pin
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS -DUI_VERSION_CMAKE=${PROJECT_SOURCE_DIR}/ui/apps/chat/ui-version.cmake
             -DUI_CMAKE=${PROJECT_SOURCE_DIR}/ui/apps/chat/CMakeLists.txt
             -P ${CMAKE_CURRENT_SOURCE_DIR}/test-ui-version-pin.cmake
    )
    set_tests_properties(test-ui-version-pin PROPERTIES
        LABELS "build;policy"
        TIMEOUT 60
    )

    # Conservation gate for parse-sycl-timeline.py's three-way gap-class split,
    # driven by the checked-in synthetic trace next to it (never live hardware).
    #
    # Unlike its sibling above this file is a plain script (def main() + a
    # __main__ guard), so it needs python3 only -- deliberately NOT registered
    # under a pytest probe, which would make a test that has no pytest
    # dependency silently vanish on a machine that merely lacks pytest.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-timeline-gap-class-conservation
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-gap-class-conservation.py
    )
    set_tests_properties(test-sycl-timeline-gap-class-conservation PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # Conservation + non-vacuity gate for parse-sycl-gap-causes.py's split of
    # runtime_idle into its four causes. The sibling gate above proves the three
    # gap *classes* balance; it cannot see whether runtime_idle -- the
    # classifier's else branch -- is signal or residual, which is the number
    # phase-2 scoping is drawn from. Same plain-script rationale as above.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-gap-causes
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gap-causes.py
    )
    set_tests_properties(test-sycl-gap-causes PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # Scorer gate for the `[GRAPH-DIAG] phase=final` line that
    # ggml_backend_sycl_free prints. scripts/sycl-graph-diag-score.sh is the one
    # authority GW7 and GRP read their counts through; this test runs that script
    # over a synthetic log formatted from the real literal in ggml-sycl.cpp
    # (last qualifying line, left-anchored keys, VOID instead of a zero).
    # Pure Python and host-only: it allocates nothing and loads no model.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-graph-diag-final-scorer
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-graph-diag-final-scorer.py
    )
    set_tests_properties(test-sycl-graph-diag-final-scorer PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # cpu-dispatch.cpp functions are host executors inside a device dispatch;
    # their resolver calls must sit inside a ggml_sycl_host_executor_region or
    # the resolver host-return counter reads host execution as device reads.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-cpu-dispatch-resolver-region
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cpu-dispatch-resolver-region.py
    )
    set_tests_properties(test-sycl-cpu-dispatch-resolver-region PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 60
    )

    # ggml core clauses of the context-tenant planning path: the scheduler tests
    # every gallocr reserve, and a failed reserve invalidates the node layout so
    # the next same-shape alloc_graph reserves again instead of using a NULL buffer.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-context-tenant-plan-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-context-tenant-plan-source.py
    )
    # The mutant sweep of gate 22 reads every tracked file; ~20 s idle, and this host is never idle.
    set_tests_properties(test-sycl-context-tenant-plan-source PROPERTIES
        LABELS "sycl;tdd;python"
        TIMEOUT 180
    )

    # th32 §11 T5: no unit a standalone cache test target compiles names a GGML_SYCL_PRIVATE_TESTING-only symbol of
    # the lazy IO pool. Those targets compile unified-cache.cpp from source but take the pool from the ordinary library,
    # so such a reference is an undefined symbol at link time, which a syntax-only check cannot see. The pin derives the
    # targets from ggml/src/ggml-sycl/CMakeLists.txt and the symbols from lazy-io-pool.hpp, and plants its controls.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-lazy-ring-mutant-selector-closure-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lazy-ring-mutant-selector-closure-source.py
    )
    set_tests_properties(test-sycl-lazy-ring-mutant-selector-closure-source PROPERTIES
        LABELS "sycl;host;python;source-contract"
        TIMEOUT 120
    )

    # Gate 27 (llama.cpp-zhcn): the holder census, producer half.  A cache that only
    # compares a source holds a mem_handle_identity, never a mem_handle (§B.2); the
    # gate pins the producer fixes and proves itself on mutants of the real source.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-holder-census-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-holder-census-source.py
    )
    set_tests_properties(test-sycl-holder-census-source PROPERTIES
        LABELS "sycl;tdd;python"
        TIMEOUT 180
    )

    # Gates 3, 23, 29, 30, 31, 36 and 37 (llama.cpp-zhcn): the backend half of the
    # re-plan protocol (chunk cap, graph clear, host_task and queue censuses, the L0
    # token and its witnesses, the plan override, the measure backend, the pool gates).
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-replan-census-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-replan-census-source.py
    )
    set_tests_properties(test-sycl-replan-census-source PROPERTIES
        LABELS "sycl;tdd;python"
        TIMEOUT 400
    )

    # llama.cpp-5tdy: the placement plan's per-op read path reads the residency
    # summary -- has_host_experts and mul_mat_id's residency predicates do not
    # sweep every expert through lookup_expert_placement.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-placement-read-path-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-placement-read-path-source.py
    )
    set_tests_properties(test-sycl-placement-read-path-source PROPERTIES
        LABELS "sycl;tdd;python"
        TIMEOUT 60
    )

    # Regression + arithmetic gate for parse-sycl-gap-device-split.py, the
    # device-clock A/B decomposition the Cluster B verdict rests on. Registered
    # because that script shipped with a reproducible ZeroDivisionError: its
    # aggregate percentage divided by a gap total that is 0.0 whenever no gap
    # between consecutive device events is ever recorded -- a single device
    # event, or a pair where the second is fully contained in the first. Neither
    # input is malformed, and the adjacent "no device events at all" case was
    # already guarded, so this was the same failure one step later. The zero-gap
    # cases here are that regression test.
    #
    # It also pins the numbers, not just the exit code: the A/B split and the
    # equal-node_idx floor-calibration case are asserted against hand-computed
    # totals, because the floor is what makes the measured 30.42 us meaningful.
    # Same plain-script rationale as its two siblings above.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-gap-device-split
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gap-device-split.py
    )
    set_tests_properties(test-sycl-gap-device-split PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # Gate for parse-sycl-sched-census.py, which reads the qwen4exp op census
    # (docs/backend/sycl-qwen4exp-op-census.md) out of a GGML_SCHED_DEBUG=2 log.
    # An empty census reads as "no gaps", so the gate plants CPU splits in a
    # synthetic dump and requires them counted, and requires a log with no dump
    # to come back VOID. It also checks that every rule in the checked-in
    # prediction names an op ggml actually prints. Same plain-script rationale
    # as its siblings above.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-sched-census
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-sched-census.py
    )
    set_tests_properties(test-sycl-sched-census PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # The Q4R transfer join (scripts/sycl-q4r-copy.py) on synthetic graphs: no device, model or archive.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-q4r-copy
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-q4r-copy.py
    )
    set_tests_properties(test-sycl-q4r-copy PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
    )

    # Gate for sycl-qwen4exp-vehicle-rewrite.py, which writes the census vehicle
    # whose tensor types and layouts the census cannot see. Standard-library Python
    # that runs the script through its /usr/bin/python3 shebang (this host's
    # ctest interpreter cannot load numpy), so it skips (77) where that
    # interpreter is missing or cannot import gguf-py (numpy and yaml).
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-qwen4exp-vehicle-rewrite
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-qwen4exp-vehicle-rewrite.py
    )
    set_tests_properties(test-sycl-qwen4exp-vehicle-rewrite PROPERTIES
        LABELS "sycl;profiling;tdd;python"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )

    # Arithmetic gate for scripts/moe-cache-sim.py (llama.cpp-05mh), the
    # expert-routing cache simulator fed by examples/moe-trace. Pytest-style, so
    # it goes through llama_test_pytest. Hand-built synthetic traces only: no
    # model, no device. Two of its tests skip on their own (the gguf-py size
    # reader without numpy, the C++ trace cross-check without the built tool).
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-moe-cache-sim.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "python"
        TIMEOUT 120
    )
    # Hand the gate the tracer built beside it so its C++/Python format
    # cross-check runs instead of skipping. The binary is not a test dependency
    # (ctest does not build it); an unbuilt one still skips.
    if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_EXAMPLES AND NOT EMSCRIPTEN)
        set_property(TEST test-moe-cache-sim APPEND PROPERTY ENVIRONMENT
            "LLAMA_MOE_TRACE_BIN=$<TARGET_FILE:llama-moe-trace>")
    endif()

    # ---------------------------------------------------------------------
    # RESTORED COVERAGE, batch 1/N (llama.cpp-0igs): 37 pytest-style gates for
    # the scripts/ profiling toolchain that were in-tree and UNREGISTERED.
    #
    # Unregistered is not "not run" here, it is WORSE: every one of these files
    # is pytest-style (module-level test_* functions, no __main__ guard), so
    # `python3 <file>` defines the tests, calls none, and exits 0 for ANY state
    # of the code under test.  See this file's llama_test_pytest doc comment.
    #
    # Each was RUN before being registered, and each was MUTATION-CHECKED: a
    # shadow repo root (every path symlinked back except one writable copy of
    # the target) with the target gutted, confirming the gate goes red.  Six
    # were checked this way -- timeline-parser, kernel-profiler-source-binbcast,
    # vtune-source-line-checker, zebin-line-table-parser, staged-ledger-merger,
    # moe-gateup-bundle4-fullgroup -- all six detected the mutation, and a
    # no-op mutation was run as a negative control to prove the harness was not
    # simply reporting failure unconditionally.  Registering a test that cannot
    # fail is worse than leaving it unregistered: it manufactures a green ctest
    # line and the authority that carries.
    #
    # These import the target out of scripts/ and drive it with synthetic input,
    # so they are behavioural, not textual, and do not go red on reformatting.
    #
    # LABELS: `sycl;python;script-gate`.  None of the three matches the
    # throttled sweep's -LE 'residency|mem-handle|cache' denylist, so the sweep
    # actually runs them -- which is the entire point.  They allocate nothing,
    # touch no device and need no oneAPI, so they are safe at any parallelism.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ablation-delta-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-down-variant-profile-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-dpas-capabilities.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-full-attribution-profile-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gptoss-moe-gateup-work-reduction-harness.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gptoss-moe-multirhs-gateup-harness.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gtpin-bbl-pc-count-extractor.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-iga-pc-disasm-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-iga-zebin-extractor.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-intel-pc-sampling-capability-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profile-bandwidth.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profile-coverage.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profile-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-layer-ledger-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-logit-oracle.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        NAME test-fixed-prefix-offline
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-fixed-prefix.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-pc-sample-source-line-resolver.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-profile-ledger-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-decode-edges.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-f16-src1-plane.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zero-alloc-trace.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-q4r-capture.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-q4r-dot4-dispatch.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-q4r-projection.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-q4r-receipt.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-kv-type-quality.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-pti-instcount-extractor.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-pti-l0-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-source-attribution-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-source-line-debug-matrix-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-staged-attribution-profile-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-staged-ledger-merger.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-stage-manifest-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ur-stderr-converter.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ur-trace-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-asm-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-exports-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-l0-host-task-converter.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-source-line-checker.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-source-line-enablement-docs.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-source-line-feasibility-script.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-vtune-task-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zebin-asm-source-line-resolver.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zebin-line-table-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zebin-line-table-source-csv.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;script-gate"
        TIMEOUT 120
    )

    # ---------------------------------------------------------------------
    # New gate, not part of the llama.cpp-0igs restoration above or below
    # (llama.cpp-0rhb): the parser and the dry-run argument handling for the
    # qwen4exp MTP acceptance measurement (scripts/parse-qwen4exp-mtp-
    # acceptance.py, scripts/qwen4exp-mtp-acceptance.sh).  Pure text and
    # `bash --dry-run`: no model load, no device, no oneAPI.  Pytest-style, so
    # it is registered through llama_test_pytest like its neighbours; it is
    # labelled `python` (the audit's R8) and not `sycl`, because it has nothing
    # to do with the SYCL backend.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-qwen4exp-mtp-acceptance-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "python;script-gate"
        TIMEOUT 120
    )

    # ---------------------------------------------------------------------
    # RESTORED COVERAGE, batch 2/N (llama.cpp-0igs): 26 pytest-style SOURCE
    # assertions over ggml-sycl/ and tools/, same unregistered-so-vacuous
    # situation as batch 1 above.
    #
    # These differ from batch 1 in kind and the difference matters when one
    # goes red: batch 1 drives a scripts/ module with synthetic input and
    # asserts on BEHAVIOUR, whereas these assert that specific LITERAL TEXT is
    # present in a source file.  So a red gate here means either the invariant
    # was lost OR the text was merely reworded/realigned, and the two are not
    # distinguishable from the failure alone.  Read the diff before concluding
    # a defect.
    #
    # That brittleness is not hypothetical and it is why four sibling files are
    # deliberately NOT registered here -- see the DECLINED block below.
    #
    # Registered anyway, because the alternative is worse: a source assertion
    # is the only thing that can see an invariant deleted from a file that
    # still compiles and still passes every runtime gate.
    #
    # Mutation-checked like batch 1 (shadow root, target gutted, gate must go
    # red), including a no-op negative control.
    #
    # LABELS avoid the throttled sweep's -LE 'residency|mem-handle|cache'
    # denylist.  Host-only: no device, no oneAPI, no allocation.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fp16-converters.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;converter"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-e2e-profile-compute-forward-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-e2e-profile-fattn-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-packed-k-lifecycle-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;lifecycle"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-graph-allocator-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;onednn;allocator"
        TIMEOUT 120
    )
    # llama.cpp-jwjz: the oneDNN SDPA dispatcher splits an op's query rows into executes whose Graph scratch fits
    # half the allocator's own DIRECT cap, so no chunk takes the allocator's oversized early-out. Host-only, needs
    # no build. Run WITH --self-test so each pin is proven to catch its mutant.
    add_test(NAME test-sycl-fattn-onednn-chunk-source
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-onednn-chunk-source.py --self-test
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-fattn-onednn-chunk-source PROPERTIES
        LABELS "sycl;python;source-assert;onednn;hostonly" TIMEOUT 120)
    # llama.cpp-o3a0: keeps src/llama-model.cpp's replicated oneDNN SDPA
    # head-dim eligibility rule (it cannot include the SYCL-only
    # fattn-onednn.cpp to share the real predicate) in sync with the rule it
    # mirrors -- same env var, same parse, same D thresholds.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-graph-floor-eligibility-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;onednn;eligibility"
        TIMEOUT 120
    )
    # llama.cpp-3aos: pins the shape of the SYCL KV planner's per-layer
    # sizing fix -- n_seq_max actually consumed by the SWA cell formula, the
    # three-kind (FULL/SWA/SHARED) switch with SHARED charged 0, and the
    # runtime transaction body threading its caller's n_seq_max into
    # next_kv_info before the KV budget is recomputed.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-layer-sizing-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;kv;sizing"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-direct-mem-op-extents.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;mem-handle;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-nonfa-attn-scratch-guard-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    # The runtime-context refusal of a oneDNN Graph attention scratch the load did not plan: where the transaction
    # calls it, when it stands aside, that a probe asks it, and that the refusal names a -ub. Host-only text checks.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-graph-scratch-refusal-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120
    )
    # llama.cpp-o65k: dispatch-tuning JSON becomes opt-in via
    # GGML_SYCL_DISPATCH_TUNING_JSON (no more unconditional /tmp default and
    # per-start WARN).
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-dispatch-tuning-optin-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    # llama.cpp-36j0: a pinned-pool WEIGHT-role host owner is a trusted USM copy endpoint, so a copy from a
    # host-planned expert is a direct DMA; the qwn5 graph-recording exclusion stays verbatim. Text only.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mem-ops-host-scope-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    # llama.cpp-z5fn: load_tensors must feed planner_owns_placement (SYCL) into the lazy AUTO decision.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-model-lazy-auto-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "python;source-assert"
        TIMEOUT 120
    )
    # llama.cpp-z5fn: the default [HOSTMEM] path must not reach smaps/mallinfo2.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-hostmem-default-cheap-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-supports-op-foreign-buffer-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;placement"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmid-admission-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;placement"
        TIMEOUT 120
    )
    # llama.cpp-9qjy: a BF16 dense weight runs natively from the BF16 bytes the planner placed; the
    # lazily allocated, unplanned F32 copy is gone and the executor allocates and waits on nothing.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-bf16-native-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;placement;hostonly"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-supports-op-indexed-moe-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;placement;moe"
        TIMEOUT 120
    )
    # llama.cpp-zoly / llama.cpp-nkfc: the MoE MMVQ-ID layout advertisement
    # (ggml_sycl_select_moe_mmvq_layout, ggml_sycl_select_moe_expert_cache_layout)
    # and refusal (ggml_sycl_mul_mat_id_vec_q) sites must be roster-derived
    # (moe-mmvq-tables.hpp), not a hand-maintained {Q4_0, Q8_0} type list.
    # Content-greps the whole SYCL backend at run time rather than trusting a
    # frozen list of sites -- see the module docstring for the deliberately
    # unfixed common.hpp exception.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-mmvq-layout-roster-agreement-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;hostonly"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-packed-k-live-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;lifecycle"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-secondary-stage-source-lifetime.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;lifecycle"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-e2e-profile-memory-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-bench-profiling-debug-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-context-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-attention-ops.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-binbcast.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    # A recorded bin-broadcast reads a staged graph input instead of raw-staging host memory. A main()-only script:
    # llama_test_pytest would collect no tests and fail with pytest's exit 5.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-binbcast-graph-input-staging-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-binbcast-graph-input-staging-source.py
    )
    set_tests_properties(test-sycl-binbcast-graph-input-staging-source PROPERTIES
        LABELS "sycl;python;source-assert"
        TIMEOUT 120
    )
    # An op that meets a source no recorded kernel can read makes a whole-graph recording run the graph directly
    # instead of failing graph_compute. main()-only, like the gate above.
    llama_test_cmd(
        ${LLAMA_PYTHON3}
        NAME test-sycl-graph-unrecordable-fallback-source
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-graph-unrecordable-fallback-source.py
    )
    set_tests_properties(test-sycl-graph-unrecordable-fallback-source PROPERTIES
        LABELS "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-copy.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-fattn.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-gemm.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-mmvq.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-window-path-submit-census-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-norm.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-row-mem-ops.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kernel-profiler-source-unified.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gateup-bundle4-fullgroup-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gateup-bundle4-layout-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gateup-bundle4-route-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gateup-optimization-path-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-gateup-work-reduction-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-resolved-batch-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;retained-route;mutation"
        # ~150 s on this host under its ambient load (measured 153 s, 2026-10-01): the mutation witnesses re-tokenise the
        # ~570k-character ggml_sycl_mul_mat_id body once per mutant. 120 s made a green run a timeout failure, and 600 s
        # was only 4x that: ambient load here swings several-fold, so give it 8x.
        TIMEOUT 1200
    )
    # Registered by llama.cpp-qeld: it sat unregistered while its pins went stale. Host-only source scan.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-retained-prompt-fusion-central-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;retained-route"
        TIMEOUT 60
    )
    # Behaviour of tests/sycl_gate.py itself: finish() must not pass with zero checks, and a failing generator
    # expression must not blame a stale module global. Spawns only python subprocesses.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gate-helper.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 60
    )
    # Every tests/test-sycl-*.py gate is registered, and pytest-style ones through llama_test_pytest. Run with
    # --self-test: it plants violations in temp trees and requires the audit to report each.
    add_test(NAME test-sycl-gate-registration-audit
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gate-registration-audit.py --self-test
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-gate-registration-audit PROPERTIES
        LABELS "sycl;python;source-assert" TIMEOUT 120)
    # The static audit cannot tell whether CMake reaches a registration (one behind a configuration guard or in an uncalled
    # function counts as registered); this compares it with this very build's ctest files. Only the default SYCL
    # configuration is censused: CENSUS_ABSENT_ALLOWLIST names what that configuration legitimately lacks.
    if (GGML_SYCL AND NOT GGML_BACKEND_DL)
        add_test(NAME test-sycl-gate-registration-census
            COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-gate-registration-audit.py
                    --census ${CMAKE_BINARY_DIR}
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        set_tests_properties(test-sycl-gate-registration-census PROPERTIES
            LABELS "sycl;python;source-assert" TIMEOUT 120)
    endif()
    # The generator that appends the pytest footer: planted inputs prove which files it footers, leaves alone and
    # normalises, and that its output satisfies the audit's R3.
    add_test(NAME test-sycl-pytest-footer-generator
        COMMAND ${LLAMA_PYTHON3} ${PROJECT_SOURCE_DIR}/scripts/sycl-add-pytest-footer.py --self-test
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-pytest-footer-generator PROPERTIES
        LABELS "sycl;python;source-assert" TIMEOUT 60)
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-canonical-aos-expert-handles-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;canonical-handle;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-buffer-base-alignment-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;alignment;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-graph-weight-layout-fallback-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;graph;mul-mat;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fa-graph-allow-default-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;graph;fa;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fa-decode-kernel-allowlist-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;graph;fa;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-dpas-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;fa;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-pool-legacy-release-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;graph;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fusion-alias-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;fusion;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-rmsnorm-fusion-route-decline-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;mulmat;fusion;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-universal-provenance-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;provenance;lifecycle;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-compute-extra-recycle-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;alloc;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-refusal-reason-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;diagnostics;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-mixed-direct-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-prestage-block-guard-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;prestage;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmid-publish-parity-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;publication;mutation"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-private-route-timeout-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe;production-route;timeout"
        TIMEOUT 30
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-profile-parser.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-rolecol-dpas-feasibility-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mxfp4-source-line-probe-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-op-support-predicates.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-source-line-probe-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-cache-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-compute-forward-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-timeline-wait-graph-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmvq-event-duration-guard.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 120
    )
    # The staging probe's skip counts PHYSICAL devices (the scheduler exposes one); pinned from its source.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-staging-probe-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert"
        TIMEOUT 60
    )
    # Registered by llama.cpp-qeld: both were declined as red (see the DECLINED note below), were repaired,
    # and then sat unregistered. Host-only text scans.
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-multirhs-gateup-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;moe"
        TIMEOUT 60
    )
    llama_test_pytest(
        ${LLAMA_PYTHON3}
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-staged-profiling-docs.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABEL "sycl;python;source-assert;profiling"
        TIMEOUT 60
    )
    # Registered by llama.cpp-qeld: script-style gates (they run their checks at import, so plain python3 is
    # the right form) that never had a registration. The first three read sources as text; the last compiles
    # tests/test-sycl-lifecycle-public-api.cpp with the host compiler ($CXX, default c++) and runs it.
    add_test(NAME test-sycl-intrusive-allocation-owner-foundation
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-intrusive-allocation-owner-foundation.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-intrusive-allocation-owner-foundation PROPERTIES
        LABELS "sycl;python;source-assert;host" TIMEOUT 60)
    add_test(NAME test-sycl-lock-audit-source
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lock-audit-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-lock-audit-source PROPERTIES
        LABELS "sycl;python;source-assert;host" TIMEOUT 60)
    add_test(NAME test-sycl-onednn-scratch-source
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-scratch-source.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-onednn-scratch-source PROPERTIES
        LABELS "sycl;python;source-assert;host" TIMEOUT 60)
    add_test(NAME test-sycl-lifecycle-public-wrappers
        COMMAND ${LLAMA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lifecycle-public-wrappers.py
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-sycl-lifecycle-public-wrappers PROPERTIES
        LABELS "sycl;python;source-assert;host" TIMEOUT 120
        SKIP_RETURN_CODE 77)

    # DECLINED, with reasons (llama.cpp-0igs).  Sibling .py gates in this
    # directory that are deliberately left unregistered.  Registering them would
    # put permanently-red lines in ctest for reasons that are NOT code defects,
    # and a suite with known-red lines in it stops being read.
    #
    #   test-sycl-end-to-end-profiling-docs.py
    #   test-sycl-mxfp4-tg-speedup-docs.py
    #       DELETED (llama.cpp-zxlp).  Both asserted on files that HAVE NEVER
    #       EXISTED in this repository: `research.md` at the root, and
    #       `activation/sycl-mxfp4-tg-speedup-final-review-20260707.md`.
    #       `git log --all --` on either path returned nothing, so they were not
    #       deleted artifacts, they were never committed (and no renamed
    #       in-tree equivalent was found).  Unpassable as written, so removed
    #       rather than registered; the deletion commit carries the reasoning.
    #
    #   test-sycl-moe-multirhs-gateup-source.py
    #   test-sycl-staged-profiling-docs.py
    #       Were declined here as red (a vertical-alignment-brittle literal; a reworded docs
    #       heading). Both gates were repaired since and pass, so they are registered above
    #       (llama.cpp-qeld); a gate left unregistered only because it was red is exactly how
    #       stale gates went unnoticed, and test-sycl-gate-registration-audit.py now fails on
    #       any unregistered gate.
    #
    # The two deleted gates above were RUN, not guessed: they asserted on files that never existed.
endif()

if (GGML_SYCL AND NOT GGML_BACKEND_DL)
    llama_build(test-sycl-kernel-profiler.cpp)
    target_sources(test-sycl-kernel-profiler PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/src/ggml-sycl/sycl-kernel-profiler.cpp)
    target_include_directories(test-sycl-kernel-profiler PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-kernel-profiler PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    # The seam-bearing profiler TU is compiled directly; ggml-sycl supplies
    # only its production timeline/runtime dependencies.
    target_link_libraries(test-sycl-kernel-profiler PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-kernel-profiler PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-kernel-profiler PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-kernel-profiler PRIVATE "-fsycl")
        target_link_options(test-sycl-kernel-profiler PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-kernel-profiler LABEL "main")

    # Stress gate for unified_cache::unpin_on_event -- the weight-cache lease
    # release that binbcast's post-op event gates. Registered 2026-07-29; the
    # file had been in-tree and UNREGISTERED, so it was never compiled by this
    # build at all and `ctest -R unpin-event` reported "No tests were found",
    # which reads identically to a passing selection. (An `add_test` for it does
    # exist in the stale `build-tests-sycl/` tree from an older configure --
    # do not mistake that for coverage here.)
    #
    # Labelled `cache;mem-handle` deliberately: it allocates GPU buffer objects,
    # so it must be EXCLUDED from the throttled full-suite run
    # (`ctest -LE 'residency|mem-handle|cache'`, see CLAUDE.md) whose parallelism
    # has OOM-killed this host. An explicit `-R` still selects it.
    llama_build(test-unified-cache-unpin-event.cpp)
    target_include_directories(test-unified-cache-unpin-event PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-unified-cache-unpin-event PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-unified-cache-unpin-event PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-unified-cache-unpin-event PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-unified-cache-unpin-event PRIVATE "-fsycl")
        target_link_options(test-unified-cache-unpin-event PRIVATE "-fsycl")
    endif()
    #
    # ENVIRONMENT pins the card, and it is load-bearing because the test's OWN
    # default is silently ineffective. main() opens with
    #     if (!getenv("ONEAPI_DEVICE_SELECTOR")) setenv(..., "level_zero:0", 1);
    # but by then the SYCL runtime has already enumerated devices, so the setenv
    # changes nothing. Measured 2026-07-30: run with the selector unset, the test
    # prints BOTH GPUs (B70 at level_zero:gpu:0, B50 at gpu:1) and selects logical
    # device 0 -- the Arc Pro B70. So an unqualified `ctest -R unpin-event` lands on
    # the BENCHMARK/measurement card and can perturb a concurrent capture. It does
    # NOT abort, and it does not honour its own level_zero:0 intent either; it just
    # takes whatever device 0 happens to be.
    #
    # Pinned to level_zero:1 (Arc Pro B50, the validation card) so a bare ctest run
    # is both self-consistent and off the measurement card. Device numbering is
    # machine-specific -- see CLAUDE.md's selector table before changing this; the
    # `device=N` in SYCL logs is the post-filter in-process index, not the physical
    # card.
    #
    # SEPARATE PREREQUISITE, do not conflate the two: oneAPI must be sourced
    # (`source /opt/intel/oneapi/setvars.sh --force`) or the runtime finds no
    # platform at all and the test aborts with "no devices found on any platform"
    # at dpct/helper.hpp. That is a missing runtime environment, not a selector
    # problem, and ENVIRONMENT here cannot fix it.
    llama_test(test-unified-cache-unpin-event LABEL "main" ARGS --mode=compare --iters=50)
    set_tests_properties(test-unified-cache-unpin-event PROPERTIES
        LABELS "sycl;cache;mem-handle"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 600
    )

    # Gate for llama.cpp-0oxf: the oneDNN Graph-scratch DIRECT-allocation
    # path must bound its outstanding bytes (checking, then waiting on, a
    # size-bucketed reuse pool and a byte cap rather than piling DIRECT
    # buffers up without limit) and must never hand oneDNN a null scratch
    # pointer on exhaustion -- it must log and abort instead. See the file
    # header comment for the full mechanism (the reuse pool, its per-size
    # depth bound, and the byte cap) and why the abort itself is exercised
    # through an always-compiled test hook rather than a fork()-based
    # death-check (SYCL + fork is a documented hang hazard on this host,
    # CLAUDE.md's SYCL Device Selection section).
    #
    # $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS> mirrors
    # test-sycl-fattn-onednn-gates's own pattern below: this test calls
    # onednn_graph_scratch_* symbols that only exist in the linked ggml-sycl
    # library when it was itself built with GGML_SYCL_DNNL=1, so the test's
    # own `#if GGML_SYCL_DNNL` compile-time skip must see the SAME value the
    # library was actually built with, not an independent guess.
    #
    # Labelled `cache;mem-handle` like test-unified-cache-unpin-event above --
    # it allocates real GPU buffer objects, so the throttled full-suite sweep
    # (`ctest -LE 'residency|mem-handle|cache'`) must exclude it.
    #
    # ENVIRONMENT pins the B50 (validation card), same reasoning as every
    # sibling SYCL gate registered in this file: a bare `ctest` cannot then
    # perturb a concurrent measurement on the B70. Device numbering is
    # machine-specific -- see CLAUDE.md's selector table before changing this.
    llama_build(test-sycl-onednn-graph-scratch-direct.cpp)
    target_include_directories(test-sycl-onednn-graph-scratch-direct PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-onednn-graph-scratch-direct PRIVATE ggml-sycl)
    target_compile_definitions(test-sycl-onednn-graph-scratch-direct PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-onednn-graph-scratch-direct PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-onednn-graph-scratch-direct PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-onednn-graph-scratch-direct PRIVATE "-fsycl")
        target_link_options(test-sycl-onednn-graph-scratch-direct PRIVATE "-fsycl")
    endif()
    # LABEL not passed: llama_test() defaults it to "main" already, and the
    # set_tests_properties() call right below immediately replaces LABELS
    # with the real set anyway, so passing it here would be dead.
    llama_test(test-sycl-onednn-graph-scratch-direct)
    # LD_LIBRARY_PATH addition: mirrors every sibling SYCL gate's ENVIRONMENT
    # in this file -- a direct (non-ctest) invocation without oneAPI's redist
    # lib on LD_LIBRARY_PATH prints SKIP with exit 0 (CLAUDE.md), so ctest
    # supplies it here rather than relying on the launching shell to have
    # sourced setvars.sh. GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS=1 is what lets
    # this specific binary call ggml_sycl_test_onednn_graph_scratch_force_direct_alloc_fail()/
    # _suppress_abort() at all -- see their gated setters in unified-cache.cpp;
    # no other registration in this file needs it, since no other test binary
    # calls those two symbols.
    set_tests_properties(test-sycl-onednn-graph-scratch-direct PROPERTIES
        LABELS "sycl;cache;mem-handle;onednn"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS=1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # Host-only companion to the gate above: pure-function coverage of
    # onednn_graph_scratch_zone_floor_bytes()'s shape-derived floor formula
    # (llama.cpp-0oxf), exercised through its exported test wrapper
    # (ggml_sycl_test_onednn_graph_scratch_zone_floor_bytes() -- the real
    # function has internal linkage). No device needed; it still links
    # ggml-sycl and needs -fsycl to compile the TU that declares the wrapper,
    # but performs no queue or device work, so it is NOT given the
    # `cache;mem-handle` labels above and DOES run in the throttled
    # full-suite sweep.
    #
    # Registered TWICE against the same binary (mirrors
    # test-unified-cache-unpin-event's --mode= argument pattern) because the
    # floor function's env-var read is memoized once per process -- the
    # "default" and "override" cases cannot both be exercised in one
    # invocation. `default` must run WITHOUT GGML_SYCL_ONEDNN_GRAPH_ZONE_MB
    # set; ctest inherits the launching shell's environment, so this also
    # relies on the two invocations being separate processes (true for any
    # ctest-registered test).
    llama_build(test-sycl-onednn-graph-floor.cpp)
    target_include_directories(test-sycl-onednn-graph-floor PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-onednn-graph-floor PRIVATE ggml-sycl)
    target_compile_definitions(test-sycl-onednn-graph-floor PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-onednn-graph-floor PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-onednn-graph-floor PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-onednn-graph-floor PRIVATE "-fsycl")
        target_link_options(test-sycl-onednn-graph-floor PRIVATE "-fsycl")
    endif()
    # LABEL not passed here either -- same reasoning as above.
    llama_test(test-sycl-onednn-graph-floor ARGS --mode=default)
    # ENVIRONMENT additions:
    #   - LD_LIBRARY_PATH: mirrors every sibling SYCL gate in this file, same
    #     reasoning as test-sycl-onednn-graph-scratch-direct above -- this
    #     binary links ggml-sycl and IntelSYCL::SYCL_CXX even though it
    #     touches no device, so a direct invocation without oneAPI's redist
    #     lib on the path is still the "prints SKIP, exits 0" trap CLAUDE.md
    #     documents.
    #   - GGML_SYCL_ONEDNN_GRAPH_ZONE_MB= (empty, i.e. explicitly cleared):
    #     onednn_graph_scratch_zone_floor_bytes() treats an empty value the
    #     same as unset (unified-cache.cpp: `env && env[0] != '\0'`), so this
    #     is what actually forces --mode=default to run the FORMULA rather
    #     than silently inheriting whatever value the invoking shell happens
    #     to have set for this var -- without it, all seven rows in
    #     test_default_formula() fail if the launching environment carries an
    #     override.
    set_tests_properties(test-sycl-onednn-graph-floor PROPERTIES
        LABELS "sycl;onednn"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_ONEDNN_GRAPH_ZONE_MB="
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
    # Registered via llama_test()'s NAME/ARGS override (not a hand-rolled
    # add_test()) so it goes through the same COMMAND-construction path as
    # every other test in this file, keeping its ENVIRONMENT properties.
    llama_test(test-sycl-onednn-graph-floor NAME test-sycl-onednn-graph-floor-override ARGS --mode=override)
    set_tests_properties(test-sycl-onednn-graph-floor-override PROPERTIES
        LABELS "sycl;onednn"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_ONEDNN_GRAPH_ZONE_MB=99"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )

    # Decisive-experiment probe for llama.cpp-c6ah's own premise (see the
    # file's own header comment): does the bare
    # evt.get_info<command_execution_status>() query actually block on a
    # profiling-enabled queue, for both a host_task-produced event and a
    # device-kernel-produced one. Pure raw SYCL -- does not touch
    # onednn_graph_scratch_*, unified_cache, or any other ggml-sycl symbol,
    # so unlike the two registrations above it needs neither
    # target_link_libraries(... ggml-sycl) nor the matching
    # COMPILE_DEFINITIONS propagation.
    #
    # Labelled `sycl` only (no `cache`/`mem-handle`) since it allocates one
    # small device buffer, not the pool/arena machinery those labels exist
    # to flag for the throttled full-suite sweep.
    llama_build(test-sycl-event-status-blocking-probe.cpp)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-event-status-blocking-probe PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-event-status-blocking-probe PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-event-status-blocking-probe PRIVATE "-fsycl")
        target_link_options(test-sycl-event-status-blocking-probe PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-event-status-blocking-probe)
    # ENVIRONMENT: same LD_LIBRARY_PATH/selector reasoning as every sibling
    # SYCL gate above. GGML_TEST_SPIN_ITERATIONS is deliberately NOT set
    # here -- the binary's own built-in default is what ctest exercises;
    # override it by hand for a bare (non-ctest) re-calibration run.
    set_tests_properties(test-sycl-event-status-blocking-probe PROPERTIES
        LABELS "sycl"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )

    # Host-only gate for llama.cpp-oyfl: the non-flash-attention batched
    # mul_mat scratch demand formula (unified_cache_nonfa_attn_scratch_demand_bytes()
    # and its inverse) -- the sibling of the oneDNN Graph-scratch floor gate
    # immediately above, but NOT gated behind GGML_SYCL_DNNL (the path it
    # sizes for is the native SYCL/oneMath batched-mul_mat route, not a
    # oneDNN one). Same multi-registration shape for the same reason: the
    # formula's env-var read is memoized once per process, so "default",
    # "override", and "override-zero" cannot share one invocation.
    llama_build(test-sycl-nonfa-attn-scratch-demand.cpp)
    target_include_directories(test-sycl-nonfa-attn-scratch-demand PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-nonfa-attn-scratch-demand PRIVATE ggml-sycl)
    target_compile_definitions(test-sycl-nonfa-attn-scratch-demand PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-nonfa-attn-scratch-demand PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-nonfa-attn-scratch-demand PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-nonfa-attn-scratch-demand PRIVATE "-fsycl")
        target_link_options(test-sycl-nonfa-attn-scratch-demand PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-nonfa-attn-scratch-demand ARGS --mode=default)
    # ENVIRONMENT: LD_LIBRARY_PATH per every sibling SYCL gate (see the
    # onednn-graph-floor registration's comment above for why);
    # GGML_SYCL_NONFA_ATTN_SCRATCH_MB= (empty, explicitly cleared) forces
    # --mode=default to exercise the FORMULA rather than silently inheriting
    # whatever the launching shell happens to have set.
    set_tests_properties(test-sycl-nonfa-attn-scratch-demand PROPERTIES
        LABELS "sycl"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_NONFA_ATTN_SCRATCH_MB="
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
    llama_test(test-sycl-nonfa-attn-scratch-demand NAME test-sycl-nonfa-attn-scratch-demand-override ARGS --mode=override)
    set_tests_properties(test-sycl-nonfa-attn-scratch-demand-override PROPERTIES
        LABELS "sycl"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_NONFA_ATTN_SCRATCH_MB=77"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
    # Third registration: GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0 is a DISTINCT
    # override value from both "unset" (--mode=default above) and "77"
    # (--mode=override above) -- env_mb_override()'s memoized read means all
    # three must run as separate processes, same reasoning as the two
    # registrations above.
    llama_test(test-sycl-nonfa-attn-scratch-demand NAME test-sycl-nonfa-attn-scratch-demand-override-zero ARGS --mode=override-zero)
    set_tests_properties(test-sycl-nonfa-attn-scratch-demand-override-zero PROPERTIES
        LABELS "sycl"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )

    # Runtime gate for the SYCL settings self-report (llama.cpp-5bd8). Drives a
    # real registry -> ggml_backend_dev_init -> ggml_check_sycl() init and
    # asserts the report reaches the log callback. A source assertion would not
    # do: the reporting code was present and correct for months while its output
    # went nowhere, because upstream 67b2b7f2f pushed backend GGML_LOG_INFO above
    # the default log threshold.
    #
    # Labels deliberately exclude `cache`, `mem-handle` and `residency` -- the
    # throttled full-suite sweep in CLAUDE.md runs
    # `ctest -LE 'residency|mem-handle|cache'`, and a gate carrying one of those
    # would never run there.
    #
    # ENVIRONMENT pins the B50 (the validation card) rather than the B70, so a
    # bare `ctest` cannot perturb a concurrent measurement -- same reasoning as
    # test-unified-cache-unpin-event above, and the same caveat applies: device
    # numbering is machine-specific, see CLAUDE.md's selector table. oneAPI must
    # be sourced or the runtime finds no platform and the test aborts rather
    # than skipping.
    llama_build(test-sycl-env-report.cpp)
    target_link_libraries(test-sycl-env-report PRIVATE ggml-sycl)
    llama_test(test-sycl-env-report LABEL "main")
    set_tests_properties(test-sycl-env-report PROPERTIES
        LABELS "sycl;env"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # Gate for llama.cpp-fz2u: host_zone_settle() / zone_settle() (named
    # host_zone_reset() / zone_reset() before llama.cpp-37ba's rename) must
    # REFUSE to reset a zone that still holds a live registered allocation, instead of
    # aborting (9a0670712) or purging the registry and resetting anyway (the
    # behaviour before it, which recycled addresses still owned by live handles).
    #
    # The test asserts BOTH halves, and the second is the one that is easy to
    # lose: that a later reset SUCCEEDS once the owner releases. The refusal is
    # only safe because unified_free() drops the registry record for every zone,
    # including the reset-only SCRATCH/STAGING host zones that take no per-block
    # free -- if that erase ever becomes conditional, the zone would never reset
    # again for the process lifetime, silently. The refusal half alone still
    # passes in that broken world.
    #
    # Labels deliberately exclude `cache`, `mem-handle` and `residency`. Those
    # three are the CLAUDE.md throttled-sweep denylist
    # (`ctest -LE 'residency|mem-handle|cache'`), and the denylist is about
    # MEMORY-EXHAUSTION HAZARD, not subject matter -- carrying one would keep
    # this gate out of the only sweep that routinely runs it. Measured before
    # choosing: `free -g` available moved 0 GB across a run (see the fz2u task),
    # so it does not belong in the hazard family. Re-measure before adding a
    # label here; do not copy test-unified-cache-unpin-event's, which are
    # correct for it because it allocates GPU buffer objects in a loop.
    #
    # ENVIRONMENT pins the B50 (validation card) so a bare ctest cannot perturb a
    # measurement on the B70 -- same reasoning as the two gates above, and the
    # same caveat: device numbering is machine-specific, see CLAUDE.md's selector
    # table. oneAPI must be sourced or the SYCL runtime finds no platform.
    llama_build(test-sycl-zone-reset-live-refusal.cpp)
    target_include_directories(test-sycl-zone-reset-live-refusal PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-zone-reset-live-refusal PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-zone-reset-live-refusal PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-zone-reset-live-refusal PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-zone-reset-live-refusal PRIVATE "-fsycl")
        target_link_options(test-sycl-zone-reset-live-refusal PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-zone-reset-live-refusal LABEL "main")
    set_tests_properties(test-sycl-zone-reset-live-refusal PROPERTIES
        LABELS "sycl;lease;bugfix"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # test-sycl-compute-buffer-kv-zone (llama.cpp-kpjw): a compute buffer the RUNTIME zone will not serve (zone full, or
    # held back by the planned dense scratch's hold) lands in the arena's KV zone, is accounted against it and returns
    # every byte to it when freed; an unflagged request never goes there. It allocates a few MB through the real
    # unified_alloc() path with no model loaded, but it is a GPU allocation test of the mem-handle family, so it
    # carries `mem-handle` and stays out of the throttled sweep (run it by name, one at a time).
    llama_build(test-sycl-compute-buffer-kv-zone.cpp)
    target_include_directories(test-sycl-compute-buffer-kv-zone PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-compute-buffer-kv-zone PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-compute-buffer-kv-zone PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-compute-buffer-kv-zone PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-compute-buffer-kv-zone PRIVATE "-fsycl")
        target_link_options(test-sycl-compute-buffer-kv-zone PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-compute-buffer-kv-zone LABEL "main")
    set_tests_properties(test-sycl-compute-buffer-kv-zone PROPERTIES
        LABELS "sycl;mem-handle;bugfix"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # test-sycl-optional-layout-yield: a yield of optional layout copies must
    # hand their bytes back to the zone KV admission re-reads, pass over a
    # leased copy, and never touch a primary -- on a real device cache, with no
    # model loaded. Its memory cost has not been measured yet, so it carries
    # `cache` and stays out of the throttled sweep until it is (see the label
    # note on the gate above).
    llama_build(test-sycl-optional-layout-yield.cpp)
    target_include_directories(test-sycl-optional-layout-yield PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-optional-layout-yield PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-optional-layout-yield PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-optional-layout-yield PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-optional-layout-yield PRIVATE "-fsycl")
        target_link_options(test-sycl-optional-layout-yield PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-optional-layout-yield LABEL "main")
    set_tests_properties(test-sycl-optional-layout-yield PROPERTIES
        LABELS "sycl;cache;lease"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # test-sycl-moe-stream-ring-room: the window ring's planned room, n_slots x slot_bytes free in the WEIGHT zone,
    # funds every slot of moe_stream_ring::reserve, and one grain less funds one slot fewer -- on a real device cache,
    # with no model loaded. It allocates a 64 MB arena and fills its WEIGHT zone, so it carries `cache` and stays out of
    # the throttled sweep (run it by name, one at a time).
    llama_build(test-sycl-moe-stream-ring-room.cpp)
    target_include_directories(test-sycl-moe-stream-ring-room PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-moe-stream-ring-room PRIVATE ggml-sycl)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-moe-stream-ring-room PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-moe-stream-ring-room PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-moe-stream-ring-room PRIVATE "-fsycl")
        target_link_options(test-sycl-moe-stream-ring-room PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-moe-stream-ring-room LABEL "main")
    set_tests_properties(test-sycl-moe-stream-ring-room PROPERTIES
        LABELS "sycl;cache;moe"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # test-sycl-model-lifecycle-hooks: the weight-ownership hooks must actually
    # be INVOKED on a real llama_model load and teardown (llama.cpp-viga).
    #
    # test-sycl-reset-model-weight-lease-preserve proves what those hooks DECIDE,
    # by driving unified_cache directly -- which is exactly what makes it cheap
    # and what makes it blind to whether the backend ever calls them. This is the
    # other half. It is the only affordable test that walks the real path:
    # test-thread-safety also does, but peaks at 156-180 GB of Shmem and its exit
    # status is already consumed by two unrelated crashes (llama.cpp-oze0,
    # llama.cpp-09ep), so a verdict read from it is absorbed noise.
    #
    # Links ggml-sycl for the probe symbol but is NOT compiled with -fsycl: the
    # probe header deliberately pulls in no SYCL headers, so this stays a plain
    # C++ TU and adds no icpx device link to the build.
    #
    # SKIP_RETURN_CODE 77 is load-bearing, not boilerplate. This test's whole
    # value is proving a call happened; the failure mode to design against is a
    # run that reports green having loaded nothing. No device, no model file, or
    # no -m argument all exit 77, so ctest says "skipped" and a bare shell run
    # gets a non-zero status. The device check in particular is not cosmetic:
    # with no SYCL device there is no unified cache, yet the backend entry points
    # still run and would still advance the counters.
    #
    # Labels deliberately exclude `residency|mem-handle|cache` -- the CLAUDE.md
    # throttled-sweep denylist, which is about MEMORY-EXHAUSTION HAZARD, not
    # subject matter. This test DOES load a model onto a GPU, which is the
    # never-loop family's defining property, so the exclusion needs a number
    # rather than an assumption.
    #
    # EVIDENCE, with its date and conditions, because a threshold outlives the
    # hardware it was measured on and this file has been wrong that way before.
    # Measured on THIS binary, under the selector this registration pins:
    #
    #   2026-08-01, ONEAPI_DEVICE_SELECTOR=level_zero:1 (the pin below):
    #     Shmem   2.3 GB before load -> 2.3 GB after load -> 2.3 GB after free
    #     peak RSS 564.5 MB
    #   Shmem delta: ZERO. Not "small" -- nothing measurable.
    #
    # An earlier draft of this comment justified the label by inference from
    # llama.cpp-403s (~2.2 GB, measured under level_zero:0,1 on a different
    # binary). That figure was for a DUAL-GPU load and did not describe this
    # test; the number above replaces it. Retained only for the direction it
    # establishes: before llama.cpp-403s the same load cost ~127.8 GB, which
    # WOULD have belonged in the denylist -- so this label is a consequence of
    # that commit, not an intrinsic property of loading a model here.
    #
    # The test prints its own Shmem/MemAvailable before load, after load and
    # after free, so every run re-checks this rather than trusting the comment.
    # If a run shows a real delta, move it into the denylist and record the new
    # number, date and selector here. Note this holds for ONE load: the test
    # loads once and never loops, which is the never-loop rule, not an
    # exception to it.
    llama_build(test-sycl-model-lifecycle-hooks.cpp)
    target_include_directories(test-sycl-model-lifecycle-hooks PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-model-lifecycle-hooks PRIVATE ggml-sycl)
    llama_test(test-sycl-model-lifecycle-hooks LABEL "main" ARGS -m "${MODEL_DEST}")
    set_tests_properties(test-sycl-model-lifecycle-hooks PROPERTIES
        LABELS "sycl;lease;lifecycle;bugfix"
        FIXTURES_REQUIRED test-download-model
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # test-layout-cache: RESTORED per the llama.cpp-b8uv adjudication (see the
    # file's own header comment). Registered at 3c8f296fd:928-940, wiped by the
    # registration loss 0igs tracks; not a mock (all 5 entry points reach
    # production in ggml-sycl.cpp) and not rotted (its 10-arg
    # ensure_cached_alloc call matches the current signature).
    # Two controls the 3c8f296fd block lacked, both mandatory:
    #  - main() setenv()s ONEAPI_DEVICE_SELECTOR to level_zero:0 (the B70
    #    benchmark card) when unset; the setenv only fires when nothing is set,
    #    so pinning level_zero:1 here defeats it. Same trap as
    #    test-unified-cache-bugs.
    #  - It allocates weights through real device caches and backend buffers
    #    (OOM-hazard family): RUN_SERIAL, never looped, and LABELS carry
    #    "cache", so it runs by name or in the serial cache|mem-handle pass and
    #    never in the throttled sweep. Exits 77 on no-device.
    add_executable(test-layout-cache test-layout-cache.cpp)
    target_link_libraries(test-layout-cache PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-layout-cache PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-layout-cache PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-layout-cache PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-layout-cache PRIVATE "-fsycl")
    add_test(NAME test-layout-cache COMMAND $<TARGET_FILE:test-layout-cache>)
    set_tests_properties(test-layout-cache PROPERTIES
        LABELS "sycl;layout;cache;model-load;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        # DISABLED REMOVED -- all five of the first restored run's failures are
        # adjudicated, every one a stale oracle, every fix test-side. No product
        # change was needed or made by any of them.
        #
        #   test_mul_mat_layout_choice          llama.cpp-0tkh  the override is a
        #     selection hint; CPU routing is decided upstream and never consults
        #     it. Confirmed empirically -- host/auto == host/coalesced on both
        #     axes in artifacts/b8uv/0tkh-run.txt.
        #   test_layout_selection               llama.cpp-no1t  layout_policy no
        #     longer returns XMX_TILED on ANY branch; 3c8f296fd moved that to the
        #     planner (common.hpp:1070) and the MoE branch now yields SOA, or
        #     COALESCED without XMX (common.hpp:1359-1374).
        #   test_aos_drop                       llama.cpp-778b  \  one root cause:
        #   test_device_weight_layout_cache     llama.cpp-doyp  /  38c02b099 and
        #     b8afde8e9 turned ggml_sycl_get_weight_layout_ptr from a materializer
        #     into a lookup over S1-PRELOAD-staged weights. The AoS-drop invariant
        #     survives in the cache's own keying (unified-cache.cpp:14252-14298),
        #     so the fixtures now drive ensure_cached_alloc, the sanctioned
        #     test-only entry seam, and assert the identity fast path
        #     (ggml-sycl.cpp:29403-29422) on the device buft.
        #   test_model_load_host_buffer_is_pinned  llama.cpp-6qgl  renamed: both
        #     historical reasons to avoid pinning were retired by 73376bdfd and
        #     03dd78bab, and must_host_pinned is now unconditional at
        #     ggml-sycl.cpp:35391.
        #
        # This registration has never yet had a green run -- the previous two were
        # 1/7 and 3/7. If it reddens, read the PASS/FAIL roll-up main() prints
        # rather than the first stderr line: every sub-test runs to completion and
        # each failure names its own mechanism. Do NOT re-DISABLE and do NOT weaken
        # an oracle; take the named mechanism back to its ticket above.
        # It loads models, so run it ONCE. Never in a loop.
    )

    # llama.cpp-6cgq: Q8_0 SOA-vs-COALESCED MMVQ numerics. The ticket tried
    # two kernel-side fixes for a measured small-N bandwidth deficit (an
    # occupancy-geometry change, then a D-plane SLM-staging change); both
    # were refuted by GPU measurement and neither shipped (see the test
    # file's own header comment for the numbers) -- what remains is this
    # numerics coverage, kept because it is useful independent of which
    # layout wins any future default-flip decision: it compares the SOA and
    # COALESCED Q8_0 MMVQ kernels against each other AND against a CPU
    # reference that correctly quantizes activations to Q8_1 before the dot
    # product (a real bug in an earlier reference was caught and fixed
    # during this ticket). Needs the ggml-sycl-private-fixtures
    # layout-override hook (same mechanism test-layout-cache above and
    # test-q8-0-layout-cache-path-mmvq use) to force each weight tensor's
    # materialized layout deterministically -- a plain device-buffer upload
    # does not exercise SOA/COALESCED materialization at all, only the
    # model-load path does.
    add_executable(test-sycl-mmvq-q8-0-soa-numerics test-sycl-mmvq-q8-0-soa-numerics.cpp)
    target_link_libraries(test-sycl-mmvq-q8-0-soa-numerics PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-mmvq-q8-0-soa-numerics PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-mmvq-q8-0-soa-numerics PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-mmvq-q8-0-soa-numerics PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-mmvq-q8-0-soa-numerics PRIVATE "-fsycl")
    add_test(NAME test-sycl-mmvq-q8-0-soa-numerics COMMAND $<TARGET_FILE:test-sycl-mmvq-q8-0-soa-numerics>)
    set_tests_properties(test-sycl-mmvq-q8-0-soa-numerics PROPERTIES
        LABELS "sycl;mmvq;quant;soa;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # Q8_0 SOA weights through the backend: set_tensor and get_tensor, MUL_MAT at decode and prompt batch sizes,
    # GET_ROWS and MUL_MAT_ID, each against ggml's own Q8_0 dequantisation, with a reference built from the old
    # row-major scale order that the device output must not match. It loads no model. The backend reads
    # GGML_SYCL_ONEDNN_WOQ_Q8 once per process, so the binary is registered once per value.
    add_executable(test-sycl-q8-0-soa-kbn-backend test-sycl-q8-0-soa-kbn-backend.cpp)
    target_link_libraries(test-sycl-q8-0-soa-kbn-backend PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-q8-0-soa-kbn-backend PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-q8-0-soa-kbn-backend PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-q8-0-soa-kbn-backend PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q8-0-soa-kbn-backend PRIVATE "-fsycl")
    foreach(woq 1 0)
        add_test(NAME test-sycl-q8-0-soa-kbn-backend-woq${woq} COMMAND $<TARGET_FILE:test-sycl-q8-0-soa-kbn-backend>)
        set_tests_properties(test-sycl-q8-0-soa-kbn-backend-woq${woq} PROPERTIES
            LABELS "sycl;mmvq;quant;soa;device;gpu-serial"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_ONEDNN_WOQ_Q8=${woq};LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT 300
        )
    endforeach()

    # llama.cpp-612r, llama.cpp-ceoz: which kernel runs a few rows of a Q4_0 or Q4_K weight, by the layout the weight is
    # stored in, with each result against ggml's own dequantisation. It loads no model. The backend reads each row bound
    # (GGML_SYCL_Q4_0_MMVQ_MAX_ROWS, GGML_SYCL_Q4_K_MMVQ_MAX_ROWS) once per process, so the binary is registered once
    # with both at their default, which is 15 (the empty value; it also hides what the caller's shell exports), and once
    # with both at 8.
    add_executable(test-sycl-q4-0-few-rows-backend test-sycl-q4-0-few-rows-backend.cpp)
    target_link_libraries(test-sycl-q4-0-few-rows-backend PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-q4-0-few-rows-backend PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-q4-0-few-rows-backend PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-q4-0-few-rows-backend PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q4-0-few-rows-backend PRIVATE "-fsycl")
    foreach(arm default max8)
        if (arm STREQUAL "default")
            set(rows "")
        else()
            set(rows 8)
        endif()
        add_test(NAME test-sycl-q4-0-few-rows-backend-${arm} COMMAND $<TARGET_FILE:test-sycl-q4-0-few-rows-backend>)
        set_tests_properties(test-sycl-q4-0-few-rows-backend-${arm} PROPERTIES
            LABELS "sycl;mmvq;quant;soa;device;gpu-serial"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_Q4_0_MMVQ_MAX_ROWS=${rows};GGML_SYCL_Q4_K_MMVQ_MAX_ROWS=${rows};LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT 900
        )
    endforeach()

    # llama.cpp-54rz: the Q4_K int4 few-row route (GGML_SYCL_Q4_K_INT4_ROWS=1) on one-scale weights the test makes: each
    # row of a product of 2 to 63 rows in the bits it has in a two-row product, the two-row products and the outlier case
    # in a host reference's bits, one activation scale per 256 columns, the refusals, a shared activation and replay. It
    # loads no model. Battlemage G31 or G21 only (exit 77 elsewhere).
    add_executable(test-sycl-q4-k-int4-rows-backend test-sycl-q4-k-int4-rows-backend.cpp)
    target_link_libraries(test-sycl-q4-k-int4-rows-backend PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-q4-k-int4-rows-backend PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-q4-k-int4-rows-backend PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    # Its reference repeats the kernel's float order bit for bit, which icpx's default fast float model would not keep.
    target_compile_options(test-sycl-q4-k-int4-rows-backend PRIVATE "-fsycl" "-Wno-narrowing" "-fp-model=precise")
    target_link_options(test-sycl-q4-k-int4-rows-backend PRIVATE "-fsycl")
    add_test(NAME test-sycl-q4-k-int4-rows-backend COMMAND $<TARGET_FILE:test-sycl-q4-k-int4-rows-backend>)
    set_tests_properties(test-sycl-q4-k-int4-rows-backend PROPERTIES
        LABELS "sycl;mmvq;quant;device;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 900
    )
    # Whether the route is on, in the library, for each way a process can be started. The answer asks no device; the
    # selector keeps the cards out all the same.
    foreach(mode default on off forced-kernel forced-mmq)
        add_test(NAME test-sycl-q4-int4-route-${mode}
            COMMAND $<TARGET_FILE:test-sycl-q4-k-int4-rows-backend> --route ${mode})
        set_tests_properties(test-sycl-q4-int4-route-${mode} PROPERTIES
            LABELS "sycl;fusion;host"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            TIMEOUT 60
        )
    endforeach()

    # llama.cpp-ceoz: several activation rows over a Q4_K weight in one MMVQ launch give the bits of one launch a row.
    # It builds the kernel bodies of ggml-sycl/mmvq-rows-kernels.hpp for itself and runs them on the SYCL CPU device: no
    # model, no card, and no backend library, whose spir64 module of the MMVQ kernels does not compile for a CPU. The
    # comparison on the cards is in test-sycl-q4-0-few-rows-backend.
    add_executable(test-sycl-mmvq-q4-k-rows test-sycl-mmvq-q4-k-rows.cpp)
    target_link_libraries(test-sycl-mmvq-q4-k-rows PRIVATE ggml ggml-base)
    target_include_directories(test-sycl-mmvq-q4-k-rows PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-mmvq-q4-k-rows PRIVATE
        GGML_SYCL_WARP_SIZE=32)
    target_compile_options(test-sycl-mmvq-q4-k-rows PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-mmvq-q4-k-rows PRIVATE "-fsycl")
    add_test(NAME test-sycl-mmvq-q4-k-rows COMMAND $<TARGET_FILE:test-sycl-mmvq-q4-k-rows>)
    set_tests_properties(test-sycl-mmvq-q4-k-rows PROPERTIES
        LABELS "sycl;mmvq;quant;hostonly"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 900
    )

    # llama.cpp-wr5u: a Q4_0 weight whose f16 copy does not fit the planned oneDNN PP pair, run in chunks of output
    # rows through it, against ggml's own Q4_0 dequantisation. It loads no model; the planned halves are a test input.
    add_executable(test-sycl-q4-0-chunked-f16-backend test-sycl-q4-0-chunked-f16-backend.cpp)
    target_link_libraries(test-sycl-q4-0-chunked-f16-backend PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-q4-0-chunked-f16-backend PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-q4-0-chunked-f16-backend PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-q4-0-chunked-f16-backend PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q4-0-chunked-f16-backend PRIVATE "-fsycl")
    add_test(NAME test-sycl-q4-0-chunked-f16-backend COMMAND $<TARGET_FILE:test-sycl-q4-0-chunked-f16-backend>)
    set_tests_properties(test-sycl-q4-0-chunked-f16-backend PROPERTIES
        LABELS "sycl;quant;soa;device;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # Column-split form of the Q8_0 matvec against its row form and a CPU reference, SOA and coalesced. The cases are
    # in test-sycl-mmvq-q8-0-column-split-cases.h: the decode-profile shapes with and without a fused addend, SOA row
    # slices, and row counts that leave padded rows in the last work-group of each layout. It runs the production
    # launchers through the GGML_SYCL_PRIVATE_TESTING entry mmvq_test_q8_0_launch, so it links the private backend
    # objects. It loads no model and allocates under 2 MB of device memory. Pinned to the B70, the card whose decode
    # profile found the shapes; it exits 77 when no GPU is usable or the card would not take the split.
    add_executable(test-sycl-mmvq-q8-0-column-split test-sycl-mmvq-q8-0-column-split.cpp)
    target_link_libraries(test-sycl-mmvq-q8-0-column-split PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-mmvq-q8-0-column-split PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-mmvq-q8-0-column-split PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-mmvq-q8-0-column-split PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-mmvq-q8-0-column-split PRIVATE "-fsycl")
    add_test(NAME test-sycl-mmvq-q8-0-column-split COMMAND $<TARGET_FILE:test-sycl-mmvq-q8-0-column-split>)
    set_tests_properties(test-sycl-mmvq-q8-0-column-split PROPERTIES
        LABELS "sycl;mmvq;quant;device;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )

    # Q8_0 SOA kernels at their launch entries: the matvec (row and column-split forms), the tile matmul and the
    # dequantize-matvec kernels (mmvq_test_q8_0_launch, ggml_sycl_mmq_bench_launch, dmmv_test_q8_0_soa_launch). The
    # test builds the weights itself with the scale plane in [blocks_per_row][matrix_rows] order and compares with
    # ggml's own Q8_0 dequantisation. Each case also runs on a buffer in the old row-major order and must then miss the
    # reference. It loads no model. Pinned to the B70 like the column-split test, whose launch entry it shares.
    add_executable(test-sycl-q8-0-soa-kbn-kernels test-sycl-q8-0-soa-kbn-kernels.cpp)
    target_link_libraries(test-sycl-q8-0-soa-kbn-kernels PRIVATE ggml-sycl-private-fixtures)
    target_include_directories(test-sycl-q8-0-soa-kbn-kernels PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-q8-0-soa-kbn-kernels PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_PRIVATE_TESTING=1)
    target_compile_options(test-sycl-q8-0-soa-kbn-kernels PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q8-0-soa-kbn-kernels PRIVATE "-fsycl")
    add_test(NAME test-sycl-q8-0-soa-kbn-kernels COMMAND $<TARGET_FILE:test-sycl-q8-0-soa-kbn-kernels>)
    set_tests_properties(test-sycl-q8-0-soa-kbn-kernels PROPERTIES
        LABELS "sycl;mmvq;mmq;dmmv;quant;soa;device;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
endif()

# test-sycl-fattn-onednn-gates: oneDNN SDPA must reject unsafe FA layouts.
#
# RESTORED, not newly written.  This registration existed at
# 3c8f296fd:tests/CMakeLists.txt:990, built, ran and PASSED -- the proof is
# committed in this repo at artifacts/kkxtv7-5/ctest-materialization.log
# ("Test #100: test-sycl-fattn-onednn-gates ... Passed 0.11 sec").  At the next
# commit touching this file, d3dce4e0a, the file is upstream's 262-line version
# and its add_test count has gone 147 -> 3.  141 registrations disappeared at
# once; three have been rebuilt since, one at a time, by tasks that each
# happened to notice one missing test.  The test sources survived in the tree
# with nothing pointing at them, so passing tests became fossils: committed
# logs of runs that can no longer happen.
#
# HOW they were removed is NOT established, and this comment deliberately does
# not guess.  d3dce4e0a is a single-parent commit, so it was not a merge
# resolution there; a rebase onto upstream, a merge resolved in upstream's
# favour earlier in the chain, and a manual overwrite are all still open.  The
# counts are facts, the mechanism is not, and this backlog is largely made of
# plausible stories that hardened into repeated fact.
#
# That is a fourth failure mode distinct from the guard (llama.cpp-5exz),
# from never-registered sources (llama.cpp-0igs), and from a denylisted label.
# Those three are static states of the tree that a grep can find.  This one is
# a loss event, invisible in the current tree, detectable only by noticing that
# evidence of a passing test has no registration behind it.
#
# The block below is the ORIGINAL, verbatim apart from the added LABELS: it is
# known to have built and run, which a fresh guess would not be.  Note it links
# ggml + ggml-cpu and inherits ggml-sycl's COMPILE_DEFINITIONS through a
# TARGET_PROPERTY generator expression rather than linking the SYCL library --
# the test is host-only, allocates nothing and touches no device, so it needs
# no device pinning and no OOM-hazard label.
#
# LABELS are new.  The original had none, which meant it inherited only the
# default and no label denylist could reach it -- survivable here, but "only
# main" means "nobody classified this", not "this is safe" (CLAUDE.md).  None
# of these matches the throttled sweep's -LE 'residency|mem-handle|cache', so
# the sweep runs it, which is the entire point of restoring it.
if(GGML_SYCL)
    add_executable(test-sycl-fattn-onednn-gates test-sycl-fattn-onednn-gates.cpp)
    target_link_libraries(test-sycl-fattn-onednn-gates PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-sycl-fattn-onednn-gates PRIVATE ggml-cpu)
    endif()
    target_include_directories(test-sycl-fattn-onednn-gates PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-fattn-onednn-gates PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    # Absolute repo root for the source-reading gates: when scripts/sycl-build.sh
    # runs ccache with base_dir (its default) __FILE__ is relative to the build
    # directory, and this binary is install()ed and run from anywhere
    # (llama.cpp-vuy0).
    target_compile_definitions(test-sycl-fattn-onednn-gates PRIVATE
        LLAMA_CPP_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
    target_compile_options(test-sycl-fattn-onednn-gates PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-fattn-onednn-gates PRIVATE "-fsycl")
    install(TARGETS test-sycl-fattn-onednn-gates RUNTIME)
    add_test(NAME test-sycl-fattn-onednn-gates COMMAND $<TARGET_FILE:test-sycl-fattn-onednn-gates>)
    # SKIP_RETURN_CODE is new (llama.cpp-ay8c), and is the one departure from
    # "verbatim apart from LABELS" above.  Built without GGML_SYCL_DNNL the
    # binary's main() is the compile-guard stub, which used to print and return
    # 0 -- a green pass for a run that evaluated no gate.  It now returns 77 and
    # ctest reports the run as skipped.
    set_tests_properties(test-sycl-fattn-onednn-gates PROPERTIES
        LABELS "sycl;fattn;onednn;gates"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

# test-sycl-zero-alloc-check: llama.cpp-dcx6 -- the zero-alloc-check baseline
# tracker must re-baseline on phase transitions, not on every call. Host-only:
# it drives the pure state machine directly with plain (phase, bytes) pairs,
# no device, no allocation, no oneDNN.
if(GGML_SYCL)
    add_executable(test-sycl-zero-alloc-check test-sycl-zero-alloc-check.cpp)
    target_link_libraries(test-sycl-zero-alloc-check PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-sycl-zero-alloc-check PRIVATE ggml-cpu)
    endif()
    target_include_directories(test-sycl-zero-alloc-check PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-zero-alloc-check PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    target_compile_options(test-sycl-zero-alloc-check PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-zero-alloc-check PRIVATE "-fsycl")
    install(TARGETS test-sycl-zero-alloc-check RUNTIME)
    add_test(NAME test-sycl-zero-alloc-check COMMAND $<TARGET_FILE:test-sycl-zero-alloc-check>)
    set_tests_properties(test-sycl-zero-alloc-check PROPERTIES
        LABELS "sycl;zero-alloc;gates"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()

# test-sycl-getrows-q8-0-index-math: llama.cpp-go37 -- the 2-elements/thread
# Q8_0 AoS GET_ROWS kernel's index math (block/quant-index split, row-bounds
# guard). Host-only: calls the pure functions the device kernel calls
# directly, no device, no allocation.
if(GGML_SYCL)
    add_executable(test-sycl-getrows-q8-0-index-math test-sycl-getrows-q8-0-index-math.cpp)
    target_link_libraries(test-sycl-getrows-q8-0-index-math PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-sycl-getrows-q8-0-index-math PRIVATE ggml-cpu)
    endif()
    target_include_directories(test-sycl-getrows-q8-0-index-math PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-sycl-getrows-q8-0-index-math PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    target_compile_options(test-sycl-getrows-q8-0-index-math PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-getrows-q8-0-index-math PRIVATE "-fsycl")
    install(TARGETS test-sycl-getrows-q8-0-index-math RUNTIME)
    add_test(NAME test-sycl-getrows-q8-0-index-math COMMAND $<TARGET_FILE:test-sycl-getrows-q8-0-index-math>)
    set_tests_properties(test-sycl-getrows-q8-0-index-math PROPERTIES
        LABELS "sycl;getrows;gates"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()

# test-tlsf-allocator: the arena sub-allocator's bookkeeping, including the
# position-anchored placement calls the lifetime-segregated KV layout uses
# (llama.cpp-moua). tlsf-allocator.hpp is standard C++ with host-side
# metadata only, so this links nothing and touches no device. Gated on
# GGML_SYCL only because the header uses GCC/Clang builtins.
if(GGML_SYCL)
    add_executable(test-tlsf-allocator test-tlsf-allocator.cpp)
    add_test(NAME test-tlsf-allocator COMMAND $<TARGET_FILE:test-tlsf-allocator>)
    set_tests_properties(test-tlsf-allocator PROPERTIES
        LABELS "sycl;tlsf;hostonly"
        TIMEOUT 60
    )
endif()

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

# Keep the SYCL regression matrix and its CLI at the path used by fork gates.
# Build upstream's grouped suite separately until all fork cases are ported.
llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
set(LLAMA_TEST_NAME test-backend-ops-upstream)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops-upstream NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp LABEL "backend cache")

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")
# A draft that reads its target has no context before the target is loaded, so the draft announcement measures its
# memory without one (llama.cpp-wr5u). The test writes its own 16-wide DFlash GGUFs: no model file, no GPU.
llama_build_and_test(test-llama-draft-memory.cpp LABEL "model host tensor-placement")
if (GGML_SYCL)
    set_tests_properties(test-llama-draft-memory PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")

    # The same rule on the buffer types a real SYCL device binds. A no_alloc load names them and allocates no weight, but
    # it opens a card, so it carries `model`, which the ctest sweep excludes, and is run by hand, pinned to the B70. It
    # exits 77 with no SYCL device.
    llama_test(test-llama-draft-memory NAME test-llama-sycl-draft-memory LABEL model ARGS --sycl)
    set_tests_properties(test-llama-sycl-draft-memory PROPERTIES
        LABELS "model;sycl;tensor-placement;gpu-serial"
        RUN_SERIAL TRUE
        TIMEOUT 120
        SKIP_RETURN_CODE 77
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
endif()

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)

    # RESTORED (llama.cpp-0igs): 3c8f296fd:258 had this immediately above
    # test-rope, inside this same NOT GGML_BACKEND_DL guard -- it uses the
    # backend vec_dot directly, so the guard is load-bearing, not decoration.
    # Put back in its original position rather than appended somewhere
    # convenient, so the reason it is guarded stays legible.
    llama_build_and_test(test-q4-0-q8-0-vec-dot-regression.cpp)
    # NB: llama_build_and_test's LABEL is a oneValueArgs, so a ";"-joined list
    # does NOT survive it -- ARGN flattens it and every element after the first
    # falls into UNPARSED_ARGUMENTS, which this helper appends to TEST_SOURCES.
    # `LABEL "main;quant"` therefore fails configure with `Cannot find source
    # file: quant`. Only llama_test_pytest takes a multi-valued LABEL. Set
    # multi-labels through the test property instead.
    set_tests_properties(test-q4-0-q8-0-vec-dot-regression PROPERTIES LABELS "main;quant")
    # The 3c8f296fd block was a bare llama_build_and_test with no include dirs
    # and it no longer compiles: the source includes ggml-cpu/quants.h, which
    # opens with #include "ggml-common.h", and ggml/src is not on this target's
    # include path today. The test source is BYTE-IDENTICAL to 3c8f296fd, so
    # this is the include path regressing underneath an unchanged test, not the
    # test drifting -- which is exactly why a restored block has to be built
    # and not just pasted back. Same remedy as test-alloc below.
    target_include_directories(test-q4-0-q8-0-vec-dot-regression PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # llama.cpp-tjg8: ggml_vec_dot_q2_0_q8_0 against an independent oracle, plus a
    # check that on x86 AVX2 the registered kernel is not the scalar reference.
    # Same include-path remedy as above (the source includes ggml-cpu/quants.h).
    llama_build_and_test(test-q2-0-q8-0-vec-dot.cpp)
    set_tests_properties(test-q2-0-q8-0-vec-dot PROPERTIES LABELS "main;quant")
    target_include_directories(test-q2-0-q8-0-vec-dot PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# Builds tiny vision/audio models in memory and runs them through a llama_context on every device it enumerates:
# a model loader, so `model`.
llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend model"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)

    # The scheduler's chunk query and its clean failure on a refused buffer.
    # Both need ggml-backend-impl.h for the dummy backend's interface structs
    # and host-only: no device, no model.
    llama_build_and_test(test-sched-reserve-chunks.cpp)
    llama_build_and_test(test-sched-alloc-failure.cpp)
    if (GGML_CPU AND NOT GGML_BACKEND_DL)
        llama_build_and_test(test-qwen4-kpool.cpp LABEL "behavior backend" LINK ggml-cpu ggml-base)
    endif()
    # llama.cpp-pmzl: the classifier resolve_fused_ops() uses to say "placement" or "does not support it" for a fused
    # op that landed on the CPU. Fake device/buffers/tensors only: no backend, no model, no device.
    llama_build_and_test(test-llama-fused-landing.cpp)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

# -------------------------------------------------------------------------
# RESTORED COVERAGE, batch 3/N (llama.cpp-0igs): the host-only C++ tests.
#
# These five had known-good llama_build_and_test blocks in
# 3c8f296fd:tests/CMakeLists.txt (lines 196, 197, 274, 513, 516) and are the
# subset that needs NO SYCL device link -- they build and run in a plain host
# configure, so restoring them costs a normal compile rather than an ~15-minute
# ocloc link. Verified built and run before landing.
#
# Each was checked for a real failure path first, not just for compiling.
# That check is the point of this ticket and it disqualified others: this
# build is Release, CMAKE_CXX_FLAGS_RELEASE is `-O3 -DNDEBUG`, so a test whose
# only failure signal is bare assert() compiles to a program whose sole exit
# path is `return 0`. These five signal through `return failed > 0 ? 1 : 0`,
# `return 1`, or GGML_ASSERT, all of which survive NDEBUG.
#
# LABELS are new -- the originals had none, and "only main" means "nobody
# classified this", not "this is safe" (CLAUDE.md). None matches the throttled
# sweep's -LE 'residency|mem-handle|cache' denylist, so the sweep runs them.
llama_build_and_test(test-tensor-data.cpp)
set_tests_properties(test-tensor-data       PROPERTIES LABELS "main;tensor")
llama_build_and_test(test-q8-0-soa.cpp)
set_tests_properties(test-q8-0-soa          PROPERTIES LABELS "main;quant;soa")
llama_build_and_test(test-mmq-soa-q4-0.cpp)
set_tests_properties(test-mmq-soa-q4-0      PROPERTIES LABELS "main;quant;soa")

# Self-contained: builds its own temporary GGUF with mkstemps and parses it
# back, so it needs no model fixture and no network.
llama_build_and_test(test-sycl-model-shapes.cpp)
set_tests_properties(test-sycl-model-shapes PROPERTIES LABELS "main;sycl;shapes")

# ARGS and the ENVIRONMENT property are restored verbatim from 3c8f296fd:197.
# The golden files are the assertion -- without them the test has nothing to
# compare against -- and both are present in tests/golden/.
#
# llama.cpp-habh fixed the underlying gap this comment used to describe:
# llama-tensor-class.cpp, llama-kv-block.cpp, llama-pp-scheduler.cpp and
# llama-moe-profile.cpp are back in src/CMakeLists.txt's add_library(llama ...)
# list (dropped by ff333a570's upstream-merge conflict resolution on the first
# three; never added at all for the fourth). test-tensor-class now links the
# classifier from libllama like every other test, instead of separately
# compiling src/llama-tensor-class.cpp into the test binary -- keeping that
# workaround after the fix landed would risk two definitions of
# llama_tensor_classify et al. reaching the same executable.
# tests/test-src-cmake-coverage.py guards against this regressing again.
llama_build_and_test(test-tensor-class.cpp
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/golden/place2-mistral7b.txt
         ${CMAKE_CURRENT_SOURCE_DIR}/golden/place2-gpt-oss-20b.txt)
target_include_directories(test-tensor-class PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-tensor-class      PROPERTIES LABELS "main;tensor")
set_property(TEST test-tensor-class PROPERTY
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")

# The MoE profiler must stride each captured layer by its own expert count,
# which upstream made per layer (llama.cpp-n77l). Host-only: the tensors sit in
# a CPU buffer over a static array, with no registry, device or model.
llama_build_and_test(test-moe-profile-stride.cpp)
target_include_directories(test-moe-profile-stride PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-moe-profile-stride PROPERTIES LABELS "main;moe")
set_property(TEST test-moe-profile-stride PROPERTY
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")

# The one eligibility rule for a TENSOR_READ_LAZY tensor (llama.cpp-th32 T6a):
# a pure function of the lazy mode, the tensor size and mmap support. Host-only.
llama_build_and_test(test-llama-lazy-eligible.cpp)
target_include_directories(test-llama-lazy-eligible PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-llama-lazy-eligible PROPERTIES LABELS "main;lazy")
set_property(TEST test-llama-lazy-eligible PROPERTY
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")

# llama.cpp-5efe C1: the SYCL device reports mmap_support again. Pure source
# contract over get_props' caps initializer and the host_unified_known field.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mmap-support-caps-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmap-support-caps-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
endif()

# docs/design/sycl-mmap-host-tier.md §7 C4: the pinned pool's marked set and its lock order, read from the pool's and
# the cache's bodies, each clause with a planted control. Pure source gate.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-marked-set-lock-order-gate
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-marked-set-lock-order-gate.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
endif()

# docs/design/sycl-mmap-host-tier.md §7 C4 and §4.4: the host role routing site table regenerated from the tree, and
# the rest of that bullet. The clauses the notify path turns green are scored EXPECTED-RED, never skipped. Pure source
# gate; its planted controls re-parse ggml-sycl.cpp, so it takes about 40 s on an idle host.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-host-role-routing-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-role-routing-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 300)
endif()

# llama.cpp-5efe C1: llama_model_lazy_tensor_names() declares, per arch, exactly the
# tensors src/models/*.cpp creates with TENSOR_READ_LAZY. Pure source contract.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-llama-lazy-declaration-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-lazy-declaration-source.py
        LABEL "sycl;host;lazy;python;source-contract"
        TIMEOUT 120)
endif()

# llama.cpp-5efe C1: one source for the lazy-range decision. Pins in text what a
# runtime test cannot tell apart on Linux (llama_mmap::SUPPORTED is a constant
# true) and what a rebase of upstream's lazy_read would silently restore.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-llama-lazy-range-record-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-lazy-range-record-source.py
        LABEL "sycl;host;lazy;python;source-contract"
        TIMEOUT 120)
endif()

# llama.cpp-5efe C2: the raw mapping primitives (mmap, munmap, mlock, madvise) have an
# allowlist, enforced over the backend's tokenized sources, and no legacy "mmap"
# tier name survives the census. Pure source contracts.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-raw-mmap-allowlist-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-raw-mmap-allowlist-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-alloc-tier-census-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-alloc-tier-census-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-file-mapped-tier-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-file-mapped-tier-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # llama.cpp-th32 T1a: the HOST_CPU wrapper compiles everywhere and has one munmap.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-host-cpu-mapping-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-cpu-mapping-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # llama.cpp-5efe C4 (part a): a refused segmented node fails the graph; the record loop and the catch hand the
    # recorded executables over instead of destroying them in the unwind.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-seg-forward-return-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-seg-forward-return-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # llama.cpp-5efe C4 (part b): the indexer width reaches the demotion's per-layer bytes, hop by hop.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-idx-width-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-idx-width-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # llama.cpp-5efe C4 (part b): stream_dma refuses a file-mapped source at entry, and the four callers route it.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-stream-dma-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-stream-dma-refusal-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # llama.cpp-5efe C4 (part c): every writer of the host weight terms goes through the helper that tests the backing,
    # and every reader reads the meaning design 5efe section 4.4 assigns it.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-host-backing-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-host-backing-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # th32 §4.2: the plan dry run calls the planner and the sizing the stage calls, and stores nothing.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-plan-dry-run-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-plan-dry-run-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # 5efe §4.4, §7 C4: the host-readable half of the three lead-run SCRATCH return tests. Each pin holds its device
    # test's registration and planted-fault arms, what its source may and may not call, and the production code its
    # arms score: the transaction's steps and witness, the configure refusal, and the owner's end at the backend free.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-scratch-trial-return-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-scratch-trial-return-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-configure-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-configure-refusal-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-scratch-owner-end-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-scratch-owner-end-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # th32 §3.2, §4.3 step 4: the coverage pin reaches every planner path, from the thread's plan slot at both stage
    # calls through the pair overloads and the one-device delegation to the residency decision, and only the slot's
    # scope writes the slot. A dropped forward compiles (the parameter defaults to nullptr), so one mutant per forward.
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-lazy-plan-slot-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-lazy-plan-slot-source.py
        LABEL "sycl;host;python;source-contract"
        TIMEOUT 120)
    # Host-resident weights are one published fact, and the loader binds SYCL_Mapped from it (design 5efe §4.3). A
    # plain script: --self-test requires each witness mutant to be caught, so an anchor that stops matching fails
    # instead of passing vacuously.
    add_test(NAME test-sycl-mapped-loader-source
        COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mapped-loader-source.py --self-test)
    set_tests_properties(test-sycl-mapped-loader-source PROPERTIES
        LABELS "sycl;host;source-contract;python" TIMEOUT 120)
    # On a load that does not map files the loader's SYCL_Host buffer is a charged host term, owned by the model, and
    # S1-PRELOAD serves host experts from it in place; a host expert with no owner refuses the load. A plain script:
    # --self-test requires each witness mutant to be caught.
    add_test(NAME test-sycl-loader-in-place-source
        COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-loader-in-place-source.py --self-test)
    set_tests_properties(test-sycl-loader-in-place-source PROPERTIES
        LABELS "sycl;host;source-contract;python;hostonly" TIMEOUT 120)
    # docs/design/sycl-mmap-host-tier.md §7 C4: every test the C4 section names is registered exactly once, read from
    # the design's own list; with --load-log, the mapped load's DMA staging pool reads 0.0 MB. A plain script whose
    # planted controls (one registration removed, one doubled, the section gone) run on every invocation.
    add_test(NAME test-sycl-c4-coverage-source
        COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-c4-coverage-source.py)
    set_tests_properties(test-sycl-c4-coverage-source PROPERTIES
        LABELS "sycl;host;source-contract;python" TIMEOUT 120)
endif()

# The plan dry run's command line (tools/sycl-plan-dry-run): every option reaches the field the export reads, and the
# tool's header read refuses a GGUF the test writes with an unknown architecture and hands the callback a one-tensor
# inventory for a llama GGUF it writes. No backend is initialised and no device or model is touched; the binary links
# libllama, and with it the SYCL backend's library.
if (GGML_SYCL)
    llama_build_and_test(test-sycl-plan-dry-run-args.cpp)
    target_include_directories(test-sycl-plan-dry-run-args PRIVATE ${PROJECT_SOURCE_DIR}/tools/sycl-plan-dry-run)
    set_tests_properties(test-sycl-plan-dry-run-args PROPERTIES LABELS "sycl;host")
endif()

# Two co-resident loads of the 7B Mistral gate model on one card, planned for a 512-token and a 4096-token context,
# in both orders: the larger second load keeps a ONEDNN zone too small for its oneDNN Graph floor (one keep WARN, no
# refusal), the smaller second load takes the sufficient path, and every context counts on correctly. The RUNTIME
# zone (the measure's non-flash score matrix) and the SCRATCH zone (the non-flash attention scratch) grow with the
# context too; at 4096 both stay at their 512 MiB defaults, so the Graph floor is the only shortfall. It loads a
# model onto a GPU twice, so it carries `model`, the label the ctest sweep excludes, and is run by hand once per order,
# pinned to the B70. It exits 77 with no model file or no GPU device.
if (GGML_SYCL)
    llama_build(test-sycl-coresident-graph-floor.cpp)
    foreach (coresident_order small-first large-first)
        llama_test(test-sycl-coresident-graph-floor
            NAME test-sycl-coresident-graph-floor-${coresident_order}
            LABEL model
            ARGS --order ${coresident_order})
        set_tests_properties(test-sycl-coresident-graph-floor-${coresident_order} PROPERTIES
            LABELS "sycl;gpu-serial;model"
            RUN_SERIAL TRUE
            TIMEOUT 600
            SKIP_RETURN_CODE 77
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0")
    endforeach()
endif()

# The per-model lazy-range record, its pre-fill over a two-file GGUF fixture whose tables are sparse holes, the
# converter that hands a STORAGE row to the SYCL backend as a lazy table, and (test-llama-lazy-storage) the handle
# libllama keeps on an opened table, checked on fake procs so that it runs without SYCL. Host-only: no backend, device
# or model.
foreach (lazy_range_test test-llama-lazy-range-record test-llama-lazy-range-prefill test-llama-lazy-storage)
    llama_build_and_test(${lazy_range_test}.cpp)
    target_include_directories(${lazy_range_test} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_tests_properties(${lazy_range_test} PROPERTIES LABELS "sycl;host;lazy")
    set_property(TEST ${lazy_range_test} PROPERTY
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")
endforeach()

# A graph input that cannot produce its data stops its ubatch before graph_compute: the result reports it, and
# process_ubatch returns FAILED between set_inputs and graph_compute.
llama_build_and_test(test-llama-graph-input-failed.cpp)
target_include_directories(test-llama-graph-input-failed PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-llama-graph-input-failed PROPERTIES LABELS "host")
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-llama-graph-input-failed-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-graph-input-failed-source.py
        LABEL "host;python;source-contract"
        TIMEOUT 120)
endif()

# llama.cpp-5efe C3: the loader's per-tensor lock is a ranged lock, so a tensor after a lazy
# range no longer locks the range too. The fixture is a 64 MiB file under the build directory
# (not tmpfs); the test measures the page cache of the file with cachestat(2) and exits 77
# when it cannot evict or RLIMIT_MEMLOCK is too small. Host-only: no backend, no device.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-llama-mlock-ranged.cpp ARGS ${CMAKE_BINARY_DIR})
    target_include_directories(test-llama-mlock-ranged PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_tests_properties(test-llama-mlock-ranged PROPERTIES
        LABELS "host;lazy"
        RUN_SERIAL TRUE
        TIMEOUT 300)
    set_property(TEST test-llama-mlock-ranged PROPERTY
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")
endif()

# llama_mmap leaves the record's lazy ranges cold, whatever the prefetch value (docs/design/sycl-mmap-host-tier.md
# §4.6 and §7 C4): no WILLNEED over a page that holds a lazy byte, both edges advised MADV_RANDOM, and the 2 MiB-widened
# window kept off MADV_HUGEPAGE. The fixtures are anonymous files in the build directory (not tmpfs); the test measures
# the page cache of the file with cachestat(2) and exits 77 when it cannot evict, when THP is never, or when a mutant
# cannot make the band resident. Host-only: no backend, no device.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-llama-mmap-lazy-exclusion.cpp ARGS ${CMAKE_BINARY_DIR})
    target_include_directories(test-llama-mmap-lazy-exclusion PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_tests_properties(test-llama-mmap-lazy-exclusion PROPERTIES
        LABELS "host;lazy"
        RUN_SERIAL TRUE
        TIMEOUT 300)
    set_property(TEST test-llama-mmap-lazy-exclusion PROPERTY
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")
endif()

# llama_mmap keeps MADV_HUGEPAGE off the lazily read ranges (llama.cpp-n77l),
# checked through the VmFlags in /proc/self/smaps. Linux-only; exits 77 when
# THP is unavailable, and fails when no VmFlags line can be read.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-mmap-lazy-hugepage.cpp)
    target_include_directories(test-mmap-lazy-hugepage PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_tests_properties(test-mmap-lazy-hugepage PROPERTIES LABELS "main;mmap" SKIP_RETURN_CODE 77)
    set_property(TEST test-mmap-lazy-hugepage PROPERTY
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$ENV{LD_LIBRARY_PATH}")
endif()

# 178 assertions over the paged-KV block manager, block table, defragmentation
# planner and prefix cache. Two things had to be true before this could be
# registered honestly, and neither was assumed:
#
#   1. The header had to be reachable. It was not -- src/llama-kv-block.cpp was
#      absent from src/CMakeLists.txt's add_library(llama ...) list, so the
#      module compiled into nothing and "'llama-kv-block.h' file not found" was
#      the symptom, not test rot. Fixed in 1fb188c15 (llama.cpp-habh); libllama
#      now exports the llama_kv_block_manager symbols this test links against.
#
#   2. The assertions had to be able to FAIL, and then had to actually PASS.
#      Under -O3 -DNDEBUG all 178 were compiled out; the test was green with
#      every one of them forced false. tests/test-kv-block.cpp carries the
#      `#undef NDEBUG` that restores the signal, and the mutation matrix in its
#      header comment (A/B/C/D, run out-of-tree) is the evidence for both
#      halves. Registering it before that would have added a permanently-green
#      line claiming 178 assertions and carrying none.
#
# No SYCL device link, no model fixture, no network -- a plain host compile.
#
# LABELS deliberately avoid "cache" despite the prefix-caching coverage: the
# throttled full-suite sweep is -LE 'residency|mem-handle|cache', so that word
# would silently exclude this host-only test from every sweep that runs it.
llama_build_and_test(test-kv-block.cpp)
target_include_directories(test-kv-block PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-kv-block          PROPERTIES LABELS "main;kv;paged")

# DECLINED in this batch, with reasons (llama.cpp-0igs):
#
#   test-fattn-determinism.cpp (20 asserts), test-fattn-mask.cpp (19)
#       VACUOUS under this build's own flags. Measured, not inferred: compiled
#       with -O3 -DNDEBUG and then REBUILT with every assert condition forced
#       false, both still exit 0. The same all-false mutants built WITHOUT
#       -DNDEBUG abort with 134, which is the control proving the mutation is
#       real and that NDEBUG is what erases the test. Neither file carries
#       `#undef NDEBUG`. Registering them would add two permanently-green lines
#       that cannot fail. One line each (`#undef NDEBUG` after the includes)
#       makes them real; that is a tests/*.cpp change and is tracked separately.
#       Six more restorable sources were in the same state. The largest,
#       test-kv-block.cpp at 178 asserts, has since been fixed and registered
#       above (llama.cpp-4hvq) -- its assertions pass once live, which is what
#       separates it from these two. The rest are still pending.
#
#   test-sycl-model-repro.cpp
#       On a missing model it prints "SKIP:" and returns 0, not 77, so
#       registered bare it is a guaranteed green on any machine without
#       LLAMA_SYCL_TEST_MODEL set. It needs either an ENVIRONMENT pinning a
#       real model -- which makes it a GPU test, not a host one, and moves it
#       out of this batch -- or a source change to return 77 so ctest can tell
#       "skipped" from "passed".

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# Regression gate for llama.cpp-1lrh: a SYCL backend *registration* query
# (ggml_backend_reg_by_name("SYCL")) must report zero devices rather than
# abort the process when platform enumeration finds none. Forces the
# zero-device condition on every host via ONEAPI_DEVICE_SELECTOR=level_zero:99
# (an out-of-range device index -- verified empirically to resolve to "zero
# devices enumerated", not a selector parse error) so the property is
# exercised unconditionally rather than only on device-less runners. See
# test-sycl-registration-no-device.cpp for the full rationale.
if (GGML_SYCL)
    llama_build(test-sycl-registration-no-device.cpp)
    target_link_libraries(test-sycl-registration-no-device PRIVATE ggml-sycl)
    llama_test(test-sycl-registration-no-device LABEL "main")
    set_tests_properties(test-sycl-registration-no-device PROPERTIES
        LABELS "sycl;env"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:99"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endif()

# llama.cpp-qq19: divergence guard for the single owner-resolution authority
# ggml_sycl_resolve_tensor_owner() -- asserts the "resolve owner from tensor
# extra->model_id via registry, else fall back to the identity plan" block
# exists exactly once and every former inline site (and any future one) calls
# it rather than copying it. Host-only -- reads ggml-sycl.cpp as text, builds
# nothing, touches no device. Mirrors test-sycl-device-uuid-source's
# llama_test_pytest registration shape.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-resolve-tensor-owner-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-resolve-tensor-owner-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# The Q8_0 SOA scale-plane layout, one [blocks_per_row][matrix_rows] d plane per matrix
# (ggml/src/ggml-sycl/q8-scale-plane.hpp): the host producer, every index helper and the window offsets checked
# against the test's own arithmetic, with the old row-major order as a control. Pure C++ -- no SYCL, no device, no
# ggml link -- so it runs in every sweep at any parallelism. Labelled like the other host-only quant tests.
llama_build_and_test(test-sycl-q8-scale-plane-index.cpp)
target_include_directories(test-sycl-q8-scale-plane-index PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
set_tests_properties(test-sycl-q8-scale-plane-index PROPERTIES LABELS "main;sycl;quant;soa;host")

# llama.cpp-pktr, llama.cpp-2zsc: the Q8_0 dense-weight layout rule
# (ggml/src/ggml-sycl/q8-dense-layout-rule.hpp): SOA by default,
# GGML_SYCL_Q8_DENSE_LAYOUT=coalesced restores COALESCED for tile-aligned rows.
# The tile predicate is checked against an independent reference over an
# exhaustive sweep, and the three deciders' compositions against each other.
# Pure C++ -- no SYCL, no device, no ggml link -- so it runs in every sweep at
# any parallelism. Labelled like the other host-only quant tests.
llama_build_and_test(test-sycl-q8-dense-layout-rule.cpp)
target_include_directories(test-sycl-q8-dense-layout-rule PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
set_tests_properties(test-sycl-q8-dense-layout-rule PROPERTIES LABELS "main;sycl;quant;soa;host")

# llama.cpp-vtfs (option C task 1, owner ruling 2026-08-23): host CPU
# reference oracle for MXFP4 GEMMs on the two device-materialized expert
# weight layouts -- SOA (down role, ggml/src/ggml-sycl/quants.hpp:190-211)
# and XMX_TILED (gate/up role, ggml/src/ggml-sycl/moe-xmx-fused.hpp:118-153,
# inverse map at ggml/src/ggml-sycl/convert.cpp:2111-2146). Every later
# stored-layout MXFP4 kernel (tasks G4-G8) is scored against this file's
# reference_gemm() + max_rel_violations(..., 0.0258 -- the proven 2-D WOQ
# GEMM arm's hardware verdict, llama.cpp-sr83 fix cycle 2, documented at
# ggml/src/ggml-sycl/gemm.hpp, not tests/test-sycl-mxfp4-woq-gemm-bench.cpp).
# Pure C++ -- touches no device and enumerates no SYCL device (in a
# GGML_SYCL=ON build it links libggml-sycl transitively through
# llama-common, same as any other llama_build_and_test target, but never
# calls into it), so it runs in every sweep at any parallelism.
llama_build_and_test(test-sycl-mxfp4-stored-layout-gemm-oracle.cpp)
target_include_directories(test-sycl-mxfp4-stored-layout-gemm-oracle PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
set_tests_properties(test-sycl-mxfp4-stored-layout-gemm-oracle PROPERTIES LABELS "main;sycl;mxfp4;host")

# llama.cpp-nz1k: source gate -- the WoQ-Q8 arm (ONEDNN_SOA) is reachable only
# for a Q8_0 weight the resolver reports in SOA, takes the plane and its owner
# from ggml_sycl_own_soa_plane, and runs unless GGML_SYCL_ONEDNN_WOQ_Q8=0;
# GGML_SYCL_Q8_DENSE_LAYOUT defaults to SOA. Host-only, reads the sources as
# text. Same registration shape as test-sycl-resolve-tensor-owner-source.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-onednn-woq-q8-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-woq-q8-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-je3b: source gate -- "may oneDNN PP run here" has one source,
# ggml_sycl_onednn_pp_candidate. The MXFP4 direct oneDNN arms ask it (with the
# MXFP4_DIRECT route, which moves only the batch floor) instead of admitting
# themselves with M >= 2 && executable_on_device. Host-only, reads the sources
# as text. Same registration shape as test-sycl-onednn-woq-q8-source.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-onednn-pp-admission-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-pp-admission-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-pktr: source gate -- the Q8_0 dense-weight coalesced/SOA
# tile-alignment predicate must be defined exactly once
# (q8-dense-layout-rule.hpp) and every chokepoint that resolves a dense Q8_0
# weight's layout (ggml_sycl_adjust_layout_for_tensor's runtime resolution,
# both overloads of planner_default_device_layout's planning-time resolution)
# must call it rather than re-deriving the alignment arithmetic inline.
# Host-only, reads the sources as text. Same registration shape as
# test-sycl-onednn-woq-q8-source.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-q8-dense-layout-rule-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-q8-dense-layout-rule-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-76os: source gate -- the SOA-reorder type table
# (ggml/src/ggml-sycl/soa-reorder-types.hpp) is the one list of types whose
# AOS->SOA reorder exists. The five per-type fill switches (reorder_aos_to_soa_device,
# reorder_rows_to_soa, reorder_data_internal_, ggml_sycl_reorder_weight_cpu,
# ggml_sycl_reorder_expected_size) must carry exactly
# its types; the runtime clamp, reorder_tensor_to_soa, the partial-row fill and
# layout_policy::get_optimal (the planner's layout source) must read it; and a chain
# comparing against all five types is flagged. Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-soa-reorder-types-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-soa-reorder-types-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-s36q: source gate -- the legacy standard-PP MUL_MAT_ID route's
# device_weight_cpu_fallback flag (ggml-sycl.cpp) must not name a type the MoE MMVQ
# capability table advertises (it D2H-streams device-resident experts to the CPU per
# dispatch and makes the _id kernel unreachable), except the ticketed exemptions.
# Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-device-weight-cpu-fallback-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-device-weight-cpu-fallback-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-s36q: source gate -- the MUL_MAT_ID dispatch publishes AoS expert handles with its
# consumer named (a single-expert, name-unclassified src0 has no other trigger), and the
# publication decision is the host-tested predicate in moe-mmvq-tables.hpp. Host-only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-expert-publication-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-expert-publication-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-2lxw: source gate for the dense split executor's host-side trims
# (moved-only input refresh on a plan-cache hit and the staging generation it
# relies on). Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-dense-exec-host-trims-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-dense-exec-host-trims-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-dfo0 (plan task L1): source gate for the env-gated leak probe in
# ggml_backend_sycl_buffer_reset's COMPUTE early return -- probe present,
# WARN level, env-gated, zero-cost when unset. Host-only, reads the sources
# as text. Same registration shape as test-sycl-onednn-woq-q8-source.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-extra-leak-probe-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-extra-leak-probe-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# llama.cpp-5q1r (plan task S6): source gate asserting every tests/*.cpp that
# setenv()s ONEAPI_DEVICE_SELECTOR in its own main() does so through the
# shared tests/sycl-selector-fallback.hpp re-exec helper, not a no-op bare
# setenv() or an independent execv() copy -- see that file and the gate
# script's own docstring for why a plain setenv() cannot work here. Host-only,
# reads the sources as text. Same registration shape as
# test-sycl-extra-leak-probe-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-selector-fallback-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-selector-fallback-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# Pure-Python source-level companion to the GPU test
# test-sycl-profiling-queue-property.cpp (llama.cpp-yke2): checks that
# create_cache_for_device()'s call to ensure_single_device_context_queue() is
# unconditional (not gated on total_gpus > 1). Host-only, reads the sources
# as text -- same registration shape as test-sycl-extra-leak-probe-source
# above. Registered here, well after find_package(Python3) above, rather than
# next to the GPU test itself (much earlier in this file, before that
# find_package call) -- Python3_Interpreter_FOUND is unset that early, so a
# registration placed there is silently never added at all (ctest -N reports
# it as if it never existed, not merely skipped).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-profiling-queue-property-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-profiling-queue-property-source.py
        LABEL "sycl;source;host"
        TIMEOUT 30)
endif()

# GGML_SYCL_QUEUE_PROFILING (default off): the three-state knob that decides whether every queue the backend builds
# carries enable_profiling. Host-only source gate: the resolver reads the environment once and not a macro, the one
# list of diagnostics matches the readers and each diagnostic's own parse, the three property sites go through the
# predicate, and every get_profiling_info reader asks it first. Same registration shape as the sibling above; each pin
# carries a mutant inside the test. The resolver's pure parts and its three states, WARN lines included, have a C++
# test beside the other host-only SYCL tests (ggml/src/ggml-sycl/CMakeLists.txt, sycl-queue-profiling-resolver).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-queue-profiling-knob-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-queue-profiling-knob-source.py
        LABEL "sycl;source;host"
        TIMEOUT 120)
endif()

# llama.cpp-pktr: test-sycl-layout-choice.cpp is already registered, in
# ggml/src/ggml-sycl/CMakeLists.txt, as ctest `sycl-layout-choice` (note the
# ctest name differs from the executable target name). Do not register it
# here too.

# llama.cpp-ibj0: host-only gate for the pure functions behind re-planning the
# PP MoE oneDNN scratch ring for the RUNTIME n_ubatch (the loader always plans
# for its own hardcoded n_ubatch=512, src/llama-model.cpp). No SYCL device is
# touched -- every function under test is a pure function of integers, same
# reasoning as test-sycl-nonfa-attn-scratch-demand.cpp. ONE arm (no env-var
# axis: unlike that sibling, nothing here reads an environment override).
if (GGML_SYCL)
    llama_build(test-sycl-ubatch-ring-plan.cpp)
    target_include_directories(test-sycl-ubatch-ring-plan PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-sycl-ubatch-ring-plan PRIVATE ggml-sycl)
    target_compile_definitions(test-sycl-ubatch-ring-plan PRIVATE
        $<TARGET_PROPERTY:ggml-sycl,COMPILE_DEFINITIONS>)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-ubatch-ring-plan PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_include_directories(test-sycl-ubatch-ring-plan PRIVATE ${SYCL_INCLUDE_DIR})
        target_compile_options(test-sycl-ubatch-ring-plan PRIVATE "-fsycl")
        target_link_options(test-sycl-ubatch-ring-plan PRIVATE "-fsycl")
    endif()
    llama_test(test-sycl-ubatch-ring-plan)
    # ENVIRONMENT: LD_LIBRARY_PATH per every sibling SYCL gate (see the
    # nonfa-attn-scratch-demand registration's comment for why -- a SYCL test
    # binary run without it prints "SKIP: no SYCL GPU devices available" and
    # exits 0, which is NOT what happens here since this test never enumerates
    # a device, but the library link still needs it to load at all).
    set_tests_properties(test-sycl-ubatch-ring-plan PROPERTIES
        LABELS "sycl"
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()

# Inkling plan, Task 6f-7: host-only gate for the inverse of the AOS->SOA weight reorder
# (ggml/src/ggml-sycl/soa-readback.hpp), which ggml_backend_sycl_buffer_get_tensor uses to return ggml's block
# bytes for a weight stored as SOA. Pure C++ over ggml.h and the block structs: no device, no backend library.
if (GGML_SYCL)
    llama_build(test-sycl-soa-readback.cpp)
    target_include_directories(test-sycl-soa-readback PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    llama_test(test-sycl-soa-readback)
    set_tests_properties(test-sycl-soa-readback PROPERTIES
        LABELS "sycl;host"
        TIMEOUT 60)
endif()

# llama.cpp-ibj0: source gate -- ggml_backend_sycl_set_runtime_context() must
# re-plan the PP MoE oneDNN scratch ring for the runtime n_ubatch (after the
# non-FA attention scratch check, before the plan is published), refuse with
# the largest-fitting -ub when it cannot, and the loader must store both
# per-row fields. Host-only, reads the sources as text. Same registration
# shape as test-sycl-resolve-tensor-owner-source.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-ubatch-ring-replan-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ubatch-ring-replan-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-u1bb: source gate for how the runtime transaction grows the PP MoE
# oneDNN ring past the RUNTIME zone into the shared KV zone's post-KV headroom
# (after KV, against the one live KV capacity, charged, never spilling). The
# admission arithmetic itself is host-tested by test-pp-moe-ring-admission.
# Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-pp-moe-ring-kv-zone-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-pp-moe-ring-kv-zone-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-tsfl: source gate for nphx Task 2 -- (A) the two compute-buffer
# host-pinned fallback paths inside
# ggml_backend_sycl_buffer_type_alloc_buffer() must be GGML_LOG_WARN (not
# INFO) and counted in a per-device g_compute_buffer_host_fallbacks[]
# counter, reset on the runtime-context transaction's own successful
# (publishing) path; (B) the transaction and a new non-publishing probe,
# ggml_backend_sycl_probe_runtime_context_for_model(), share one static
# body up to (not including) the plan-publication CAS, with candidate
# refusals dropping to GGML_LOG_INFO in probe mode. Host-only, reads the
# sources as text. Same registration shape as
# test-sycl-ubatch-ring-replan-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-compute-buffer-fallback-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-compute-buffer-fallback-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-mmi1: source gate for the by-name refusal of a scheduler compute buffer no tier of the SYCL device could
# hold: the allocator's refused-request record, ggml_backend_sycl_compute_refusal_advice() and its proc registration,
# llama_context::sched_reserve() appending the text to its three refusals, and the host-pinned fallback's refusal saying
# what it is. The arithmetic is test-compute-refusal-advice (ggml/src/ggml-sycl/CMakeLists.txt). Host-only, reads the
# sources as text. Same registration shape as test-sycl-compute-buffer-fallback-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-compute-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-compute-refusal-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for a second model load that cannot size the VRAM arena zones: the rebuild refusal names who holds the
# arena (each zone's live bytes, the queued frees the zones still count, the device's releases that could not complete
# and wait for a retry (a refused arena lease is the usual cause), the retired entries and evictions in flight) and the
# RUNTIME requirement line names every term it sums. Host-only, reads the sources as text. Same registration shape as
# test-sycl-compute-refusal-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-arena-zone-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-arena-zone-refusal-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the zone counters that refusal sums: every VRAM arena zone counts its own bytes. zone_alloc() and
# zone_free() write a counter only through zone-used-count.hpp (the allocator's delta for that one operation), and a
# free lowers the zone its exact-allocation record names, so a WEIGHT free on an allocator KV shares never writes KV's
# counter. Host-only, reads the sources as text; test-zone-sizing Case 34 checks the helper's arithmetic. Same
# registration shape as test-sycl-arena-zone-refusal-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-zone-own-bytes-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-zone-own-bytes-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the two raw-allocation gates: unified_alloc()'s one raw device exit and the device-pool chunk sites
# compare a raw request with the device's physical bytes (the device total less the arena reservation, the raw rows
# held outside it and the bytes outside this process's accounting at the first cache), never a zone counter; with an
# arena active a refusal evicts nothing, and it names every term. Host-only, reads the sources as text; test-zone-sizing
# Case 35 checks the figure's arithmetic. Same registration shape as test-sycl-zone-own-bytes-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-raw-gate-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-raw-gate-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the landing report of a backend buffer: the buffer's metadata records the zone its allocation handle
# landed in (one writer, through the function the [SCRATCH-STATS] line reads), and the [SYCL-REPORT] landing line prints
# the caller's literal as route= and that zone as zone=, so a request that asked for the RUNTIME zone and left the arena
# reads as raw. Host-only, reads the source as text. Same registration shape as test-sycl-raw-gate-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-buffer-landing-zone-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-buffer-landing-zone-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for who holds a VRAM arena that a second load cannot rebuild: every chunk lease a mem_handle takes is
# counted by the site that took it (one relaxed add each way, no lock) and released against the same site; the rebuild
# refusal prints those counts and lists the live allocations of every zone with live bytes; a cache scratch buffer
# blocks the rebuild only when the arena owns its pointer. Host-only, reads the sources as text; test-zone-sizing
# Case 36 checks the rebuild decision. Same registration shape as test-sycl-raw-gate-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-arena-rebuild-holders-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-arena-rebuild-holders-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the tiered KV buffer owning the tensor extras its init_tensor makes for its own K and V tensors:
# both base-tensor branches record the extra they make in the buffer's list, and the free releases that list before
# the vmem pool and the layer owners go. Host-only, reads the sources as text; the device case is the extra-release
# case of test-sycl-kv-view-extra-reuse. Same registration shape as the gate above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-owned-extras-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-owned-extras-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for keeping the zones when a rebuild something live blocks lacks only the oneDNN Graph floor, and for a
# failed load's put-back of the zone plan; the pin's docstring lists every check. Host-only, reads the sources as text.
# Same registration shape as the gate above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-onednn-zone-keep-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-onednn-zone-keep-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for a placement plan that is tried and discarded: it publishes nothing. One helper snapshots and restores
# every term the planner publishes while it plans; the load stage snapshots before the plan with the room and its
# fallback restores before it sizes the zones; the plan dry run restores through the same helper; the RUNTIME
# requirement is the pure zone_runtime_requirement, which test-zone-sizing Case 37 checks. Host-only, reads the sources
# as text. Same registration shape as test-sycl-raw-gate-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-discarded-plan-terms-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-discarded-plan-terms-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for a model load whose plan the arena's zones cannot hold: it is refused, never aborted. No GGML_ABORT on
# the load's plan path; both zone ensures log the refusal line (each zone's need and have) and return false; each
# planner entry reports the refusal and the stage returns GGML_SYCL_LIFECYCLE_PLAN_REJECTED; a failed load puts back
# the device-wide terms it published. test-zone-sizing Case 38 checks the line's text. Host-only, reads the sources as
# text. Same registration shape as test-sycl-raw-gate-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-load-zone-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-load-zone-refusal-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the release of the last model: the model release hook and a failed load's abort each end in the one
# step, which with no model live has the cache of each device the scheduler sees give back what it sized for a model
# (the ring, the oneDNN pair, the arena) in a fixed order, names what holds on and reserves
# nothing, then puts the device's published terms back to their start through the one list; the next load's start
# reserves the early arena again and refuses the load by name when it cannot. Host-only, reads the sources as text.
# Same registration shape as test-sycl-load-zone-refusal-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-last-release-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-last-release-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for naming the code that holds each VRAM arena chunk lease: every take records its own return address in
# its tag (a copy its copier's), GGML_SYCL_LEASE_HOLDERS is read once out of line, the counts by holder move only behind
# the cache's copy of that flag, and the holders report prints at its caller's level. Host-only, reads the sources as
# text. Same registration shape as test-sycl-last-release-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-chunk-lease-holder-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-chunk-lease-holder-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the failed pinned staging attempt's [STAGE-TRACE] line: alloc_pinned_stage_handle prints it only
# through stage_alloc_failure_line_due after counting every failure, the terminal entry point and each attempt of
# mem_copy_submit pass the class of what follows their failure, a refusing caller's stage passes the non-terminal one,
# and the success line is unchanged. sycl-stage-trace-sampling checks the decision. Host-only, reads the source as
# text. Same registration shape as test-sycl-chunk-lease-holder-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-stage-trace-sampling-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-stage-trace-sampling-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the MXFP4 MoE decode reuse store's graph-local handles: the graph compute drops them on every exit
# after its start, so the last graph's copy of a tensor handle cannot hold an arena chunk lease into a model release.
# Host-only, reads the sources as text. Same registration shape as test-sycl-last-release-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mxfp4-moe-tg-reuse-lifetime-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mxfp4-moe-tg-reuse-lifetime-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the MoE inference buffers (expert pointer tables, ids staging, compact pointer list, missing flag) as
# the RUNTIME zone's planned MoE CONTROL term: the block is sized from the plan's control layout, never from the graph
# split the first compute sees, and a device with no published term for it gets none; each buffer is a device request
# in the RUNTIME zone that a miss refuses by name; the cache's last release drops the block, its only free site.
# Host-only, reads the sources as text. Same registration shape as test-sycl-last-release-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-control-tables-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-control-tables-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the SCRATCH zone's MoE batched MMVQ scratch bound: nothing waits for an op's scratch release before
# the next op allocates, so the zone is sized for every expert op's buffers at once. The planner sizes the bound at the
# context's micro-batch and publishes it, the ensure sizes the zone from it, a rebuild live allocations block keeps the
# zone and warns once, and the runtime context raises the bound and never lowers it. test-zone-sizing Case 47 checks
# the rules. Host-only, reads the sources as text. Same registration shape as test-sycl-load-zone-refusal-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-mmvq-scratch-zone-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-mmvq-scratch-zone-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the arena zones' use lines (SCRATCH, RUNTIME, ONEDNN) and for the graph start holding the SCRATCH zone
# to the figure the zone plan stored, not to a constant. The pure rules are test-zone-sizing Cases 45 and 57. Host-only,
# reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-scratch-zone-use-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-scratch-zone-use-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the load stage's two passes: every device plans and every refusal of the pass is decided before the
# stage's effects (layer streaming, host zones, the stale ring's release), so a pass refused on any device runs none of
# them, while a load refused in its late pass has run its early pass's effect, the stale ring's release; the decide
# step's zone decision may still rebuild an arena nothing holds, which the refused load's abort tears down again when
# no model is live. The decide pass releases
# the PP MoE ring only at the entry ensure, when the ring alone holds an arena that must grow; each device's effects run
# from its own snapshot under the last device's candidate check; the replaced candidates' leases outlive the effects; a
# refused arena teardown reserves nothing. Host-only, reads the sources as text. Same registration shape as
# test-sycl-load-zone-refusal-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-load-stage-effect-pass-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-load-stage-effect-pass-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for a refused VRAM arena teardown: a refusal before the teardown freed any chunk puts the arena back as it
# was (each group's state, each zone's generation, the retired authority reopened, under every group lock), and a
# refusal after it freed a chunk restores nothing and leaves its cause recorded until a teardown completes: FREE_FAILED
# or LEASES_OUTSTANDING_AFTER_FREE, the two causes read as closed. Host-only, reads the sources as text. Same
# registration shape as test-sycl-load-stage-effect-pass-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-arena-destroy-restore-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-arena-destroy-restore-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Jinja fallback for a model whose chat template the built-in matcher does not know (Gemma 4 failed after the load with
# "try using --jinja"): upstream turns the jinja engine off for llama-completion and llama-mtmd-cli.
# test-chat-need-jinja checks common_chat_templates_need_jinja() itself. It loads no model, so it keeps the default
# label, and it sits outside any Python or SYCL guard so every build with tests registers it.
llama_build_and_test(test-chat-need-jinja.cpp)

# Source gate for the same fallback: it pins common_chat_templates_need_jinja() and the one place each of
# llama-completion and llama-mtmd-cli decides the engine. Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-completion-jinja-fallback-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-completion-jinja-fallback-source.py
        LABEL "python;source-assert;mutation"
        TIMEOUT 120)
endif()

# llama.cpp-ii25: source gate for the runtime allocation registry's containment index: g_runtime_alloc_registry is
# mutated only through the helpers that keep the index in step, a row's geometry is never rewritten, neither object
# leaves unified-cache.cpp, and unified_lookup_runtime_allocation() queries the index instead of scanning. The index
# logic itself is test-address-range-index; the registry wiring is test-sycl-runtime-registry-containment (both in
# ggml/src/ggml-sycl/CMakeLists.txt). Host-only, reads the sources as text.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-runtime-registry-index-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-runtime-registry-index-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# Source gate for the exit order of the per-device unified caches and for the cache lock taken once per lookup; the
# order argument is in the script's docstring and at the unified_cache constructor. Host-only, reads the sources as
# text; each check is proven against its mutant.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-device-caches-exit-order-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-device-caches-exit-order-source.py
        LABEL "sycl;python;source-assert;mutation;hostonly"
        TIMEOUT 120)
endif()

# Source gate for tests that skip themselves without GGML_USE_SYCL: every target compiling one receives the define,
# the skip exits 77, and every registration of it reads 77 as a skip. A target that missed the define compiled only
# its skip stub, and a stub that returned 0 read as a pass. Host-only, reads CMake and source text; each check is
# proven against its mutant.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-guarded-tests-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-guarded-tests-source.py
        LABEL "sycl;python;source-assert;mutation;hostonly"
        TIMEOUT 120)
endif()

# llama.cpp-rriv: source gate for the clean zone settle: host_zone_settle() / zone_settle() answer "is anything live in
# this zone" from a per-host-zone row counter and the registry index's first-base-in-span query instead of walking every
# registry row (37.3% + 20.0% of Qwen3.8 decode CPU), enumerate rows only to explain a refusal, and the counters are
# written only by the registry mutation helpers. Host-only, reads the sources as text. The counters against a full scan
# are test-sycl-runtime-registry-containment (ggml/src/ggml-sycl/CMakeLists.txt).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-runtime-registry-settle-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-runtime-registry-settle-source.py
        LABEL "sycl;python;source-assert;mutation"
        TIMEOUT 120)
endif()

# llama.cpp-xojq: source gate for nphx Task 4b -- the SYCL auto micro-batch
# selection trial (llama_context::sycl_select_auto_ubatch()) and its one
# call site in the llama_context constructor. Pins the four-condition gate
# (n_ubatch_auto, a SYCL backend, GGML_SYCL_AUTO_UBATCH, causal_attn), the
# {512, 1024, 2048, 4096} ladder and its n_batch/n_ctx/MoE-ceiling caps, the
# per-candidate probe (BUSY backoff, STALE_IDENTITY, would_demote_kv),
# publish-before-reserve ordering, the host-fallback query consulted after
# reserve, the settle step, the stop-reason strings (including "cached"
# for a tuning-cache hit, see below, and "compute buffers did not fit" for a
# candidate whose compute-buffer reserve throws), and exactly one [SYCL-PLAN]
# auto n_ubatch= WARN. Host-only, reads the sources as text. Same
# registration shape as test-sycl-compute-buffer-fallback-source above.
#
# llama.cpp-7n6n (nphx Task 5, wired into the same trial): the persisted
# auto n_ubatch cache -- tried BEFORE the ladder (a clean hit sets the new
# "cached" stop reason and skips every rung); a store that follows any
# ladder run, never a hit; GGML_SYCL_TUNING_CACHE=0 disabling both. This
# file's own tests cover the ordering and the new stop reason; the on-disk
# format (tuning-cache-io.hpp's UbatchCacheKey/UbatchCacheEntry) is covered
# by test-tuning-cache-io below instead, since that part is pure host I/O
# with no SYCL device involved either way.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-auto-ubatch-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-auto-ubatch-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-context-sizing-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-context-sizing-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# A skipped MTP block's NVFP4 ".scale"/".input_scale" tensors are skipped with its weights, or the load's tensor
# count comes up short. Pure source contract on src/llama-model.cpp; no model and no device.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-llama-nvfp4-mtp-sidecar-skip-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-nvfp4-mtp-sidecar-skip-source.py
        LABEL "python;source-assert"
        TIMEOUT 120)
endif()

if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fatal-exit-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fatal-exit-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# With GGML_SYCL_MOE_MULTI_GPU=1 and no peer path between the cards, the load stage refuses a plan that puts experts
# on a second card, at both of its refusal sites, before the lazy-plan refusal, with the plan-rejected return and an
# ERROR line naming the remedy. Source-only; the predicate and the peer-path read run in
# test-sycl-measure-plan-override.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-cross-card-expert-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cross-card-expert-refusal-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# The batched MoE prompt executor lays its activation and output scratch out per GEMM group
# (moe_pp_pack_gemm_groups), and the gather, both GEMM arms and the scatter take every offset into that scratch from
# one helper each, so they cannot disagree about where an expert's rows are. Source-only; the layout itself runs in
# test-moe-pp-pack and the executor in test-moe-pp-batched-dequant's skewed cases.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-pp-pack-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-pp-pack-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7b: the planned auto-ubatch ladder (design gate 34, partial). The
# constructor decides the trial with llama_auto_ubatch_trial_runs(), the
# trial's cap is written once by llama_auto_ubatch_cap(), and the ladder
# loop iterates only the ladder members of llama_auto_ubatch_rung_set().
# Source-only; the helpers themselves run in test-auto-ubatch-ladder below.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-planned-ladder-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-planned-ladder-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7c: the sched_reserve split (design gate 6, and the type and
# compute-print clauses of gate 37, as far as ALLOC-only code can satisfy
# them). sched_reserve_impl, the state overload of graph_reserve and
# resolve_fused_ops touch the scheduler, graph-result arenas, cparams and
# n_input_tensors only through sched_reserve_state; the status type has no
# BUSY; the compute line is printed once, in the impl.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-reserve-state-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-reserve-state-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7f: the MEASURE reserve and the plan scopes (design gates 6, 19 and 25,
# as far as the llama side can satisfy them before the fixpoint acquires the
# chunk-cap copy). sched_measure_impl touches only its state, opens a MEASURE
# scope before its scheduler, plans the chunks through the pure helper; the
# ALLOC reserve opens its own scope; training aborts under a copy.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-measure-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-measure-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7f: the K-shift graphs of the measured set (design section 2.3). A memory
# reports the sub-caches whose update() allocates a K-shift graph, the one cache
# that builds it filters on can-shift/shared-cells/rope, and the MEASURE reserves
# each through graph_reserve_shift and reads its chunk layout.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kshift-measure-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kshift-measure-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7g: the tenant section of a planned reserve (design 2.2, 2.5, 3.3). The
# transaction builds it from the measured compute caps between the MEASURE and the
# publish, refuses by name when the builder does, and prints one plan line per device.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-tenant-section-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-tenant-section-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn step 4 (inert prep): source gate for the non-FA staging route and size shared by the dispatch and the
# measure visitor, and for the visitor's row (host test: test-context-nonfa-stage).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-nonfa-stage-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-nonfa-stage-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# Source gate for the batched F32 MUL_MAT route: consulted before the orchestrator, a decline falls through, one gemm
# and nothing kept, the environment from the backend's facts, gemm()'s label by batch count. Host test of the
# predicate: test-sycl-mul-mat-f32-batched-route; device test: test-sycl-mul-mat-f32-batched-device.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mul-mat-f32-batched-route-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mul-mat-f32-batched-route-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-7gno: source gate for the auto n_ubatch trial's hoisted block (the decisions the planned ladder's rung set
# depends on are made before the memory module exists; the [SYCL-PLAN] lines stay in the ladder, byte for byte).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-auto-ubatch-hoist-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-auto-ubatch-hoist-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-txho: llama-context.cpp must compile with neither GGML_USE_SYCL nor GGML_BACKEND_DL (syntax-only, no build
# directory needed), and the SYCL-only helper the shared code calls keeps a non-SYCL definition.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-llama-context-cpu-only-compile
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-context-cpu-only-compile.py
        LABEL "python;source-assert"
        TIMEOUT 300)
endif()

# llama.cpp-7gno (RED): source gate for the constructor's planned-reserve wiring (hoisted ladder block, the
# plan_caps decision and acquisition, the fixpoint before create_memory). Production-unreachable until 7gno.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fixpoint-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fixpoint-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-71hq: source gate for the residency probe's failure channel (one probe call in ask, the status read
# before the residency, the three call sites refusing, the helper refusing every status but OK).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-residency-fixpoint-status-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-residency-fixpoint-status-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7h-3: source gate for the load-time measure (the unwind order of its locals, the CPU backend last,
# the one refusal text) and the loader's single late-check call between the dev_layer sync and the mappings.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-load-measure-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-load-measure-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7f: setter classification (design gate 16, section 2.3). Every
# llama_context::set_* definition is classified as reserving, measured or none,
# and the row's contract is pinned on its body; the layer_inp_dev, nextn_dev and
# ctx_state_src setters reserve only on a change (set_warmup carried that pin until upstream removed warmup).
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-setter-classification-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-setter-classification-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7f: the fused-op resolution report (design gate 37, the report-site
# clauses). resolve_fused_ops records and never logs; one member prints the
# record through the pure emit function under !measure_only, in two call forms
# plus the unwind guard's; the printed marks are a context data member.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fused-resolution-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fused-resolution-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# zhcn C7h-2: the measure-only context prints nothing (design gate 37, the log-silence clauses): every
# log statement reachable from the constructor body, the destructor and the reserve is guarded, in a
# function every reached call site of which is guarded, or allow-listed with its reason.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-measure-log-silence-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-measure-log-silence-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 300)
endif()

# zhcn C7d: the runtime-context publish returns a status and never waits
# (design gate 22b, and the publish clauses of gate 37). No BUSY retry loop or
# sleep_for in llama-context.cpp, the shared BUSY-retry constant gone from
# src/ and tests/, the publish's BUSY arm in the form moua's L0 (E) selects.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-publish-status-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-publish-status-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-kpjw (review r7): the hold ledger's wiring -- settle release ordering, the fit-refusal exception type, the
# pinned -ub's epoch refresh, the non-FA check's ledger free, and the scoped scheduler-allocation helpers (K-shift and
# the projector included) -- with a mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-hold-ledger-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-hold-ledger-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-g6yk: the planned dense Q8_1 src1 buffer is claimed at its whole plan when the runtime-context transaction
# publishes it (after the commit, before the hold is recomputed), so it holds its planned bytes before the first graph
# instead of growing on first use; and the RUNTIME zone accounting the PP MoE ring is admitted against still counts
# both dense plans. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mmq-src1-plan-claim-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmq-src1-plan-claim-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-p6i0: the load's planned compute term is a named RUNTIME consumer. The reservation sizes it from the probe
# measure's chunks at the RUNTIME TLSF's grain and writes only the planner term; the RUNTIME zone requirement folds it
# in; the ring re-plan leaves it room; the compute buffer's landing line names it; and it is dropped where no model is
# live. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-load-compute-term-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-load-compute-term-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-45qo: the dense scratch plan's inputs (Q8_1 src1, f16 dequant, their n_ubatch, the rejected-figure
# flags) are owner terms in the planned load terms table, keyed by (slot, generation) per canonical contract 12.4:
# stored by the open load's owner, validated on the merge before they land, published by one writer from the merge of
# the accepted owners, re-planned per owner, and dropped with the owner; the device-global live-flag merge is gone.
# A mutant per claim.
# Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-dense-scratch-owner-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-dense-scratch-owner-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-cre6: the host-expert MoE result scatter scratch is the third planned RUNTIME-zone buffer, in the g6yk
# shape: a planned term published with the MoE control requirement and folded into the RUNTIME zone requirement and
# the dense fit, claimed whole at publish (after the Q8_1 claim, before the hold is recomputed), charged to the ring
# re-plan, and never allocated by the scatter itself. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-host-scatter-plan-claim-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-host-scatter-plan-claim-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-8ecj: the SYCL inventory charges KV only for the layers the KV cache holds. The per-layer KV kind comes
# from the memory a default context builds (llama_kv_layer_owners_default), so a hybrid model's recurrent layers cost
# nothing; has_kv() stays only for a memory kind the shapes do not model. A mutant per claim, the has_kv() rule among
# them. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-layer-owners-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-layer-owners-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-8ecj: the single-device planner places dense weights, then KV (each device layer's KV, then the room the
# context the model opens with needs on top of it), then routed experts, and logs what the room displaced. The room is
# for the context the caller asked for (llama_model_params::n_ctx_hint, from -c in common, or without it the model's
# default context (llama.cpp-7fmt), and from the test's context in llama-bench, padded as llama_context pads n_ctx for a
# single sequence; a non-unified multi-slot context can exceed it, and the runtime transaction re-places the
# overflow); none is held when no request reached the load (llama.cpp-ak0p). A mutant per claim, experts-first among
# them. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-before-experts-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-before-experts-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# A KV cache slot lives where the weight layer that executes it lives: libllama names each slot's layer
# (llama_model::layer_phys) in the inventory, the backend takes the map once at intake (identity kept empty, a map that
# does not fit refused at WARN), and both planners key KV by slot, so a looped model's later slots (Inkling 2 Mini's
# 24..47) go to their layer's device and are charged there. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-slot-layer-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-slot-layer-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# The window ring's room is held in the WEIGHT zone before the routed experts: the ring reserves its slots from that
# zone at every prompt, and an expert loan cannot fund a slot larger than every lendable matrix, so a room the planner
# left is what lets the ring engage at default placement. The room is the shared ring geometry over the pack the
# planner predicts, counted in vram_bytes and kept in the plan's accounting through the runtime KV re-derivation. The
# auto-ubatch fit credits the room in whole slots and probes the loan only for the slots the room leaves short. A
# mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-stream-ring-room-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-stream-ring-room-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-w013: the KV context room is cost-based (owner ruling 2026-10-10). Each device layer's room is weighed in
# the runtime's demotion order and held only when its host attention cost outweighs the routed experts it displaces;
# the three cost parameters are read once at the inventory fill site and catalogued. A mutant per claim. Text only: no
# device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-room-cost-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-room-cost-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-xod7 (plan Task 7b of llama.cpp-36j0): a prompt layer's host experts are weighed at its first MUL_MAT_ID and
# the next layer's are copied on the BCS queue and reordered on the compute queue a layer ahead, event-chained, with no
# wait added and no status query. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-stream-enqueue-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-stream-enqueue-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# The SYCL backend computes upstream's scaled matmuls (ggml_mul_mat_ext, ggml_mul_mat_id_ext) instead of declining
# them: admission, the device scale epilogue (its index arithmetic too) and its four call sites, the cross-device
# routes' pre-check, cpu_mul_mat's host epilogue, and the fusion matchers that refuse a scaled node. A mutant per
# claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mul-mat-scale-epilogue-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mul-mat-scale-epilogue-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# The short ring reserve's WEIGHT zone line is a diagnostic that cannot change the reserve: the WARN and the census it
# reads are noexcept, each body is one try whose handler allocates nothing, and the census refuses a zone outside the
# arena's table. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-stream-weight-zone-census-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-stream-weight-zone-census-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-o9uw (plan Task 8 of llama.cpp-36j0): STAGED_RING is the one route by which a staged host expert answers
# PRIMARY_DEVICE: one writer in the resolver, served only as a plain MMVQ_COMPAT kernel on the submit queue, layout from
# the stage-table entry, no persistent handle, one device barrier and no host wait. A mutant per claim. Text only: no
# device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-staged-ring-route-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-staged-ring-route-source.py
        LABEL "sycl;python;source-assert"
        # The contract takes about 100 to 140 s under the host's permanent load (60 to 100), past a 120 s limit.
        TIMEOUT 300)
endif()

# A staging allocation the card does not grant on the MoE prompt path of ggml_sycl_mul_mat_id refuses the op by name
# through ggml_sycl_fallback_error, never an abort, and the throw keeps what in-flight kernels read alive until they
# are done, as the normal exit does. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-pp-staging-refusal-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-pp-staging-refusal-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-zujy (plan Task 3 of llama.cpp-36j0): each device probes its pinned host-to-device rate once and keeps it in
# the tuning cache. Both buffers go through unified_allocate with the literal tier flags, the copy is chunked
# mem_copy_async with one wait per iteration, the WARN line and the GGML_SYCL_H2D_PROBE switch each appear once, and
# one consumer reads the rate. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-h2d-probe-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-h2d-probe-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-mwmr: the expert loan transaction (lend resident expert triplets to the prefill ring) never waits or asks an
# event's status, retires each device entry exactly and only after its copy is submitted reading the entry's own owner,
# takes the inventory mutex before the cache locks, refuses shared storage and SOA, registers the host copy typed, and
# publishes once, also when lending throws. It runs only at a graph boundary from a lock-free request that a BUSY
# refusal re-posts, never replaces an existing host entry ("host entry exists"), undoes a failed registration, and the
# CPU expert consumer orders on the host copy's ready event. The full claim list is the gate's docstring. Host-only:
# reads sources, no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-expert-loan-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-expert-loan-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# The retired-room list a revivable retire keeps a device expert's block on: the finalize alone lists, every take-back
# tests first, the list is touched only under its leaf lock with no owner dropped there, a teardown releases rooms only
# behind a drain, and a KV or WEIGHT zone miss reclaims once, past its group check and its graph gate, for its
# shortfall, behind each record's last write, with no caller's lock taken again by the release. Run WITH --self-test so
# each mutant is caught by the pin it names. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    add_test(NAME test-sycl-retired-room-list-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-retired-room-list-source.py --self-test)
    set_tests_properties(test-sycl-retired-room-list-source PROPERTIES
        LABELS "sycl;source;source-contract;hostonly;python" TIMEOUT 120)
endif()

# FlashAttention's persistent device buffers (the staged sinks, mask and rel bias operands, the auto-V2 partition
# buffers) are members of the backend context, which every tool frees before the model: no thread_local in fattn.cpp
# holds a cache allocation, every owner is a mem_handle by value, and the context's destructor releases them once, after
# it has waited for its queues and destroyed its executable graph. A thread_local holder outlived every model on a
# thread that never exits, so the last model's release found the VRAM arena held. A mutant per claim. Text only: no
# device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fattn-buffer-owner-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-buffer-owner-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# Inkling Task 30b-1 (llama.cpp-54kg): FlashAttention's src[5..8] are K/V rows and Inkling's rel bias. No SYCL
# reader takes them for a block table or sequence lengths, and one screen declines them on the D=512 and DPAS routes.
# Inkling Task 30b-2 (llama.cpp-qb76): no sequence-id name is bound to src[5..8] and the sequence-id buffer group is
# gone. Text only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fattn-src-slots-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-src-slots-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# Inkling Task 30f (llama.cpp-vuw7): Inkling's rel bias (src[6..8]) reaches only SYCL routes that add it. The supports
# check admits a rel op only through ggml_sycl_fattn_rel_routes_ready, the routes with no rel arm are closed at
# dispatch, and every launcher adds the bias or refuses a rel op first. Text only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fattn-rel-bias-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-rel-bias-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# Inkling Task 30d (llama.cpp-x9fc): every non-CPU, non-SYCL backend's supports_op declines a FLASH_ATTN_EXT that
# carries a rel bias (src[6..8]), and the meta backend refuses to head-split one. None of those backends is compiled
# here, so text is the only check. Host-only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-flash-attn-rel-bias-decline-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-flash-attn-rel-bias-decline-source.py
        LABEL "python;source-assert"
        TIMEOUT 120)
endif()

# Inkling Task 30i (llama.cpp-akc9): with flash attention, Inkling's rel bias is read inside the op
# (ggml_flash_attn_ext_set_rel_bias) and no dense per-head bias is built; without it, the dense gather stays. Text only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-inkling2-rel-switch-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-inkling2-rel-switch-source.py
        LABEL "python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-7fmt: without -c, common asks for the model's default context (LLAMA_N_CTX_HINT_DEFAULT), the load
# resolves it once (src/llama-n-ctx-hint.h) to n_ctx_train padded as llama_context pads it and holds that context's KV
# room, no backend names the sentinel, and the KV context room line says when its context is the default. A mutant per
# claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-ctx-hint-default-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-ctx-hint-default-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-n8da: the two MMID owner checks in the planner bound owners by the registry's exposed count
# (ggml_sycl_info().device_count), never the physical total_gpu_count. test-moe-mmid-workspace-plan pins the predicate;
# this pins which count the call sites pass. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-mmid-owner-exposed-count-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-mmid-owner-exposed-count-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-1sxq: the Q1_0/NVFP4 DIRECT recipe asks canonical_allocation_integration::exact_identity() whether a lease
# can be bound, the same test retain() and bind() apply, instead of testing the handle kind. A DIRECT-only test refused
# every arena-slice expert lease. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-moe-direct-recipe-identity-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-moe-direct-recipe-identity-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-8ecj: a memory that holds one layer in two KV buffers (qwen4exp's llama_memory_hybrid_idx: attention K/V
# and indexer keys) is budgeted and allocated buffer by buffer. The tiered allocator's backstop counts the buffer it is
# allocating at its own layer sizes, not the plan's per-layer KV. A mutant per claim. Text only: no device, no model.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-kv-indexer-buffer-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-kv-indexer-buffer-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# An explicit -ub whose PP MoE oneDNN scratch ring does not fit the RUNTIME zone planned for the load's own micro-batch
# is placed, not refused: the load moves routed experts to the host tier for the ring's room and the context prints one
# WARN line; only when the experts cannot give the room is it refused, with the largest -ub that fits. The caller names
# no micro-batch for -ub auto, so the trial never places. A mutant per claim. Text only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-explicit-ubatch-placement-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-explicit-ubatch-placement-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()

# llama.cpp-pyu4: executes the pure helpers in src/llama-auto-ubatch.h --
# llama_auto_ubatch_ladder_has_candidate(), the predicate behind the trial's
# early exit before its ladder loop, on the shapes where no rung lies in
# [fallback_ubatch, cap]; and llama_auto_ubatch_settle_needs_publish(), the
# settle step's republish decision, including a publish that threw after
# landing on some devices. Header-only and pure integers: no device, no
# model, no allocation, so it builds and runs in every configuration.
llama_build_and_test(test-auto-ubatch-ladder.cpp)

# The probe-verdict mutant reads a rejected plan as a lifecycle failure, which is the defect the probe-refusal
# descent case exists to catch: the walk then ends at 256 instead of settling on 128. Scored on the line only that
# defect prints, with no skip code, so a mutant that stops building or stops running is a failure. Same sources and
# link as llama_build_and_test gives the gate above.
add_executable(test-auto-ubatch-ladder-mutant-rejected-is-lifecycle test-auto-ubatch-ladder.cpp)
target_compile_definitions(test-auto-ubatch-ladder-mutant-rejected-is-lifecycle
    PRIVATE LLAMA_AUTO_UBATCH_MUTANT_REJECTED_IS_LIFECYCLE)
target_link_libraries(test-auto-ubatch-ladder-mutant-rejected-is-lifecycle PRIVATE llama-common)
add_test(NAME test-auto-ubatch-ladder-mutant-rejected-is-lifecycle
         COMMAND test-auto-ubatch-ladder-mutant-rejected-is-lifecycle)
set_tests_properties(test-auto-ubatch-ladder-mutant-rejected-is-lifecycle PROPERTIES
    LABELS "sycl;host;mutant"
    TIMEOUT 120
    PASS_REGULAR_EXPRESSION "FAIL probe-refusal descent: got 256 after 1 rung\\(s\\), aborted=1 \\(expected 128 after 2\\)")

# The constructor-walk mutant walks -ub down on any refusal of the constructor's publish, which is the defect the
# lifecycle case exists to catch: a busy or stale-identity refusal is no verdict on the rung. Scored on the line only
# that defect prints, with no skip code, as the probe-verdict mutant above.
add_executable(test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal test-auto-ubatch-ladder.cpp)
target_compile_definitions(test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal
    PRIVATE LLAMA_AUTO_UBATCH_MUTANT_CTOR_WALKS_ON_ANY_REFUSAL)
target_link_libraries(test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal PRIVATE llama-common)
add_test(NAME test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal
         COMMAND test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal)
set_tests_properties(test-auto-ubatch-ladder-mutant-ctor-walks-on-any-refusal PROPERTIES
    LABELS "sycl;host;mutant"
    TIMEOUT 120
    PASS_REGULAR_EXPRESSION "FAIL ctor walks down, lifecycle refusal, the trial runs: got 1 \\(expected 0\\)")

# zhcn C7f: executes the pure helpers in src/llama-measure-plan.h -- the graph
# set one planned reserve measures ((3 + S) * 2 * N graphs: the allocating
# reserve's own pp, tg and closing pp, then one decode graph per stream count)
# and the per-chunk slot caps from the measured chunk peaks. Header-only and
# pure integers: no device, no model, no allocation.
llama_build_and_test(test-measure-plan.cpp)

# zhcn C7f (H5r): executes the pure helpers in src/llama-fused-resolution.h --
# the fused-op resolution record, its once-per-resolution emit with per-entry
# printed marks (empty, partial, repeated, changed, A/B/B), and the unwind guard
# that reports only while an exception leaves its scope. Header-only: no device.
llama_build_and_test(test-fused-resolution-report.cpp)

# zhcn C7g-1: executes the pure helpers in src/llama-context-tenant.h -- the L4 procs'
# fail-closed readers (null and out-of-range answers), the tenant section built from the
# measured compute caps and merged with the backend's demands, the tenant key digest and
# the plan line's head. Header-only over ggml-sycl.h's wire structs: no device.
llama_build_and_test(test-context-tenant-section.cpp)

# llama.cpp-7gno (RED): the plan_caps decision and the demote-only residency fixpoint, pure host over stubs
# (src/llama-residency-fixpoint.h). No model, no device.
llama_build_and_test(test-residency-fixpoint.cpp)

# zhcn C7h-3: the load-time measure's plan-override guard (installs once, clears once on every exit, names a
# missing or refused install) and its size-0 weight stand-ins (set on the tensors that have no buffer,
# removed again, a real buffer left alone). Header-only over src/llama-load-measure.h: no device, no model.
llama_build_and_test(test-load-measure-guards.cpp)

# llama.cpp-9goq: source gate over ggml/src/ggml-sycl/CMakeLists.txt itself --
# (A) every target_link_libraries(...) naming the bare `ggml-sycl` MODULE
# target must sit under a guard that guarantees GGML_BACKEND_DL is off (the
# regression: three test targets landed without this and broke
# .devops/intel.Dockerfile's GGML_BACKEND_DL=ON configure -- CMake hard-errors
# linking a MODULE_LIBRARY into another target); (B) every add_executable()
# test target must sit under a BUILD_TESTING-mentioning guard, so
# LLAMA_BUILD_TESTS=OFF actually stops them from being added, rather than
# silently ignoring it. Host-only, reads ggml/src/ggml-sycl/CMakeLists.txt as
# text -- same registration shape as test-sycl-compute-buffer-fallback-source
# above. Registered here (not in ggml/src/ggml-sycl/CMakeLists.txt) for the
# same reason test-sycl-fattn-onednn-scale-gate is: that file is only
# add_subdirectory'd when the SYCL backend is enabled, so a test registered
# inside it would not exist in a non-SYCL configure and could not catch a
# regression in the very file it is meant to guard.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-cmake-dl-link-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-cmake-dl-link-source.py
        LABEL "sycl;python;source-assert;cmake"
        TIMEOUT 120)
endif()

# llama.cpp-n4ee: DL=OFF-reachable equivalent of tests/test-sycl-module-
# dependencies.py's POST_BUILD audit (that audit only runs under
# -DGGML_BACKEND_DL=ON, independent of BUILD_TESTING -- the ordinary
# workstation build never exercises it, which is how the TKV-13 (B2)
# attention host-dispatch regression this ticket fixes went unnoticed for two
# weeks). Tracks #ifdef/#ifndef/#else/#endif nesting for GGML_BACKEND_DL over
# ggml-sycl.cpp as pure text and fails, naming file:line, on any of that
# audit's forbidden CPU-backend symbols found outside a region the nesting
# proves is excluded from a GGML_BACKEND_DL build. The forbidden-symbol list
# is extracted from test-sycl-module-dependencies.py's own source, never a
# second copy. Host-only, no SYCL device, no DL build -- same registration
# shape as test-sycl-cmake-dl-link-source above.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-attn-host-dl-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-attn-host-dl-source.py
        LABEL "sycl;python;source-assert;dl"
        TIMEOUT 120)
endif()

# llama.cpp-9goq: configure-only smoke test that reproduces
# .devops/intel.Dockerfile's server-image build stage's exact `cmake -B build`
# flags (parsed live from the Dockerfile, never a hardcoded copy) against a
# throwaway build directory -- no build step, so this is safe at any
# parallelism and needs no GPU. The fork's GitHub Actions are disabled (memory
# fork-github-actions-disabled-manually), so nothing else exercises the
# Dockerfile's GGML_BACKEND_DL=ON + GGML_CPU_ALL_VARIANTS=ON +
# LLAMA_BUILD_TESTS=OFF combination; this is the substitute.
#
# The script itself exits 77 (SKIP) when oneAPI is not sourced and icx/icpx
# are not on PATH, matching SKIP_RETURN_CODE below -- a machine with no SYCL
# toolchain reports Skipped, not Passed or Failed.
if (NOT WIN32)
    llama_test_cmd(
        bash
        NAME test-sycl-dockerfile-configure-check
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS ${PROJECT_SOURCE_DIR}/scripts/sycl-dockerfile-configure-check.sh
    )
    # Same LABEL caveat as test-sycl-prefill-scaling above (llama_test_cmd's
    # LABEL is single-valued) -- set via set_tests_properties instead.
    set_tests_properties(test-sycl-dockerfile-configure-check PROPERTIES
        LABELS "sycl;cmake;configure"
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
endif()

# Host-only unit test for native SYCL small-m (ne01 <= 16, ne11 == 1) F32 GEMV admissibility,
# geometry stride extraction, and strided vec4/scalar dot math (ggml-sycl/f32-small-gemv.hpp).
llama_build_and_test(test-sycl-f32-small-gemv.cpp)
set_tests_properties(test-sycl-f32-small-gemv PROPERTIES LABELS "sycl;hostonly")
target_include_directories(test-sycl-f32-small-gemv PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# A tool's entry function runs under common_tool_entry (common/tool-entry.h), which turns an escaped exception into
# an error line and status 1. Pure host test: no device, no model.
llama_build_and_test(test-tool-entry.cpp)

# llama.cpp-7n6n: unit tests for tuning-cache-io.hpp (JSON I/O, atomic
# writes, XDG cache-dir resolution, and -- as of this task -- the "ubatch"
# entry kind wired for the persisted auto n_ubatch cache: UbatchCacheKey/
# UbatchCacheEntry round-trip, key equality per field, CACHE_VERSION bump
# rejecting a v1 file, and an unwritable directory failing save/load
# cleanly). Pure header + STL: no ggml/llama/SYCL dependency at all, so this
# was previously an unregistered file (zero production callers, per
# plan-research/tuning-cache.md) -- this task adds the registration.
#
# llama.cpp-7n6n: this file's NEW ubatch-cache tests
# each use their own unique per-pid /tmp directory, passed as an explicit
# argument -- but THREE PRE-EXISTING tests (cache_file_roundtrip,
# version_check, atomic_write) call the matmul-dispatch-tuning save_cache()/
# load_cache()/get_cache_file(), which go through get_cache_dir() and so
# fall back to the REAL $HOME/.cache/llama.cpp/sycl-tuning whenever
# XDG_CACHE_HOME is unset -- registering this binary at all made them reach
# that real directory for the first time (caught in review: an empty
# ~/.cache/llama.cpp/sycl-tuning/ left behind by a local pre-commit run).
# ENVIRONMENT pins BOTH variables so ctest can never repeat that: XDG_
# CACHE_HOME confines the pre-existing tests' get_cache_dir() fallback to a
# build-tree scratch directory, and GGML_SYCL_TUNING_CACHE_DIR is set
# alongside it for consistency with the runtime accessor of the same name
# (ubatch-tuning-cache.cpp) even though this binary's own tests do not
# currently read it (they pass an explicit cache_dir argument instead).
llama_build_and_test(test-tuning-cache-io.cpp)
set_tests_properties(test-tuning-cache-io PROPERTIES
    ENVIRONMENT "XDG_CACHE_HOME=${CMAKE_CURRENT_BINARY_DIR}/test-tuning-cache-io-home;GGML_SYCL_TUNING_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/test-tuning-cache-io-dir")

# The runtime witnesses (GGML_SYCL_WITNESS) enforce the L0 lock order and the
# nesting rules (unified-cache.cpp, the audit above g_replan_txn_mutex).  A test
# that links the production backend does not turn them on by itself, so every
# lifecycle, replan and plan test registered in this directory sets
# GGML_SYCL_WITNESS_CHECKS=1 too (ggml/src/ggml-sycl/CMakeLists.txt does the same
# for its own directory; get_property(TESTS) sees only the calling directory).
get_property(_witness_candidate_tests DIRECTORY PROPERTY TESTS)
foreach (_witness_test IN LISTS _witness_candidate_tests)
    if (_witness_test MATCHES "lifecycle|replan|plan")
        set_property(TEST ${_witness_test} APPEND PROPERTY ENVIRONMENT "GGML_SYCL_WITNESS_CHECKS=1")
    endif()
endforeach()
