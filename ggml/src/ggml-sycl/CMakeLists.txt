if (NOT DEFINED GGML_SYCL_TARGET)
    set(GGML_SYCL_TARGET "INTEL")
endif()

message(STATUS  "GGML_SYCL_TARGET=${GGML_SYCL_TARGET}")

check_cxx_compiler_flag("-fsycl" SUPPORTS_SYCL)

if (DEFINED ENV{ONEAPI_ROOT})
    message(STATUS "Using oneAPI Release SYCL compiler (icpx).")
elseif(SUPPORTS_SYCL)
    message(WARNING "Using open-source SYCL compiler (clang++). Didn't detect ENV {ONEAPI_ROOT}.
        If you expected the oneAPI Release compiler, please install oneAPI & source it, like:
        source /opt/intel/oneapi/setvars.sh")
else()
    message(FATAL_ERROR "C++ compiler lacks SYCL support.")
endif()
message(STATUS "SYCL found")
#todo: AOT

if (CMAKE_GENERATOR STREQUAL "Ninja" AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    # Intel's SYCL link step records transient icpx/ocloc objects in the linker
    # depfile. Those files are deleted after linking, so Ninja considers
    # libggml-sycl dirty on every build and repeats the expensive device link.
    #
    # This `set()` is directory-scoped, so it reaches only this directory's
    # targets. Every OTHER directory holding a target that links with icpx
    # needs its own copy: tools/CMakeLists.txt carries it for the tools, and
    # tests/CMakeLists.txt for the four SYCL-linking tests
    # (test-sycl-fattn-onednn-gates, test-sycl-kernel-profiler,
    # test-unified-cache-unpin-event, test-sycl-zone-reset-live-refusal).
    # For a long time only this site had it and those nine targets were
    # relinked on every build, silently. tests/test-sycl-link-depends-coverage.py
    # is the gate that keeps a fifth directory from repeating it.
    # See llama.cpp-9ubg.
    set(CMAKE_CXX_LINK_DEPENDS_USE_LINKER FALSE)
endif()

ggml_add_backend_library(ggml-sycl
                         ggml-sycl.cpp
                         kv-tier-manager.cpp
                         ../../include/ggml-sycl.h
                        )

file(GLOB   GGML_HEADERS_SYCL "*.hpp")

# Non-DL builds preserve the optimized CPU traits and full graph fallback.
# DL modules remain completely independent of ggml-cpu.
if (NOT GGML_BACKEND_DL)
    target_link_libraries(ggml-sycl PRIVATE ggml-cpu)
endif()

option(GGML_SYCL_MMQ_XMX "Enable experimental XMX MMQ kernels for SYCL backend" OFF)
option(GGML_SYCL_XMX_GEMM "Enable experimental XMX GEMM for quantized matmul (known to be slower)" OFF)
# Runtime selector is GGML_SYCL_MMQ_ESIMD=<n>. Default OFF: ocloc 26.35.39758.11 / IGC 2.41.9 segfault compiling
# these kernels (llama.cpp-xtvl); see the block that consumes the option below.
option(GGML_SYCL_MMQ_ESIMD "Build the opt-in ESIMD Q4_0 mmq kernels" OFF)
option(GGML_SYCL_DEBUG_SOA_LAYOUT "Enable SoA layout verification debug checks" OFF)
option(GGML_SYCL_QUANTIZER_DEBUG "Enable quantizer kernel debug output" OFF)
option(GGML_SYCL_ASAN_PARTIAL "Enable ASan for ggml-sycl.cpp and unified-cache.cpp only" OFF)
option(GGML_SYCL_PROFILING_DEBUG "Enable SYCL device debug info for VTune profiling" OFF)

# GGML_SYCL_XMX_GEMM and GGML_SYCL_MMQ_XMX read as two independent options but
# are not separable: the XMX GEMM dispatch sites in ggml-sycl.cpp call
# ggml_sycl_xmx_available() / ggml_sycl_xmx_supports_type(), which are declared
# in mmq_xmx.hpp -- and ggml-sycl.cpp includes that header only under
# GGML_SYCL_MMQ_XMX. Enabling just the first is a hard compile failure whose
# four undeclared-identifier errors name nothing that hints at the missing
# option, so it reads as "the XMX path is broken" rather than "the configure
# line is incomplete". Fail here instead, naming the flag. See llama.cpp-d6d6.
#
# This is a hard error rather than an implicit force-ON because a forced
# `set(... CACHE BOOL ... FORCE)` would rewrite the caller's cache behind their
# back and leave GGML_SYCL_MMQ_XMX stuck ON after GGML_SYCL_XMX_GEMM is turned
# back off. ggml-sycl.cpp carries the same condition as an #error, so a direct
# -DGGML_SYCL_XMX_GEMM that bypasses CMake still gets a named diagnostic.
if (GGML_SYCL_XMX_GEMM AND NOT GGML_SYCL_MMQ_XMX)
    message(FATAL_ERROR
        "GGML_SYCL_XMX_GEMM=ON requires GGML_SYCL_MMQ_XMX=ON.\n"
        "The XMX GEMM dispatch calls ggml_sycl_xmx_available() and "
        "ggml_sycl_xmx_supports_type(), declared in mmq_xmx.hpp, which "
        "ggml-sycl.cpp includes only under GGML_SYCL_MMQ_XMX.\n"
        "Re-run with both, e.g. -DGGML_SYCL_XMX_GEMM=ON -DGGML_SYCL_MMQ_XMX=ON")
endif()

file(GLOB   GGML_SOURCES_SYCL "*.cpp")
list(FILTER GGML_SOURCES_SYCL EXCLUDE REGEX "test_joint_matrix.*\\.cpp$")
list(FILTER GGML_SOURCES_SYCL EXCLUDE REGEX "test_tensor_parallel\\.cpp$")
# q4-prompt.cpp is the Q4_K prompt projection kernels, norm-prompt.cpp the fused norm kernel that feeds them,
# q4-int8-prompt.cpp the 8-bit FFN product (the default, GGML_SYCL_PP_FFN_INT8=0 turns it off) and q4-int4-rows.cpp
# the few-row int4 product (the default, GGML_SYCL_Q4_K_INT4_ROWS=0 turns it off): their own shared library when the AOT large-GRF
# link is available (ggml-sycl-prompt, below), else compiled into ggml-sycl there.
list(FILTER GGML_SOURCES_SYCL EXCLUDE REGEX "/(q4|norm)-prompt\\.cpp$|/q4-int8-prompt\\.cpp$|/q4-int4-rows\\.cpp$")

if (GGML_SYCL_MMQ_XMX)
    message(STATUS "Compiling with experimental GGML_SYCL_MMQ_XMX kernels.")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_MMQ_XMX)
    list(APPEND GGML_SOURCES_SYCL mmq_xmx.cpp)
    list(APPEND GGML_HEADERS_SYCL mmq_xmx.hpp)
endif()

# The opt-in ESIMD Q4_0 mmq kernels (mmq-esimd.hpp; within the ggml-sycl build only mmq.cpp includes it, and the
# one other includer, a tools/sycl-kernel-bench tier2 file, is in no target) are compiled only when this
# option is ON. ocloc 26.35.39758.11 / IGC 2.41.9 segfault on the SPIR-V image holding them, which fails the
# device link of libggml-sycl and of every test target carrying its own device image (llama.cpp-xtvl). With the
# option OFF the header compiles its stubs, mmq_esimd_available() is false, and the runtime env
# GGML_SYCL_MMQ_ESIMD=<n> (> 0) logs one warning at backend init (ggml_check_sycl) and the regular mmq kernels run.
if (GGML_SYCL_MMQ_ESIMD)
    message(STATUS "Compiling with the opt-in GGML_SYCL_MMQ_ESIMD Q4_0 kernels.")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_MMQ_ESIMD_KERNELS)
endif()

if (GGML_SYCL_DEBUG_SOA_LAYOUT)
    message(STATUS "Compiling with GGML_SYCL_DEBUG_SOA_LAYOUT enabled - will verify SoA layout at runtime.")
    add_compile_definitions(GGML_SYCL_DEBUG_SOA_LAYOUT=1)
endif()

if (GGML_SYCL_QUANTIZER_DEBUG)
    message(STATUS "Compiling with GGML_SYCL_QUANTIZER_DEBUG enabled - will print quantizer d values.")
    add_compile_definitions(GGML_SYCL_QUANTIZER_DEBUG=1)
endif()

target_sources(ggml-sycl PRIVATE ${GGML_HEADERS_SYCL} ${GGML_SOURCES_SYCL})
# Gate the ordinary module in both BUILD_TESTING=ON and OFF configurations.
# Eager loading catches unresolved private calls that a lazy load can conceal;
# the same audit also denies private fixture imports/exports.
if (GGML_BACKEND_DL)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_custom_command(TARGET ggml-sycl POST_BUILD
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-module-dependencies.py
                $<TARGET_FILE:ggml-sycl>
        COMMENT "RTLD_NOW loading and auditing ordinary SYCL module seams"
        VERBATIM)
endif()
# BUILD_TESTING must never change the ordinary backend object code. Mutable
# controls are enabled only on direct-source/private object fixtures below.
if (BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME sycl-unified-private-seams
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-unified-private-seams.py
                $<TARGET_FILE:ggml-sycl>)
    set_tests_properties(sycl-unified-private-seams PROPERTIES LABELS "sycl;source-contract;artifact;python")
    # H13: the exit counter dump is compiled into the shipped library. GGML_SYCL_PRIVATE_TESTING is
    # defined only on test targets, so a dump behind it never prints in llama-cli/-server/-bench.
    # Pure Python over source text: allocates nothing, safe at any parallelism. It also runs its
    # own mutation matrix, so a check that can no longer fail is itself a failure.
    add_test(NAME test-sycl-counter-dump-gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-counter-dump.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
    # The gate checks the whole backend once per mutant (76): about a minute of CPU on this tree. Its own TIMEOUT
    # stands above a sweep's shorter --timeout, because a loaded host stretches it.
    set_tests_properties(test-sycl-counter-dump-gate PROPERTIES LABELS "sycl;source-contract;host;python"
                                                                TIMEOUT 1200)
    # llama.cpp-moua L4: every "Proc name:" in ggml-sycl.h has an unconditional registration arm and a definition,
    # the load-compute ledger has one writer and one clearer, and the txn-end clear guard, the destructor erase
    # and the success-tail drop keep their order. Pure Python over source text, with its own mutation matrix.
    add_test(NAME test-sycl-l4-proc-registration-gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-l4-proc-registration.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
    set_tests_properties(test-sycl-l4-proc-registration-gate PROPERTIES LABELS "sycl;source-contract;host;python" TIMEOUT 600)
    # 600 s: the gate runs its whole check once per mutant against the 6 MB source.  With the L4 step 3c/3d mutants it
    # took ~300 s at load ~9 (on the lane head and on merge/combined alike) and hit the old 300 s limit; the anchored
    # function_body lookup brings that to ~97 s, and 600 s keeps a passing run inside its limit under this host's
    # permanent load (60+).
    # llama.cpp-23mk S3-3/S3-4: the three oneDNN wrappers that ask get_scratchpad_mem in dnnl-ops.hpp (softmax, eltwise,
    # binary_broadcast_row) and the five DnnlGemmWrapper consumers in gemm.hpp (with the next paths in ggml-sycl.cpp and
    # outprod.cpp) return a [[nodiscard]] bool or optional, make the `return false` decision on a declined scratchpad
    # before anything writes to or binds the output, and never throw or catch. The deleted wrappers (binary,
    # Reduction, eltwise_inplace) stay deleted. Every caller's `if` is exactly the call with a body of exactly
    # `return;`, so a decline falls through to its default path. Pure Python over source text, with its own mutants
    # (a check that can no longer fail is itself a failure). Allocates nothing.
    add_test(NAME test-sycl-dnnl-decline-consumers
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-dnnl-decline-consumers.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
    set_tests_properties(test-sycl-dnnl-decline-consumers PROPERTIES LABELS "sycl;source-contract;host;python" TIMEOUT 60)
    # llama.cpp-23mk S2: the allocation-zone contract. A tree-sitter parse of every non-test
    # ggml-sycl source; each request construction names its tier by literal, a device request names
    # its zone and forbids the spill, and raw allocator names stay inside the allowlisted functions.
    # The plain gate is its own fast test. --mutation-matrix then runs the witnesses on in-memory mutants of the
    # tree, so a check that can no longer fail is itself a failure; the matrix is sharded (--shard K/N, every
    # n-th case) so each test stays at least 3x inside its TIMEOUT under host load as cases grow. Every shard
    # re-checks the unmutated baseline. --witnesses is its own test: the coverage checks, the process-level
    # witnesses (each spawns the gate) and the check of this registration.
    # Needs tree_sitter_language_pack (`pip install tree-sitter-language-pack` in the Python3 found above):
    # a missing pack FAILS (exit 1), it never skips. Allocates nothing; safe at any parallelism.
    add_test(NAME test-sycl-alloc-zone-contract
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-alloc-zone-contract.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
    set_tests_properties(test-sycl-alloc-zone-contract PROPERTIES LABELS "sycl;host-only;ast;python" TIMEOUT 120)
    add_test(NAME test-sycl-alloc-zone-contract-w
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-alloc-zone-contract.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/../../.. --witnesses)
    set_tests_properties(test-sycl-alloc-zone-contract-w PROPERTIES LABELS "sycl;host-only;ast;mutation;python" TIMEOUT 600)
    foreach(zc_shard 0 1 2 3 4 5 6 7)
        add_test(NAME test-sycl-alloc-zone-contract-m${zc_shard}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/check-sycl-alloc-zone-contract.py
                    --root ${CMAKE_CURRENT_SOURCE_DIR}/../../.. --mutation-matrix --shard ${zc_shard}/8)
        set_tests_properties(test-sycl-alloc-zone-contract-m${zc_shard} PROPERTIES LABELS "sycl;host-only;ast;mutation;python" TIMEOUT 600)
    endforeach()
endif()

# P1 lifecycle registry tests are deliberately host-only: model-lifecycle.cpp
# contains no SYCL headers, device calls, or GPU fixture dependency.
if (BUILD_TESTING)
    # Transactional fused-submit state machine is host-only and requires no SYCL device.
    add_executable(test-sycl-moe-fused-transaction
        tests/test-moe-fused-transaction.cpp
        moe-fused-transaction.cpp)
    target_include_directories(test-sycl-moe-fused-transaction PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    find_package(Threads REQUIRED)
    target_link_libraries(test-sycl-moe-fused-transaction PRIVATE Threads::Threads)
    set_target_properties(test-sycl-moe-fused-transaction PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-moe-fused-transaction COMMAND test-sycl-moe-fused-transaction)
    set_tests_properties(sycl-moe-fused-transaction PROPERTIES LABELS "sycl;moe;host;tsan-capable")

    if (NOT GGML_BACKEND_DL)
        add_executable(test-sycl-cpu-traits-parity
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-cpu-traits-parity.cpp
            cpu-traits-support.cpp)
        target_include_directories(test-sycl-cpu-traits-parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_link_libraries(test-sycl-cpu-traits-parity PRIVATE ggml-base ggml-cpu)
        add_test(NAME sycl-cpu-traits-parity COMMAND test-sycl-cpu-traits-parity)
        set_tests_properties(sycl-cpu-traits-parity PROPERTIES LABELS "sycl;cpu;host")
    endif()

    # The fused-chain aliasing gate (llama.cpp-rb2h) is a header over ggml.h only: host-only, no SYCL device.
    add_executable(test-sycl-fusion-alias
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fusion-alias.cpp)
    target_include_directories(test-sycl-fusion-alias PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-fusion-alias PRIVATE ggml-base)
    set_target_properties(test-sycl-fusion-alias PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-fusion-alias COMMAND test-sycl-fusion-alias)
    set_tests_properties(sycl-fusion-alias PROPERTIES LABELS "sycl;fusion;host")

    # The Q4_K prompt projections' cut map and K/V leaf coverage (q4-prompt-split.hpp, llama.cpp-3m0d): a header with no
    # dependency, so host-only.
    add_executable(test-sycl-q4-prompt-split
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-q4-prompt-split.cpp)
    target_include_directories(test-sycl-q4-prompt-split PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(test-sycl-q4-prompt-split PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-q4-prompt-split COMMAND test-sycl-q4-prompt-split)
    set_tests_properties(test-sycl-q4-prompt-split PROPERTIES LABELS "sycl;fusion;host")

    # The fused post norm, residual, pre norm and half cast decision (norm-prompt-plan.hpp, llama.cpp-2anq): a header
    # with no dependency, so host-only.
    add_executable(test-sycl-norm-prompt-plan
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-norm-prompt-plan.cpp)
    target_include_directories(test-sycl-norm-prompt-plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(test-sycl-norm-prompt-plan PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-norm-prompt-plan COMMAND test-sycl-norm-prompt-plan)
    set_tests_properties(test-sycl-norm-prompt-plan PROPERTIES LABELS "sycl;fusion;host")

    # Where the 8-bit FFN product (GGML_SYCL_PP_FFN_INT8) puts its int8 activations, carved from the two dead F32
    # graph outputs of the group (q4-int8-plan.hpp, llama.cpp-s9j7): a header with no SYCL and no ggml in it.
    add_executable(test-sycl-q4-int8-plan
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-q4-int8-plan.cpp)
    target_include_directories(test-sycl-q4-int8-plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(test-sycl-q4-int8-plan PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-q4-int8-plan COMMAND test-sycl-q4-int8-plan)
    set_tests_properties(test-sycl-q4-int8-plan PROPERTIES LABELS "sycl;fusion;host")

    # The Q4_K int4 few-row route (GGML_SYCL_Q4_K_INT4_ROWS, llama.cpp-54rz): its host decisions (q4-int4-plan.hpp)
    # and the kernel's thread program (q4-int4-tile.hpp) over host operations. ggml-base only, for ggml's Q4_K decoding.
    add_executable(test-sycl-q4-int4
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-q4-int4.cpp)
    target_include_directories(test-sycl-q4-int4 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-q4-int4 PRIVATE ggml-base)
    # It checks the kernels' divisions against the host's own, which icpx's default fast float model does not round.
    target_compile_options(test-sycl-q4-int4 PRIVATE -fp-model=precise)
    set_target_properties(test-sycl-q4-int4 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-q4-int4 COMMAND test-sycl-q4-int4)
    set_tests_properties(test-sycl-q4-int4 PROPERTIES LABELS "sycl;fusion;host")

    # Which route a dense MUL_MAT takes and what it needs (dense-route.hpp, llama.cpp-17wy). Header-only; ggml-base for
    # ggml.h's types.
    add_executable(test-sycl-dense-route
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-dense-route.cpp)
    target_include_directories(test-sycl-dense-route PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-dense-route PRIVATE ggml-base)
    set_target_properties(test-sycl-dense-route PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-dense-route COMMAND test-sycl-dense-route)
    set_tests_properties(test-sycl-dense-route PROPERTIES LABELS "sycl;fusion;host" TIMEOUT 120)

    # The FILE_MAPPED tier's raw file-mapping primitives (llama.cpp-5efe C2). file-mapping.cpp includes no SYCL
    # header, so this target links it alone: no device, no model, no ggml. The test needs POSIX (mmap, /proc/self/maps),
    # so it is Linux-only; the stub the other platforms get is run by test-sycl-file-mapping-unsupported below.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-sycl-file-mapping-host
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-file-mapping-host.cpp
            file-mapping.cpp)
        target_include_directories(test-sycl-file-mapping-host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(test-sycl-file-mapping-host PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
        set_target_properties(test-sycl-file-mapping-host PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME test-sycl-file-mapping-host COMMAND test-sycl-file-mapping-host)
        set_tests_properties(test-sycl-file-mapping-host PROPERTIES LABELS "sycl;host" SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()

    # The tier on a build without it (llama.cpp-5efe C2 review M2): file-mapping.cpp and the test are compiled with
    # _WIN32 defined, so the refusing stub that Windows gets is built and run on the host. Both are portable C++.
    add_executable(test-sycl-file-mapping-unsupported
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-file-mapping-unsupported.cpp
        file-mapping.cpp)
    target_include_directories(test-sycl-file-mapping-unsupported PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-sycl-file-mapping-unsupported PRIVATE _WIN32=1)
    set_target_properties(test-sycl-file-mapping-unsupported PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-file-mapping-unsupported COMMAND test-sycl-file-mapping-unsupported)
    set_tests_properties(test-sycl-file-mapping-unsupported PROPERTIES LABELS "sycl;host" TIMEOUT 60)

    # The HOST_CPU tier's raw wrapper (llama.cpp-th32 T1): anonymous, MADV_HUGEPAGE, mlocked in full. host-cpu-mapping.cpp
    # includes no SYCL header, so this target links it alone.
    # The test needs POSIX (mmap, /proc/self/smaps, RLIMIT_MEMLOCK), so it is Linux-only; the stub the other platforms get
    # is run by test-sycl-host-cpu-unsupported below.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-sycl-host-cpu-mapping
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-host-cpu-mapping.cpp
            host-cpu-mapping.cpp)
        target_include_directories(test-sycl-host-cpu-mapping PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(test-sycl-host-cpu-mapping PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
        set_target_properties(test-sycl-host-cpu-mapping PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME test-sycl-host-cpu-mapping COMMAND test-sycl-host-cpu-mapping)
        set_tests_properties(test-sycl-host-cpu-mapping PROPERTIES LABELS "sycl;host" SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()

    # The lazy tables' IO pool registry (th32 §3.3, §11 T3): the counted lease, clone, park, DYING, the FULL reap, the
    # coverage wrapper, the helper guard and shut-down. lazy-io-pool.cpp includes no SYCL header, so this target links
    # it with the row cache its reaper inserts into (lazy-row-cache.cpp and host-cpu-mapping.cpp, both device-free) and
    # ggml-base for the abort and the log: no device, no unified cache, no SYCL module. Its abort legs
    # re-execute the binary through fork and /proc/self/exe, so it is Linux-only.
    #
    # Each MUTANTS pair is a positive control: a macro that plants one defect in lazy-io-pool.cpp, and the FAIL line the
    # test prints when it does. Each builds its own executable, test-sycl-lazy-io-pool-host-mutant-<macro suffix>, and a
    # ctest of that name which passes only when that line appears.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_lazy_io_pool_host_mutants
            LAZY_IO_POOL_MUTANT_NO_ENTRY_REAP
                "FAIL the wrapper reaps before its take and after its drop: the take snapshot [0-9]+ reaps run, want [0-9]+: the entry reap did not run before the take"
            LAZY_IO_POOL_MUTANT_NO_CLOSING_REAP
                "FAIL the wrapper reaps before its take and after its drop: after the scope: 0 live pools, 0 leases, 1 parked, want its pool reaped by its closing reap"
            LAZY_IO_POOL_MUTANT_INSTALL_ON_EMPTY_SLOT
                "FAIL a take installs only on a generation match: take A's pool shares generation [0-9]+ with the pool installed and parked during its build"
            LAZY_IO_POOL_MUTANT_GENERATION_LIVE_IGNORES_PARKED
                "FAIL the owner check's generation is live in the slot and parked, and gone after the reap: generation [0-9]+ of the parked pool reads not live")
        set(_lazy_io_pool_host_variants test-sycl-lazy-io-pool-host "" "")
        list(LENGTH _lazy_io_pool_host_mutants _n)
        math(EXPR _last "${_n} - 1")
        foreach (_i RANGE 0 ${_last} 2)
            math(EXPR _j "${_i} + 1")
            list(GET _lazy_io_pool_host_mutants ${_i} _macro)
            list(GET _lazy_io_pool_host_mutants ${_j} _regex)
            string(REGEX REPLACE "^LAZY_IO_POOL_MUTANT_" "" _suffix "${_macro}")
            string(TOLOWER "${_suffix}" _suffix)
            string(REPLACE "_" "-" _suffix "${_suffix}")
            list(APPEND _lazy_io_pool_host_variants test-sycl-lazy-io-pool-host-mutant-${_suffix} "${_macro}" "${_regex}")
        endforeach()
        list(LENGTH _lazy_io_pool_host_variants _n)
        math(EXPR _last "${_n} - 1")
        foreach (_i RANGE 0 ${_last} 3)
            math(EXPR _j "${_i} + 1")
            math(EXPR _k "${_i} + 2")
            list(GET _lazy_io_pool_host_variants ${_i} _name)
            list(GET _lazy_io_pool_host_variants ${_j} _macro)
            list(GET _lazy_io_pool_host_variants ${_k} _regex)
            add_executable(${_name}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lazy-io-pool-host.cpp
                lazy-io-pool.cpp
                lazy-row-cache.cpp
                host-cpu-mapping.cpp)
            target_include_directories(${_name} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
            target_compile_definitions(${_name} PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
            target_link_libraries(${_name} PRIVATE ggml-base Threads::Threads)
            set_target_properties(${_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
            add_test(NAME ${_name} COMMAND ${_name})
            if (_macro STREQUAL "")
                set_tests_properties(${_name} PROPERTIES LABELS "sycl;host" TIMEOUT 120)
            else()
                target_compile_definitions(${_name} PRIVATE ${_macro}=1)
                set_tests_properties(${_name} PROPERTIES
                    LABELS "sycl;host;mutant"
                    TIMEOUT 120
                    PASS_REGULAR_EXPRESSION "${_regex}")
            endif()
        endforeach()
    endif()

    # The IO engine's queue (th32 §5.2.1) and the reaper's delivery (§5.3), host-only: the queue is a data structure
    # the pool calls under its queue lock, so the order of §5.2.1 is exercised on one thread with fixture requests, no
    # worker, no ring and no device. Links lazy-io-pool.cpp with the row cache its reaper inserts into
    # (lazy-row-cache.cpp, host-cpu-mapping.cpp) and ggml-base for the log.
    #
    # Each MUTANTS pair is a positive control: a macro that plants one defect in lazy-io-pool.cpp's queue or delivery,
    # and the FAIL line the arm that kills it prints. Each builds test-sycl-lazy-io-queue-host-mutant-<macro suffix>,
    # and a ctest of that name which passes only when that line appears.
    set(_lq_key "FAIL class 0 dispatches by \\(epoch, deadline\\), rows first, equal keys in order: dispatched ")
    set(_lq_key_want ", want 106 103 102 105 104 100 101")
    set(_lq_rekey_want "0 1 2 3 4 5 6 7 8 9 99 30 31 32 33 34 20 21 22 23 24")
    set(_lq_join "FAIL a join from another context adds an entry at the joiner's key: block 97 dispatched at pick ")
    string(CONCAT _lq_re_deadline_only "${_lq_key}100 101 106 103 102 105 104${_lq_key_want}")
    string(CONCAT _lq_re_slices_first "${_lq_key}103 106 104 102 105 100 101${_lq_key_want}")
    string(CONCAT _lq_re_equal_key_lifo "${_lq_key}106 103 105 102 104 101 100${_lq_key_want}")
    string(CONCAT _lq_re_plain_epoch
        "FAIL the epoch order survives the counter's wrap: dispatched 202 200 201, want 201 202 200")
    string(CONCAT _lq_re_no_round_robin
        "FAIL the contexts take turns: context 2's reads dispatched at picks 100 101 102 103, want 1 3 5 7")
    string(CONCAT _lq_re_class_blind
        "FAIL class 1 waits for every context's class 0: dispatched 0 13 1 10 2 11 12, want 10 11 12 0 13 1 2")
    string(CONCAT _lq_re_no_promotion
        "FAIL a class-0 join promotes a lookahead read: dispatched 10 2 0 1, want 10 2 1 0")
    string(CONCAT _lq_re_no_chunking
        "FAIL a span is read in chunks of at most 512 KiB: the span was queued as 1 reads, want 4 of at most 524288 B")
    string(CONCAT _lq_re_no_dedup
        "FAIL a request for a pending block joins its read: after two requests for block 5 and one for block 6, "
        "3 reads in flight, want 2")
    string(CONCAT _lq_re_join_keeps_position
        "FAIL a same-context join takes the more urgent key and keeps its number: dispatched "
        "0 1 2 3 4 5 6 7 8 9 30 31 32 33 34 20 21 22 23 24 99, want ${_lq_rekey_want}")
    string(CONCAT _lq_re_no_second_entry "${_lq_join}100 from context 1, want pick 5 from context 2")
    string(CONCAT _lq_re_cross_context_rekey "${_lq_join}0 from context 1, want pick 5 from context 2")
    string(CONCAT _lq_re_fifo_ignored
        "FAIL the FIFO override serves reads in enqueue order: dispatched 0 200 1 201 2 202 3 203 4 5 6 7 8 9 50, "
        "want 0 1 2 3 4 5 6 7 8 9 200 201 202 203 50")
    string(CONCAT _lq_re_log_at_completion
        "FAIL the dispatch log numbers a read when a worker picks it up: the dispatch log lists blocks 2 1 0, "
        "want 0 1 2")
    string(CONCAT _lq_re_deliver_ignores_epoch
        "FAIL the reaper copies only into its own epoch's live slot: a waiter for epoch 4 wrote into the slot at "
        "epoch 5")
    string(CONCAT _lq_re_cached_waiter_unchecked
        "FAIL a cached waiter lies in one chunk, or the submit aborts: "
        "the submit of a straddling cached waiter returned instead of aborting")
    string(CONCAT _lq_re_landing_oob_silent
        "FAIL a landing outside its live slot fails the request with EINVAL and one WARN: "
        "the out-of-bounds landing left read_error 0 and 0 WARN line\\(s\\), want [0-9]+ and 1")
    string(CONCAT _lq_re_index_before_own
        "FAIL a submit that throws leaves the queue's indexes whole: a new read, allocation [0-9]+ thrown: "
        "a class queue holds an entry no read owns")
    set(_lazy_io_queue_mutants
        LAZY_IO_QUEUE_MUTANT_DEADLINE_ONLY           "${_lq_re_deadline_only}"
        LAZY_IO_QUEUE_MUTANT_SLICES_FIRST            "${_lq_re_slices_first}"
        LAZY_IO_QUEUE_MUTANT_EQUAL_KEY_LIFO          "${_lq_re_equal_key_lifo}"
        LAZY_IO_QUEUE_MUTANT_PLAIN_EPOCH_COMPARE     "${_lq_re_plain_epoch}"
        LAZY_IO_QUEUE_MUTANT_NO_ROUND_ROBIN          "${_lq_re_no_round_robin}"
        LAZY_IO_QUEUE_MUTANT_CLASS_BLIND             "${_lq_re_class_blind}"
        LAZY_IO_QUEUE_MUTANT_NO_PROMOTION            "${_lq_re_no_promotion}"
        LAZY_IO_QUEUE_MUTANT_NO_CHUNKING             "${_lq_re_no_chunking}"
        LAZY_IO_QUEUE_MUTANT_NO_DEDUP                "${_lq_re_no_dedup}"
        LAZY_IO_QUEUE_MUTANT_JOIN_KEEPS_POSITION     "${_lq_re_join_keeps_position}"
        LAZY_IO_QUEUE_MUTANT_NO_SECOND_ENTRY         "${_lq_re_no_second_entry}"
        LAZY_IO_QUEUE_MUTANT_CROSS_CONTEXT_REKEY     "${_lq_re_cross_context_rekey}"
        LAZY_IO_QUEUE_MUTANT_FIFO_IGNORED            "${_lq_re_fifo_ignored}"
        LAZY_IO_QUEUE_MUTANT_LOG_AT_COMPLETION       "${_lq_re_log_at_completion}"
        LAZY_IO_QUEUE_MUTANT_DELIVER_IGNORES_EPOCH   "${_lq_re_deliver_ignores_epoch}"
        LAZY_IO_QUEUE_MUTANT_INDEX_BEFORE_OWN        "${_lq_re_index_before_own}"
        LAZY_IO_QUEUE_MUTANT_PARTIAL_INSERT          "${_lq_re_index_before_own}"
        LAZY_IO_QUEUE_MUTANT_CACHED_WAITER_UNCHECKED "${_lq_re_cached_waiter_unchecked}"
        LAZY_IO_QUEUE_MUTANT_LANDING_OOB_SILENT      "${_lq_re_landing_oob_silent}")
    set(_lazy_io_queue_variants test-sycl-lazy-io-queue-host "" "")
    list(LENGTH _lazy_io_queue_mutants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 2)
        math(EXPR _j "${_i} + 1")
        list(GET _lazy_io_queue_mutants ${_i} _macro)
        list(GET _lazy_io_queue_mutants ${_j} _regex)
        string(REGEX REPLACE "^LAZY_IO_QUEUE_MUTANT_" "" _suffix "${_macro}")
        string(TOLOWER "${_suffix}" _suffix)
        string(REPLACE "_" "-" _suffix "${_suffix}")
        list(APPEND _lazy_io_queue_variants test-sycl-lazy-io-queue-host-mutant-${_suffix} "${_macro}" "${_regex}")
    endforeach()
    list(LENGTH _lazy_io_queue_variants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 3)
        math(EXPR _j "${_i} + 1")
        math(EXPR _k "${_i} + 2")
        list(GET _lazy_io_queue_variants ${_i} _name)
        list(GET _lazy_io_queue_variants ${_j} _macro)
        list(GET _lazy_io_queue_variants ${_k} _regex)
        add_executable(${_name}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lazy-io-queue-host.cpp
            lazy-io-pool.cpp
            lazy-row-cache.cpp
            host-cpu-mapping.cpp)
        target_include_directories(${_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_compile_definitions(${_name} PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
        target_link_libraries(${_name} PRIVATE ggml-base Threads::Threads)
        set_target_properties(${_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME ${_name} COMMAND ${_name})
        if (_macro STREQUAL "")
            set_tests_properties(${_name} PROPERTIES LABELS "sycl;host" TIMEOUT 120)
        else()
            target_compile_definitions(${_name} PRIVATE ${_macro}=1)
            set_tests_properties(${_name} PROPERTIES
                LABELS "sycl;host;mutant"
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "${_regex}")
        endif()
    endforeach()

    # The block ring's ensure and the IO engine's workers (th32 §3.3, §5.2, §5.3, §10), host-only: ensure allocates
    # through lazy_io_allocate_host, a link seam the fixture header lazy-io-host-fixture.hpp defines with a counting
    # ledger in place of lazy-table.cpp's HOST_CPU allocation, and the workers read through the PRIVATE_TESTING read
    # source, so no device, no unified cache and no SYCL module. The fixture header defines the pool's other link seam,
    # ggml_sycl_strict_enabled, as a switch only the strict arms' children turn on. Links lazy-io-pool.cpp with the row
    # cache its reaper inserts into (lazy-row-cache.cpp, host-cpu-mapping.cpp), the ubatch gather that submits to it
    # (lazy-gather.cpp, device-free too) and ggml-base for the log and the abort. The workers' reads are pread, so it is
    # Linux-only.
    #
    # Each MUTANTS pair is a positive control: a runtime mutant of the PRIVATE_TESTING selector, passed as --mutant,
    # and the FAIL line the arm that kills it prints. Each registers test-sycl-lazy-io-engine-host-mutant-<name> on the
    # one executable, which passes only when that line appears. A mutant whose arm scores a child is registered on the
    # child's return, a line only a child that ran past its mutated site prints, never on a missing abort line, which a
    # child that died early for any other reason prints too. A strict site's return line carries the count of the
    # site's WARN lines, and its registration names a count of 1, so it proves the WARN fired before the return. The
    # strict sites' mutant has one registration per site: pool-strict-abort-dropped (the throwing reap) and its aliases
    # -refused, -drop and -parked, the same selector.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_le_rules "FAIL ensure allocates the need once and refuses what the plan did not charge: ")
        string(CONCAT _le_re_no_ensuring
            "FAIL a concurrent ensure refuses at once while the reserver is held: the second ensure returned ok, "
            "want lazy-table-ring-concurrent-ensure")
        string(CONCAT _le_re_ensuring_kept_on_throw
            "FAIL a throwing allocation leaves ensuring clear for the next ensure: after the throw the pool's "
            "ensuring is still set, want it cleared by the guard")
        string(CONCAT _le_re_install_after_shut_down
            "FAIL ensure refuses after shut-down and frees the reserver's ring: the reserver that reached its install "
            "after shut-down returned ok, want lazy-table-ring-shut-down")
        string(CONCAT _le_re_no_span_check
            "${_le_rules}the ensure one block per slot short returned ok with 1 allocation\\(s\\), "
            "want lazy-table-ring-too-narrow and none")
        string(CONCAT _le_re_no_alignment_check
            "FAIL a need that is not whole blocks per slot refuses before ensure reserves: the unaligned need "
            "returned ok with 1 allocation\\(s\\), want lazy-table-ring-mismatch and none")
        string(CONCAT _le_re_shutdown_no_wait
            "FAIL shutdown cancels queued reads and waits for picked ones: shutdown returned while the picked reads "
            "were still held on their latch, want it to return only after they finish")
        string(CONCAT _le_re_worker_reap_destroys_pool
            "FAIL a worker's last drop leaves its pool's join to the next FULL reap: the worker's drop ran [0-9]+ "
            "join\\(s\\) on a pool worker and 1 self-join\\(s\\), want 0 and 0")
        set(_le_strict_returned "the strict child returned from its site after 1 line\\(s\\) '\\[HOST-PLAN-BUG\\] ")
        string(CONCAT _le_re_pool_strict_abort_dropped
            "FAIL a reap whose first step throws aborts under strict leases: ${_le_strict_returned}"
            "ring reap failed: the test seam's throw at the reap's first step': 'STRICT-CHILD returned'")
        string(CONCAT _le_re_pool_strict_abort_dropped_refused
            "FAIL a reap refused under a held lock aborts under strict leases: ${_le_strict_returned}"
            "ring reap refused: strict-child-lock held': 'STRICT-CHILD returned'")
        string(CONCAT _le_re_pool_strict_abort_dropped_drop
            "FAIL a lease dropped under a held lock aborts under strict leases: ${_le_strict_returned}"
            "ring lease dropped with strict-child-lock held': 'STRICT-CHILD returned'")
        string(CONCAT _le_re_pool_strict_abort_dropped_parked
            "FAIL a reap finding a parked pool with a lease aborts under strict leases: ${_le_strict_returned}"
            "reap found a parked pool holding 1 lease\\(s\\), want 0': 'STRICT-CHILD returned'")
        string(CONCAT _le_re_ensure_witness_dropped
            "FAIL an ensure entered holding a witnessed lock aborts naming it: "
            "the held child's ensure returned: 'ENSURE-CHILD returned ok'")
        set(_le_ticket_wait "FAIL a ticket's wait returns when its reads are delivered: ")
        set(_le_re_ticket_wait_returns_at_once "${_le_ticket_wait}the wait returned with 3 reads held")
        set(_le_re_ticket_zero_no_notify "${_le_ticket_wait}after the release the wait did not return within 5 s")
        string(CONCAT _le_re_gather_returns_unwaited
            "FAIL a gather waits for the reads it submitted: the gather returned with 3 reads held")
        string(CONCAT _le_re_gather_error_returns_unwaited
            "FAIL a gather whose submit throws still waits for the reads it queued: after a submit threw, the gather "
            "returned with a submitted read still held")
        string(CONCAT _le_re_submit_throw_unwoken
            "FAIL a submit throwing at a later chunk wakes a worker for each read it queued: after a submit threw at "
            "its second chunk, a read it queued was never picked by a worker")
        string(CONCAT _le_re_submit_waiter_unreserved
            "FAIL a gather whose submit throws still waits for the reads it queued: after a submit threw, a worker "
            "served a read no waiter was counted on")
        set(_lazy_io_engine_mutants
            no-ensuring                       "${_le_re_no_ensuring}"
            ensuring-kept-on-throw            "${_le_re_ensuring_kept_on_throw}"
            install-after-shut-down           "${_le_re_install_after_shut_down}"
            no-span-check                     "${_le_re_no_span_check}"
            no-alignment-check                "${_le_re_no_alignment_check}"
            shutdown-no-wait                  "${_le_re_shutdown_no_wait}"
            worker-reap-destroys-pool         "${_le_re_worker_reap_destroys_pool}"
            pool-strict-abort-dropped         "${_le_re_pool_strict_abort_dropped}"
            pool-strict-abort-dropped-refused "${_le_re_pool_strict_abort_dropped_refused}"
            pool-strict-abort-dropped-drop    "${_le_re_pool_strict_abort_dropped_drop}"
            pool-strict-abort-dropped-parked  "${_le_re_pool_strict_abort_dropped_parked}"
            ensure-witness-dropped            "${_le_re_ensure_witness_dropped}"
            ticket-wait-returns-at-once       "${_le_re_ticket_wait_returns_at_once}"
            ticket-zero-no-notify             "${_le_re_ticket_zero_no_notify}"
            gather-returns-unwaited           "${_le_re_gather_returns_unwaited}"
            gather-error-returns-unwaited     "${_le_re_gather_error_returns_unwaited}"
            submit-throw-unwoken              "${_le_re_submit_throw_unwoken}"
            submit-waiter-unreserved          "${_le_re_submit_waiter_unreserved}")
        add_executable(test-sycl-lazy-io-engine-host
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lazy-io-engine-host.cpp
            lazy-gather.cpp
            lazy-io-pool.cpp
            lazy-row-cache.cpp
            host-cpu-mapping.cpp)
        target_include_directories(test-sycl-lazy-io-engine-host PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_compile_definitions(test-sycl-lazy-io-engine-host PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
        target_link_libraries(test-sycl-lazy-io-engine-host PRIVATE ggml-base Threads::Threads)
        set_target_properties(test-sycl-lazy-io-engine-host PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME test-sycl-lazy-io-engine-host COMMAND test-sycl-lazy-io-engine-host)
        set_tests_properties(test-sycl-lazy-io-engine-host PROPERTIES LABELS "sycl;host" TIMEOUT 120)
        list(LENGTH _lazy_io_engine_mutants _n)
        math(EXPR _last "${_n} - 1")
        foreach (_i RANGE 0 ${_last} 2)
            math(EXPR _j "${_i} + 1")
            list(GET _lazy_io_engine_mutants ${_i} _mutant)
            list(GET _lazy_io_engine_mutants ${_j} _regex)
            add_test(NAME test-sycl-lazy-io-engine-host-mutant-${_mutant}
                COMMAND test-sycl-lazy-io-engine-host --mutant ${_mutant})
            set_tests_properties(test-sycl-lazy-io-engine-host-mutant-${_mutant} PROPERTIES
                LABELS "sycl;host;mutant"
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "${_regex}")
        endforeach()
    endif()

    # The hot-row cache of a STORAGE lazy table (th32 §6.3, §6.4, §11 T4): CLOCK replacement, shard independence, the
    # 13.3 B/slot index, the no-leases rule, the yield that frees a chunk with no wait while rows stay gatherable, the
    # counters, and the yieldable rule the planner shares. lazy-row-cache.cpp includes no SYCL header and the test hands
    # the cache fixture memory through its one seam, so this target links that translation unit and host-cpu-mapping.cpp
    # (the one sizing function the rule counts with, also device-free) with ggml-base for the log: no device, no unified
    # cache, no SYCL module.
    #
    # Each MUTANTS pair is a positive control: a macro that plants one defect in lazy-row-cache.cpp, and the FAIL line
    # the test prints when it does. Each builds its own executable, test-sycl-lazy-row-cache-mutant-<macro suffix>, and
    # a ctest of that name which passes only when that line appears.
    set(_lrc_clock "FAIL \\(2\\) CLOCK evicts by the reference bit and the hand, and the counters read back")
    set(_lrc_shard "FAIL \\(3\\) a lookup in one shard never waits on another shard's lock")
    set(_lrc_yield "FAIL \\(5\\) a yield frees a chunk with no wait while rows remain gatherable")
    string(CONCAT _lrc_re_no_reference_bit "${_lrc_clock}: inserting 14 evicted 10, want 11")
    string(CONCAT _lrc_re_one_lock
        "${_lrc_shard}: a lookup in shard [0-9]+ did not return within 3000 ms while shard [0-9]+ was held")
    string(CONCAT _lrc_re_yield_waits
        "${_lrc_yield}: the yield did not return within 3000 ms while a reader was inside a lookup")
    string(CONCAT _lrc_re_release_under_lock "${_lrc_yield}: chunk 63 was released while a shard lock was held")
    string(CONCAT _lrc_re_yield_floor "${_lrc_yield}: a yield of everything left 0 chunks, want the 16 floor chunks")
    string(CONCAT _lrc_re_yieldable_by_subtraction
        "FAIL \\(8\\) the cache and the planner count one yieldable figure: "
        "the yieldable bytes at Qwen's geometry are 583008256, want 276824064")
    set(_lazy_row_cache_mutants
        LAZY_ROW_CACHE_MUTANT_NO_REFERENCE_BIT         "${_lrc_re_no_reference_bit}"
        LAZY_ROW_CACHE_MUTANT_ONE_LOCK                 "${_lrc_re_one_lock}"
        LAZY_ROW_CACHE_MUTANT_YIELD_WAITS_FOR_READERS  "${_lrc_re_yield_waits}"
        LAZY_ROW_CACHE_MUTANT_RELEASE_UNDER_SHARD_LOCK "${_lrc_re_release_under_lock}"
        LAZY_ROW_CACHE_MUTANT_YIELD_FLOOR              "${_lrc_re_yield_floor}"
        LAZY_ROW_CACHE_MUTANT_YIELDABLE_BY_SUBTRACTION "${_lrc_re_yieldable_by_subtraction}")
    set(_lazy_row_cache_variants test-sycl-lazy-row-cache "" "")
    list(LENGTH _lazy_row_cache_mutants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 2)
        math(EXPR _j "${_i} + 1")
        list(GET _lazy_row_cache_mutants ${_i} _macro)
        list(GET _lazy_row_cache_mutants ${_j} _regex)
        string(REGEX REPLACE "^LAZY_ROW_CACHE_MUTANT_" "" _suffix "${_macro}")
        string(TOLOWER "${_suffix}" _suffix)
        string(REPLACE "_" "-" _suffix "${_suffix}")
        list(APPEND _lazy_row_cache_variants test-sycl-lazy-row-cache-mutant-${_suffix} "${_macro}" "${_regex}")
    endforeach()
    list(LENGTH _lazy_row_cache_variants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 3)
        math(EXPR _j "${_i} + 1")
        math(EXPR _k "${_i} + 2")
        list(GET _lazy_row_cache_variants ${_i} _name)
        list(GET _lazy_row_cache_variants ${_j} _macro)
        list(GET _lazy_row_cache_variants ${_k} _regex)
        add_executable(${_name}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-lazy-row-cache.cpp
            lazy-row-cache.cpp
            host-cpu-mapping.cpp)
        target_include_directories(${_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_compile_definitions(${_name} PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
        target_link_libraries(${_name} PRIVATE ggml-base Threads::Threads)
        set_target_properties(${_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME ${_name} COMMAND ${_name})
        if (_macro STREQUAL "")
            set_tests_properties(${_name} PROPERTIES LABELS "sycl;host" SKIP_RETURN_CODE 77 TIMEOUT 120)
        else()
            target_compile_definitions(${_name} PRIVATE ${_macro}=1)
            set_tests_properties(${_name} PROPERTIES
                LABELS "sycl;host;mutant"
                SKIP_RETURN_CODE 77
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "${_regex}")
        endif()
    endforeach()

    # The tier on a build without it (llama.cpp-th32 T1a): host-cpu-mapping.cpp and the test are compiled with _WIN32
    # defined, so the refusing stub Windows gets is built and run on the host. Both are portable C++.
    add_executable(test-sycl-host-cpu-unsupported
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-host-cpu-unsupported.cpp
        host-cpu-mapping.cpp)
    target_include_directories(test-sycl-host-cpu-unsupported PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-sycl-host-cpu-unsupported PRIVATE _WIN32=1)
    set_target_properties(test-sycl-host-cpu-unsupported PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-host-cpu-unsupported COMMAND test-sycl-host-cpu-unsupported)
    set_tests_properties(test-sycl-host-cpu-unsupported PROPERTIES LABELS "sycl;host" TIMEOUT 60)

    # The segment plan: a pure function of byte ranges, so this target links file-mapping.cpp alone (llama.cpp-5efe C3).
    # The planner sits outside file-mapping.cpp's POSIX guard and the test uses no POSIX header, so it builds everywhere.
    add_executable(test-sycl-file-mapping-segments
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-file-mapping-segments.cpp
        file-mapping.cpp)
    target_include_directories(test-sycl-file-mapping-segments PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(test-sycl-file-mapping-segments PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-file-mapping-segments COMMAND test-sycl-file-mapping-segments)
    set_tests_properties(test-sycl-file-mapping-segments PROPERTIES LABELS "sycl;host" TIMEOUT 60)

    # The monotone host budget and the resident working-set WARN (docs/design/sycl-mmap-host-tier.md §4.5, §7 C5).
    # host-budget.hpp is a pure header that includes nothing from SYCL, the cache or ggml, so each target compiles one
    # test file against it alone and links nothing: no device, no library, no model. Each variant is a triple: the
    # test, the macro that plants one defect in host-budget.hpp ("" for the base test), and the FAIL line the test
    # prints when it does. A mutant builds its own executable, <test>-mutant-<macro suffix>, whose ctest passes only
    # when that line appears; it has no SKIP_RETURN_CODE, so a mutant the test does not kill fails.
    set(_hb_table "FAIL \\(1\\) every row of the 4\\.5 table: ")
    set(_hb_sweep "FAIL \\(2\\) the budget never decreases as MemAvailable rises: ")
    set(_hb_override "FAIL \\(3\\) the override composes: ")
    string(CONCAT _hb_re_cliff
        "${_hb_sweep}total=32\\.0 GiB: available 8\\.00 GiB gives 4\\.00 GiB, available 8\\.06 GiB gives 0\\.06 GiB")
    string(CONCAT _hb_re_override_replaces
        "${_hb_override}an override above the formula gives 200\\.00 GiB, want the formula's 121\\.80 GiB")
    string(CONCAT _hb_re_old_reserve
        "${_hb_table}total=246\\.9 GiB available=150\\.8 GiB gives 142\\.80 GiB \\(status ok\\), want 121\\.80 GiB")
    set(_hb_re_pinned_unbounded
        "FAIL \\(6\\) a pinned size past the RAM is refused: 1 byte past a 246\\.9 GiB host's RAM is allowed")
    string(CONCAT _hb_re_warn_above_threshold
        "FAIL \\(1\\) the WARN fires only past the room: "
        "mapped_ws [0-9]+ at or below resident_room [0-9]+ printed the WARN")
    string(CONCAT _hb_re_p3_constant
        "FAIL \\(3\\) resident_room uses the budget's headroom: at total=62\\.0 GiB available=50\\.0 GiB "
        "expected_host=4\\.0 GiB mapped_ws=20\\.0 GiB the WARN fired \\(headroom=31138512896 ")
    set(_host_budget_variants
        test-sycl-host-budget           ""                                      ""
        test-sycl-host-budget           HOST_BUDGET_MUTANT_CLIFF                "${_hb_re_cliff}"
        test-sycl-host-budget           HOST_BUDGET_MUTANT_OVERRIDE_REPLACES    "${_hb_re_override_replaces}"
        test-sycl-host-budget           HOST_BUDGET_MUTANT_OLD_RESERVE          "${_hb_re_old_reserve}"
        test-sycl-host-budget           HOST_BUDGET_MUTANT_PINNED_UNBOUNDED     "${_hb_re_pinned_unbounded}"
        test-sycl-host-working-set-warn ""                                      ""
        test-sycl-host-working-set-warn HOST_BUDGET_MUTANT_WARN_ABOVE_THRESHOLD "${_hb_re_warn_above_threshold}"
        test-sycl-host-working-set-warn HOST_BUDGET_MUTANT_P3_CONSTANT          "${_hb_re_p3_constant}")
    list(LENGTH _host_budget_variants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 3)
        math(EXPR _j "${_i} + 1")
        math(EXPR _k "${_i} + 2")
        list(GET _host_budget_variants ${_i} _stem)
        list(GET _host_budget_variants ${_j} _macro)
        list(GET _host_budget_variants ${_k} _regex)
        set(_name ${_stem})
        if (NOT _macro STREQUAL "")
            string(REGEX REPLACE "^HOST_BUDGET_MUTANT_" "" _suffix "${_macro}")
            string(TOLOWER "${_suffix}" _suffix)
            string(REPLACE "_" "-" _suffix "${_suffix}")
            set(_name ${_stem}-mutant-${_suffix})
        endif()
        add_executable(${_name} ${CMAKE_CURRENT_SOURCE_DIR}/tests/${_stem}.cpp)
        set_target_properties(${_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME ${_name} COMMAND ${_name})
        if (_macro STREQUAL "")
            set_tests_properties(${_name} PROPERTIES LABELS "sycl;host" TIMEOUT 60)
        else()
            target_compile_definitions(${_name} PRIVATE ${_macro}=1)
            set_tests_properties(${_name} PROPERTIES
                LABELS "sycl;host;mutant"
                TIMEOUT 60
                PASS_REGULAR_EXPRESSION "${_regex}")
        endif()
    endforeach()

    # The residency gate: the page cache of the FILE, measured with cachestat(2), over a 64 MiB fixture under the build
    # directory (not tmpfs). It evicts per arm and exits 77 where it cannot (llama.cpp-5efe C3). Linux-only: it uses
    # cachestat, /sys/dev/block and the glibc headers for them.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-sycl-file-mapping-residency
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-file-mapping-residency.cpp
            file-mapping.cpp)
        target_include_directories(test-sycl-file-mapping-residency PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        set_target_properties(test-sycl-file-mapping-residency PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        # the fixture directory is the build directory, passed as argv[1]
        add_test(NAME test-sycl-file-mapping-residency COMMAND test-sycl-file-mapping-residency ${CMAKE_BINARY_DIR})
        set_tests_properties(test-sycl-file-mapping-residency PROPERTIES
            LABELS "sycl;host"
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            TIMEOUT 300)
    endif()

    add_executable(test-sycl-lifecycle-load-txn
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-load-txn.cpp
        model-lifecycle.cpp)
    target_include_directories(test-sycl-lifecycle-load-txn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    find_package(Threads REQUIRED)
    target_compile_definitions(test-sycl-lifecycle-load-txn PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    target_link_libraries(test-sycl-lifecycle-load-txn PRIVATE Threads::Threads ggml-base)
    set_target_properties(test-sycl-lifecycle-load-txn PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-lifecycle-load-txn COMMAND test-sycl-lifecycle-load-txn)
    add_executable(test-sycl-lifecycle-runtime-host
        tests/test-model-lifecycle-runtime.cpp
        model-lifecycle.cpp)
    target_include_directories(test-sycl-lifecycle-runtime-host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_compile_definitions(test-sycl-lifecycle-runtime-host PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    target_link_libraries(test-sycl-lifecycle-runtime-host PRIVATE Threads::Threads ggml-base)
    set_target_properties(test-sycl-lifecycle-runtime-host PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-lifecycle-runtime-host COMMAND test-sycl-lifecycle-runtime-host)
    set_tests_properties(sycl-lifecycle-runtime-host PROPERTIES LABELS "sycl;lifecycle;host;tsan-capable")
    add_executable(test-sycl-lifecycle-owner-reset
        tests/test-sycl-lifecycle-owner-reset.cpp
        execution-lifecycle.cpp
        model-lifecycle.cpp)
    target_include_directories(test-sycl-lifecycle-owner-reset PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_compile_definitions(test-sycl-lifecycle-owner-reset PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    target_link_libraries(test-sycl-lifecycle-owner-reset PRIVATE Threads::Threads ggml-base)
    set_target_properties(test-sycl-lifecycle-owner-reset PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-lifecycle-owner-reset COMMAND test-sycl-lifecycle-owner-reset)
    add_test(NAME sycl-lifecycle-h6 COMMAND test-sycl-lifecycle-owner-reset --case H6)
    add_test(NAME sycl-lifecycle-h7 COMMAND test-sycl-lifecycle-owner-reset --case H7)
    add_test(NAME sycl-lifecycle-h11 COMMAND test-sycl-lifecycle-owner-reset --case H11)
    add_test(NAME sycl-lifecycle-h13 COMMAND test-sycl-lifecycle-owner-reset --case H13)
    add_test(NAME sycl-lifecycle-m6 COMMAND test-sycl-lifecycle-owner-reset --case M6)
    add_test(NAME sycl-lifecycle-g2 COMMAND test-sycl-lifecycle-owner-reset --case G2)
    add_test(NAME sycl-lifecycle-h5 COMMAND test-sycl-lifecycle-owner-reset --case H5)
    add_test(NAME sycl-lifecycle-h14 COMMAND test-sycl-lifecycle-owner-reset
        --case teardown-repeat --case teardown-unknown-model --case teardown-stale-slot-generation
        --case teardown-unknown-context --case teardown-never-issued-session
        --case teardown-never-issued-graph-epoch --case teardown-stale-context
        --case teardown-stale-session --case teardown-stale-graph-epoch)
    set_tests_properties(sycl-lifecycle-owner-reset sycl-lifecycle-h5 sycl-lifecycle-h6 sycl-lifecycle-h7 sycl-lifecycle-h11 sycl-lifecycle-h13 sycl-lifecycle-h14 sycl-lifecycle-m6 sycl-lifecycle-g2 PROPERTIES LABELS "sycl;execution;lifecycle;host;tsan-capable")
    add_executable(test-sycl-lifecycle-event-lease
        tests/test-sycl-lifecycle-event-lease.cpp
        execution-lifecycle.cpp)
    target_include_directories(test-sycl-lifecycle-event-lease PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-sycl-lifecycle-event-lease PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    target_link_libraries(test-sycl-lifecycle-event-lease PRIVATE Threads::Threads)
    set_target_properties(test-sycl-lifecycle-event-lease PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-lifecycle-event-lease COMMAND test-sycl-lifecycle-event-lease)
    add_test(NAME sycl-lifecycle-g5a COMMAND test-sycl-lifecycle-event-lease --case G5a)
    add_test(NAME sycl-lifecycle-g6 COMMAND test-sycl-lifecycle-event-lease --case G6)
    add_test(NAME sycl-lifecycle-g6b COMMAND test-sycl-lifecycle-event-lease --case G6b)
    add_test(NAME sycl-lifecycle-g7 COMMAND test-sycl-lifecycle-event-lease --case G7)
    add_test(NAME sycl-lifecycle-h8 COMMAND test-sycl-lifecycle-event-lease --case H8)
    add_test(NAME sycl-lifecycle-h8b COMMAND test-sycl-lifecycle-event-lease --case H8b)
    add_test(NAME sycl-lifecycle-h12 COMMAND test-sycl-lifecycle-event-lease --case H12)
    add_test(NAME sycl-lifecycle-h12b COMMAND test-sycl-lifecycle-event-lease --case H12b)
    add_test(NAME sycl-lifecycle-h13b COMMAND test-sycl-lifecycle-event-lease --case H13b)
    add_test(NAME sycl-lifecycle-m7 COMMAND test-sycl-lifecycle-event-lease --case M7)
    add_test(NAME sycl-lifecycle-m7b COMMAND test-sycl-lifecycle-event-lease --case M7b)
    set_tests_properties(sycl-lifecycle-event-lease sycl-lifecycle-g5a sycl-lifecycle-g6 sycl-lifecycle-g6b sycl-lifecycle-g7 sycl-lifecycle-h8 sycl-lifecycle-h8b sycl-lifecycle-h12 sycl-lifecycle-h12b sycl-lifecycle-h13b sycl-lifecycle-m7 sycl-lifecycle-m7b PROPERTIES LABELS "sycl;execution;lifecycle;host;tsan-capable")
    add_executable(test-sycl-moe-graph-retention
        tests/test-moe-graph-retention.cpp
        moe-graph-retention.cpp
        execution-lifecycle.cpp
        model-lifecycle.cpp)
    target_include_directories(test-sycl-moe-graph-retention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-moe-graph-retention PRIVATE Threads::Threads ggml-base)
    set_target_properties(test-sycl-moe-graph-retention PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-moe-graph-retention COMMAND test-sycl-moe-graph-retention)
    set_tests_properties(sycl-moe-graph-retention PROPERTIES
        LABELS "sycl;moe;graph-epoch;host;tsan-capable")

    add_executable(test-sycl-graph-epoch-lifecycle
        tests/test-graph-epoch-lifecycle.cpp
        execution-lifecycle.cpp)
    target_include_directories(test-sycl-graph-epoch-lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-sycl-graph-epoch-lifecycle PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    target_link_libraries(test-sycl-graph-epoch-lifecycle PRIVATE Threads::Threads)
    set_target_properties(test-sycl-graph-epoch-lifecycle PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-graph-epoch-lifecycle COMMAND test-sycl-graph-epoch-lifecycle)
    set_tests_properties(sycl-graph-epoch-lifecycle PROPERTIES LABELS "sycl;execution;lifecycle;graph-epoch;host;tsan-capable")
    add_test(NAME sycl-lifecycle-placement-publication
        COMMAND test-sycl-lifecycle-load-txn --case publication-concurrency)
    set_tests_properties(sycl-lifecycle-placement-publication PROPERTIES LABELS "sycl;lifecycle;host;tsan-capable")
    # COMPILE-TIME ABI GATE, registered as a ctest entry only so that a missing
    # binary is noticed (llama.cpp-u2mz). The 18 static_asserts in the source are
    # checked by the COMPILER: `ninja test-sycl-lifecycle-public-api` is the
    # gate, and a green `ctest -R sycl-lifecycle-public-wrappers` proves only
    # that some binary exists -- possibly a stale one from an earlier build.
    #
    # It deliberately does not link ggml-sycl: under GGML_BACKEND_DL the backend
    # is a MODULE library and cannot be linked into an executable, and this
    # registration is outside the `if (NOT GGML_BACKEND_DL)` fixture. The cost is
    # that the assertions constrain declared signatures without odr-using them,
    # so they say nothing about whether the symbols link.
    add_executable(test-sycl-lifecycle-public-api
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-public-api.cpp)
    target_include_directories(test-sycl-lifecycle-public-api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    add_test(NAME sycl-lifecycle-public-wrappers COMMAND test-sycl-lifecycle-public-api)
    if (GGML_BACKEND_DL)
        add_executable(test-sycl-module-dlopen
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-module-dlopen.cpp)
        target_compile_definitions(test-sycl-module-dlopen PRIVATE
            GGML_SYCL_RUNTIME_MODULE="$<TARGET_FILE:ggml-sycl>")
        target_link_libraries(test-sycl-module-dlopen PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(test-sycl-module-dlopen ggml-sycl)
        add_test(NAME sycl-module-dlopen-now COMMAND test-sycl-module-dlopen)
        set_tests_properties(sycl-module-dlopen-now PROPERTIES LABELS "sycl;module;host")
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME sycl-module-no-cpu-dependency
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-module-dependencies.py
                    $<TARGET_FILE:ggml-sycl>)
        set_tests_properties(sycl-module-no-cpu-dependency PROPERTIES LABELS "sycl;module;host")
    endif()
    # Pure text over the loader, registry, probe and backend sources, so it needs no module and no DL build: it was
    # registered inside the GGML_BACKEND_DL guard and never ran in the default configuration.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME sycl-module-nodelete-source
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-module-nodelete-source.py)
    set_tests_properties(sycl-module-nodelete-source PROPERTIES LABELS "sycl;module;host;python")

    add_executable(test-sycl-lifecycle-runtime-wrapper
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-runtime-wrapper.cpp)
    target_include_directories(test-sycl-lifecycle-runtime-wrapper PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    if (GGML_BACKEND_DL)
        # The DL fixture is wired to the private registry carrier declared after
        # ggml-sycl's build settings are finalized below. The ordinary module
        # remains a production artifact and is independently RTLD_NOW/audited.
        target_link_libraries(test-sycl-lifecycle-runtime-wrapper PRIVATE ggml ${CMAKE_DL_LIBS})
    else()
        # The mutable lifecycle controls live only in the private full-source
        # object fixture declared below. The ordinary ggml-sycl DSO remains on
        # ggml's production dependency graph but contributes no test seams.
        target_compile_definitions(test-sycl-lifecycle-runtime-wrapper PRIVATE GGML_SYCL_PRIVATE_CARRIER=1)
        target_link_libraries(test-sycl-lifecycle-runtime-wrapper PRIVATE
            ggml-sycl-private-fixtures)
    endif()
    add_test(NAME sycl-lifecycle-runtime-wrapper COMMAND test-sycl-lifecycle-runtime-wrapper)
    # The selector is a precondition, not a courtesy: unpinned, a backend enumerates the iGPU, whose "VRAM"
    # is host RAM (CLAUDE.md, llama.cpp-403s).  level_zero:0 is the B70; the registration also supplies the
    # LD_LIBRARY_PATH a direct invocation lacks (without it the binary prints SKIP and exits 0).
    set_tests_properties(sycl-lifecycle-runtime-wrapper PROPERTIES
        RUN_SERIAL TRUE
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    add_executable(test-sycl-lifecycle-wrapper-overlap
        tests/test-lifecycle-wrapper-overlap.cpp)
    target_include_directories(test-sycl-lifecycle-wrapper-overlap PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    if (GGML_BACKEND_DL)
        # The candidate-binding failpoints this fixture drives are reachable
        # only through the private carrier's registry; the ordinary module
        # compiles none of them and its get_proc_address returns null for each.
        # GGML_SYCL_RUNTIME_MODULE is pointed at that carrier below, once its
        # build settings are finalized -- as for the runtime wrapper above.
        target_link_libraries(test-sycl-lifecycle-wrapper-overlap PRIVATE ggml ${CMAKE_DL_LIBS})
    else()
        # Unlike the runtime wrapper above, GGML_SYCL_PRIVATE_CARRIER=1 is
        # deliberately not set here: nothing in-tree reads that macro, and this
        # fixture declares its failpoint seams as plain extern "C", so it needs
        # no private-header gate to see them.
        target_link_libraries(test-sycl-lifecycle-wrapper-overlap PRIVATE ggml-sycl-private-fixtures)
    endif()
    add_test(NAME sycl-lifecycle-wrapper-overlap COMMAND test-sycl-lifecycle-wrapper-overlap)
    set_tests_properties(sycl-lifecycle-wrapper-overlap PROPERTIES RUN_SERIAL TRUE LABELS "sycl;lifecycle;host")

    # Public UUID ABI smoke test is host-only: null-device behavior needs no GPU.
    # Exercise both direct static linkage and registry lookup from a DL module.
    add_executable(test-sycl-device-uuid-api
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-device-uuid-api.cpp)
    target_include_directories(test-sycl-device-uuid-api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    if (GGML_BACKEND_DL)
        target_compile_definitions(test-sycl-device-uuid-api PRIVATE
            GGML_SYCL_RUNTIME_MODULE="$<TARGET_FILE:ggml-sycl>")
        target_link_libraries(test-sycl-device-uuid-api PRIVATE ggml ${CMAKE_DL_LIBS})
        add_dependencies(test-sycl-device-uuid-api ggml-sycl)
    else()
        # The static fixture calls registry/device APIs implemented by ggml-base
        # directly; do not rely on transitive DSO linkage from ggml-sycl.
        target_link_libraries(test-sycl-device-uuid-api PRIVATE ggml-base ggml-sycl ggml-cpu)
    endif()
    set_target_properties(test-sycl-device-uuid-api PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-device-uuid-api COMMAND test-sycl-device-uuid-api)
    set_tests_properties(sycl-device-uuid-api PROPERTIES RUN_SERIAL TRUE LABELS "sycl;api;host")

    foreach(_case inner-failure missing-success wrong-txn depth-underflow commit-validate-fails-only-by-poison
                  depth-overflow cancel rollback-idempotence
                  concurrent-end abort-reuse-aba teardown-reuse-aba concurrent-teardown concurrent-model-teardown
                  runtime-update-teardown load-effect-drain load-effect-abort-drain
                  cache-effect-drain cache-effect-abort-drain
                  planning-effect-drain planning-effect-abort-drain
                  identity-effect-drain identity-effect-abort-drain load-effect-allocation-failure
                  finisher-effect-drain
                  durable-replay waiter-rollover
                  committing-teardown load-effect-failure-quarantine rollback-effect-replay dead-allocation-failure
                  latest-live-restoration busy-deferred-quarantine restore-failure-quarantine effect-failure-quarantine
                  begin-allocation-failure
                  null-output stale-token-after-reuse)
        add_test(NAME sycl-lifecycle-h2-${_case} COMMAND test-sycl-lifecycle-load-txn --case ${_case})
    endforeach()
    foreach(_case slot-exhaustion model-id-overflow load-txn-id-overflow slot-generation-overflow invocation-id-counter-overflow)
        add_test(NAME sycl-lifecycle-h10-${_case} COMMAND test-sycl-lifecycle-load-txn --case ${_case})
    endforeach()
    add_test(NAME sycl-lifecycle-multi-model COMMAND test-sycl-lifecycle-load-txn --case multi-model --case sequential-aba)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    foreach(_mutation M1 M2 M3)
        add_test(NAME sycl-lifecycle-mutation-${_mutation}
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-mutations.py
                    $<TARGET_FILE:test-sycl-lifecycle-load-txn> ${_mutation})
        # Runs a host-only binary under a deliberate mutation; `python` keeps it in `ctest -L python` (llama.cpp-gogg).
        set_tests_properties(sycl-lifecycle-mutation-${_mutation} PROPERTIES LABELS "python")
    endforeach()

    add_test(NAME sycl-lifecycle-source-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-source-contract.py)
    set_tests_properties(sycl-lifecycle-source-contract PROPERTIES LABELS "sycl;execution;lifecycle;host;source-contract;python")
    add_test(NAME sycl-teardown-sequence-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-teardown-sequence-contract.py)
    set_tests_properties(sycl-teardown-sequence-contract PROPERTIES LABELS "sycl;execution;lifecycle;host;source-contract;python")
    # llama.cpp-yy17.  Every ctx->tensor_extras entry must own a refcount, because
    # ~ggml_backend_sycl_buffer_context releases one per entry.  Deliberately NOT
    # labelled with any of residency/mem-handle/cache: those are the substrings the
    # project's full-sweep denylist excludes, and this gate allocates nothing.
    add_test(NAME sycl-tensor-extras-retain-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-tensor-extras-retain-contract.py)
    set_tests_properties(sycl-tensor-extras-retain-contract PROPERTIES LABELS "sycl;lifecycle;host;source-contract;python")
    # --self-test re-runs the two absence-based checks against a backend that
    # deliberately contains the construct they forbid; without it those two pass
    # on any tree that never had it.
    add_test(NAME sycl-moe-discovery-owner-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-discovery-owner-contract.py
            --self-test)
    set_tests_properties(sycl-moe-discovery-owner-contract PROPERTIES LABELS "sycl;moe;lifecycle;host;source-contract;python")
    # --self-test likewise: six of this gate's checks are absence-based, and
    # without a poisoned control they pass on any tree that never had the
    # construct they forbid -- which is every tree written after the migration.
    add_test(NAME sycl-moe-bias-owner-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-bias-owner-contract.py
            --self-test)
    set_tests_properties(sycl-moe-bias-owner-contract PROPERTIES LABELS "sycl;moe;lifecycle;host;source-contract;python")
    # --self-test likewise: four of this gate's checks are absence-based. It is
    # the only thing that can see whether the PRODUCTION planner calls the exact
    # sizing at all -- test-moe-control-plan proves the arithmetic, not that
    # populate_host_zone_sizing uses it instead of MAX_EXPERTS * n_moe_layers.
    add_test(NAME sycl-moe-control-plan-contract
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-control-plan-contract.py
            --self-test)
    set_tests_properties(sycl-moe-control-plan-contract PROPERTIES LABELS "sycl;moe;host;source-contract;python")
    # llama.cpp-479i: the planned dense MMQ/MMVQ Q8_1 src1 buffer. test-zone-sizing Case 12 proves the
    # arithmetic; this proves the production dispatch, planner and graph entry use it and that the per-op
    # scratch that ran a B50 out of driver headroom is gone. --self-test: five of its checks are
    # absence-based and cannot fail on a tree that never had the thing they forbid.
    add_test(NAME sycl-mmq-src1-plan-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mmq-src1-plan-source.py
            --self-test)
    set_tests_properties(sycl-mmq-src1-plan-source PROPERTIES LABELS "sycl;memory;planner;host;source-contract;python")
    # llama.cpp-8ony: the op arm and the graph-entry walk must ask ONE question -- is the op admitted, enabled for its
    # type, and planned into the ONEDNN zone the arena was built with -- before sending it to the oneDNN PP scratch,
    # and the unified kernel's oneDNN f16 route must draw the planned dequant buffers for an op the scratch does not
    # supply. test-zone-sizing Cases 14a-14d prove the arithmetic. --self-test: most of this gate's checks are
    # absence- or both-sites checks that a tree with only one consumer wired would still satisfy.
    add_test(NAME sycl-onednn-pp-scratch-plan-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-onednn-pp-scratch-plan-source.py
            --self-test)
    set_tests_properties(sycl-onednn-pp-scratch-plan-source PROPERTIES LABELS "sycl;memory;planner;host;source-contract;python")
    # llama.cpp-gldu: a quantized type no MMQ, coalesced or unified kernel serves (the IQ family) takes the oneDNN f16
    # dequant arm as its PP route, so the planner reserves the dequant buffers for it from the router's own type lists.
    # llama.cpp-h9c8: the MMQ types dense_pp_route_prefers_f16_dequant_arm lists (Q4_1..Q5_1, Q2_K..Q6_K) are moved to
    # the same arm at PP batch by the router's helper, and the planner reserves for them through the claim that helper
    # asks. test-zone-sizing Cases 14k and 14l prove the arithmetic and the claims' truth tables; this gate proves the
    # adapter and the router ask the claims, the router's precision, row-split, tensor-parallel and converter refusals,
    # the selector's required node, the arm's loaded-layout conversion and the knob's catalog row.
    add_test(NAME sycl-dequant-f16-aos-plan-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-dequant-f16-aos-plan-source.py
            --self-test)
    set_tests_properties(sycl-dequant-f16-aos-plan-source PROPERTIES LABELS "sycl;memory;planner;host;source-contract;python")
    # llama.cpp-qhfp: no CONCAT rejection in check_graph_compatibility and no host wait in concat.cpp, plus the
    # graph-safe memcpy helper's alignment. Source facts only: whether a graph replays is the GPU witness's job.
    # --self-test: most of its checks are absence-based (no host wait, no recording-guarded wait, no allocation,
    # no CONCAT rejection) and pass on any tree that never had the thing they forbid.
    add_test(NAME sycl-concat-no-host-wait-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-concat-no-host-wait-source.py
            --self-test)
    set_tests_properties(sycl-concat-no-host-wait-source PROPERTIES LABELS "sycl;graph;host;source-contract;python")
    # llama.cpp-pmzl: DSV4_HC_PRE/COMB/POST and LIGHTNING_INDEXER have a SYCL arm in both the executor switch and
    # supports_op, supports_op asks the one predicate each executor asserts, and the op sources allocate nothing
    # and never block the host. Numbers: test-sycl-dsv4-hc-kernels (host) and test-backend-ops (device).
    # TOP_K_MASK joins them on the same terms, plus: the capability query llama's fused-op resolver asks is
    # supports_op's body with only the placement declines off; while recording, the op reads a graph input through
    # the pre-stage's device copy (the lookup bin-broadcast shares, graph-input-staged.hpp), and on a source that is
    # neither pre-staged nor device memory it throws before it submits its own kernel (resolving the source may
    # already have staged it), and the recorder that catches the throw decides what runs instead
    # (graph-unrecordable-error.hpp); and its kernel has a barrier between the -inf fill and the kept cells.
    # --self-test: the allocation and host-wait checks are absence-based and pass on a tree that never had them.
    add_test(NAME sycl-dsv4-ops-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-dsv4-ops-source.py
            --self-test)
    set_tests_properties(sycl-dsv4-ops-source PROPERTIES LABELS "sycl;dsv4;host;source-contract;python")
    # llama.cpp-pmzl: resolve_fused_ops() words a CPU landing as a capability gap (the layer's device cannot run the
    # op) or as placement (a host-resident operand), instead of calling every landing placement.
    # --self-test: the wording and classifier checks are absence-based and pass on a tree that never had them.
    add_test(NAME sycl-fused-landing-wording-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-llama-context-fused-landing-source.py
            --self-test)
    set_tests_properties(sycl-fused-landing-wording-source PROPERTIES LABELS "sycl;dsv4;host;source-contract;python")
    # llama.cpp-qhfp: a recorded graph must not read a host-resident input, so every recorder (full graph, dense
    # split, MoE block graphlets, MoE segments) declines to record or replay when the input pre-stage fails, and a
    # view of an INPUT counts as that input. --self-test: the flag-only, swallowed-failure and statement-form
    # pre-stage checks are absence-based.
    add_test(NAME sycl-graph-prestage-fail-closed-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-graph-prestage-fail-closed-source.py
            --self-test)
    set_tests_properties(sycl-graph-prestage-fail-closed-source PROPERTIES LABELS "sycl;graph;host;source-contract;python")
    # An unselected ggml_build_forward_select branch carries no GGML_TENSOR_FLAG_COMPUTE: the executors the test names
    # skip it through ggml_sycl_is_noop; the source readers, the MoE dispatch walkers, the persistent TG checks and
    # plan, and the fusions that run a look-ahead node ask the rule directly. --self-test: the single-rule check is
    # absence-based.
    add_test(NAME sycl-graph-compute-flag-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-graph-compute-flag-source.py
            --self-test)
    set_tests_properties(sycl-graph-compute-flag-source PROPERTIES LABELS "sycl;graph;host;source-contract;python")
    # llama.cpp-qhfp: GET_ROWS runs Q4_K on the device through one shared support predicate, so qwen35's q4_K
    # token_embd.weight no longer forces a CPU split whose host-memory output cannot be recorded. --self-test:
    # the private-type-list and missing-arm checks are absence-based.
    add_test(NAME sycl-get-rows-q4-k-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-get-rows-q4-k-source.py
            --self-test)
    set_tests_properties(sycl-get-rows-q4-k-source PROPERTIES LABELS "sycl;graph;host;source-contract;python")
    # --self-test likewise: eight of this gate's checks are absence-based, and
    # the construct they forbid -- max(planned, required), the general temporary
    # fallback, admission after the lock, a debug-gated refusal warning -- is
    # exactly what the port removed, so
    # without a poisoned control they pass on every tree written after it. It is
    # also the only thing that can see whether the PRODUCTION executors ask the
    # admission policy anything; test-moe-scratch-admission proves the policy,
    # not that anyone consults it.
    add_test(NAME sycl-pp-moe-scratch-admission-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-pp-moe-scratch-admission-contract.py
            --self-test)
    set_tests_properties(sycl-pp-moe-scratch-admission-contract PROPERTIES LABELS "sycl;moe;host;source-contract;python")
    # The MMVQ launch geometry contract (llama.cpp-99ke). --self-test for the
    # same reason: the check that matters most is absence-based -- no launch
    # site still submits the raw row count -- and it passes on every tree
    # written after the fix, so it needs a poisoned control. It is also the only
    # thing that can see the PAIRING: test-mmvq-launch-geometry proves the
    # padding arithmetic, not that every site uses it, and not that the
    # kernels they submit still reject the rows that padding invents.
    add_test(NAME sycl-mmvq-launch-geometry-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mmvq-launch-geometry-contract.py
            --self-test)
    set_tests_properties(sycl-mmvq-launch-geometry-contract PROPERTIES LABELS "sycl;mmvq;host;source-contract;python")
    # The wmc2 per-model tiering verdict contract. --self-test for the usual
    # reason -- four of its checks are absence-based -- but the check that
    # earns this gate is the vacuity one: test-tiered-dispatch registered its
    # inventory outside the load bracket, so the planner staged nothing and
    # every planned-target assertion in it read NO_PLAN. A device test that
    # asserts against nothing looks exactly like one that passes, and this is
    # the only thing that can see the difference.
    add_test(NAME sycl-tiered-verdict-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-tiered-verdict-contract.py
            --self-test)
    # Deliberately NOT labelled "cache": that label is in the memory-hazard
    # denylist the full sweep excludes, and this gate allocates nothing.
    set_tests_properties(sycl-tiered-verdict-contract PROPERTIES LABELS "sycl;tiered;host;source-contract;python")
    # The 32dg claim/release source contract pins the generation-keyed release
    # and retired-slot protocol. --self-test proves its ordering/guard checks
    # reject bypass insertions instead of passing vacuously on production code.
    add_test(NAME sycl-pp-moe-scratch-source
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-pp-moe-scratch-source.py
            --self-test)
    set_tests_properties(sycl-pp-moe-scratch-source PROPERTIES LABELS "sycl;moe;lifecycle;host;source-contract;python")
    # The n3pw physical-identity ruling for weight cache keys. The three
    # executable tests (weight-key-stability, weight-key-uniqueness,
    # moe-identity-hash) prove the policy against keys they build; none of them
    # can see that model_id and name_hash are excluded from a GGUF-backed
    # comparison BY THE ABSENCE OF A LINE, and two of the three still pass with
    # either quietly folded back in. This gate holds that shape, with mutants.
    add_test(NAME sycl-weight-key-identity-policy
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-weight-key-identity-policy.py
            --self-test)
    # Deliberately NOT labelled "cache": that label is in the memory-hazard
    # denylist the full sweep excludes, and this gate allocates nothing.
    set_tests_properties(sycl-weight-key-identity-policy PROPERTIES LABELS "sycl;weight-key;host;source-contract;python")
    # llama.cpp-glkg: pins the host-zone ordering/agreement/wiring fixes for
    # the pinned-pool-capacity bug (host zones configured lazily at
    # S1-PRELOAD, long after weight loading already spent the pool's budget
    # through the pre-zone runtime fallback). --self-test for the usual
    # reason: this text-only check would otherwise be vacuous if the anchors
    # it searches for ever stopped matching real code.
    add_test(NAME sycl-host-zone-config-source-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-host-zone-config-source-contract.py
            --self-test)
    # Deliberately NOT labelled "cache"/"mem-handle": text-only, allocates
    # nothing, opens no device -- must not be excluded from the throttled
    # sweep's memory-hazard denylist (see CLAUDE.md's ctest denylist warning).
    set_tests_properties(sycl-host-zone-config-source-contract PROPERTIES
        LABELS "sycl;host-arena;host;source-contract;python")
    # llama.cpp-38af: pins the dedicated CPU-activation buft that makes sched
    # copy CPU-produced activations into planned device memory instead of
    # letting a SYCL op read pinned host memory raw. --self-test proves each
    # check flips on a mutant, so a drifted anchor cannot pass vacuously.
    add_test(NAME sycl-cpu-activation-buft-source
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-cpu-activation-buft-source.py
            --self-test)
    # Deliberately NOT labelled "cache"/"mem-handle": text-only, allocates
    # nothing, opens no device.
    set_tests_properties(sycl-cpu-activation-buft-source PROPERTIES
        LABELS "sycl;host;source-contract;python")
    add_test(NAME sycl-private-cpu-traits-source
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-private-cpu-traits-source.py)
    set_tests_properties(sycl-private-cpu-traits-source PROPERTIES LABELS "python")
    add_test(NAME sycl-fallback-propagation
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fallback-propagation.py)
    set_tests_properties(sycl-fallback-propagation PROPERTIES LABELS "python")
    add_test(NAME sycl-fallback-exception-safety
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fallback-exception-safety.py)
    set_tests_properties(sycl-fallback-exception-safety PROPERTIES LABELS "python")
    # llama.cpp-gsb9.  Owner-first allocation migration census.  This gate sat
    # unregistered, so nothing noticed when a stale count pin aborted it at line
    # 137 and silenced every later check; it is registered now, and each check runs
    # independently.  Text-only, allocates nothing, opens no device.
    add_test(NAME sycl-owner-allocation-migration
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-owner-allocation-migration.py)
    set_tests_properties(sycl-owner-allocation-migration PROPERTIES
        LABELS "sycl;host;source-contract;python")
endif()

# Enable AVX2 + VNNI for CPU vec_dot kernels in tensor split / CPU offload.
# Applied ONLY to cpu-dispatch.cpp to avoid affecting SYCL device code compilation.
# Note: Arrow Lake does NOT support AVX-512 (removed from consumer chips).
# AVX-VNNI (_mm256_dpbusd_epi32, unsigned x signed) and AVX-VNNIINT8 (_mm256_dpbssd_epi32,
# signed x signed) are available and used for Q4_0/MXFP4 fast-paths.
if (GGML_SYCL_TARGET STREQUAL "INTEL" AND NOT WIN32)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" HAS_AVX2)
    check_cxx_compiler_flag("-mavxvnni" HAS_AVXVNNI)
    check_cxx_compiler_flag("-mavxvnniint8" HAS_AVXVNNIINT8)
    if (HAS_AVX2)
        set(_CPU_DISPATCH_AVX_FLAGS "-mavx2;-mfma")
        if (HAS_AVXVNNI)
            list(APPEND _CPU_DISPATCH_AVX_FLAGS "-mavxvnni")
        endif()
        if (HAS_AVXVNNIINT8)
            list(APPEND _CPU_DISPATCH_AVX_FLAGS "-mavxvnniint8")
        endif()
        set_source_files_properties(cpu-dispatch.cpp PROPERTIES
            COMPILE_OPTIONS "${_CPU_DISPATCH_AVX_FLAGS}")
        message(STATUS "cpu-dispatch.cpp AVX flags: ${_CPU_DISPATCH_AVX_FLAGS}")
    endif()
endif()

if (GGML_SYCL_ASAN_PARTIAL)
    message(STATUS "GGML_SYCL_ASAN_PARTIAL: enabling ASan for ggml-sycl.cpp + unified-cache.cpp")
    set_source_files_properties(ggml-sycl.cpp unified-cache.cpp
        PROPERTIES COMPILE_OPTIONS "-fsanitize=address;-fno-omit-frame-pointer")
    target_link_options(ggml-sycl PRIVATE "-fsanitize=address")
endif()

# The Glimmer Q4_K prompt projections (q4-prompt.cpp) must match the deterministic oneDNN result bit for bit, so the
# translation unit is compiled with -fp-model=precise (so is norm-prompt.cpp, the fused norm kernel); icpx defaults to fast, which contracts and reassociates.
# The few-row int4 product (q4-int4-rows.cpp) is built the same way. Its two divisions are exact in the code
# (q4-int4-plan.hpp): a precision option here would not reach them, since the device code of the library is built at its
# link.
# dflash-conv.cpp, the drafter's grouped convolution in one launch, must give the bits of the separate MUL and ADD ops
# it stands for, so it also turns contraction off. No other file in this target changes its flags.
set_source_files_properties(q4-prompt.cpp norm-prompt.cpp q4-int8-prompt.cpp q4-int4-rows.cpp
                            PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
set_source_files_properties(dflash-conv.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise;-ffp-contract=off")

if (WIN32)
    # To generate a Visual Studio solution, using Intel C++ Compiler for ggml-sycl is mandatory
    if( ${CMAKE_GENERATOR} MATCHES "Visual Studio" AND NOT (${CMAKE_GENERATOR_TOOLSET} MATCHES "Intel C"))
        set_target_properties(ggml-sycl PROPERTIES VS_PLATFORM_TOOLSET "Intel C++ Compiler 2025")
        set(CMAKE_CXX_COMPILER "icx")
        set(CMAKE_CXX_COMPILER_ID "IntelLLVM")
    endif()
endif()

find_package(IntelSYCL)
if (IntelSYCL_FOUND)
    # Use oneAPI CMake when possible
    target_link_libraries(ggml-sycl PRIVATE IntelSYCL::SYCL_CXX)
else()
    # Fallback to the simplest way of enabling SYCL when using intel/llvm nightly for instance
    target_compile_options(ggml-sycl PRIVATE "-fsycl")
    target_link_options(ggml-sycl PRIVATE "-fsycl")
endif()

# Add profiling-friendly compiler flags for VTune kernel name visibility
if (GGML_SYCL_PROFILING_DEBUG)
    message(STATUS "GGML_SYCL_PROFILING_DEBUG: enabling SYCL profiling debug flags")
    # -fsycl-instrument-device-code: enables profiling tools to map GPU activities to kernel function names
    # -fdebug-info-for-profiling: generates debug info optimized for profilers (line tables, etc.)
    # -gline-tables-only: required for accurate source attribution in VTune
    # Per-kernel device code split improves VTune kernel name mapping when debug info is present.
    target_compile_options(ggml-sycl PRIVATE "-Wno-narrowing" "-g" "-fsycl-device-code-split=per_kernel"
                           "-fsycl-instrument-device-code" "-fdebug-info-for-profiling" "-gline-tables-only")
    target_link_options(ggml-sycl PRIVATE "-fsycl-instrument-device-code")
else()
    target_compile_options(ggml-sycl PRIVATE "-Wno-narrowing")
endif()

# Battlemage (G21/B580-B50, G31/B70) AOT avoids first-run JIT overhead, but
# requires Intel's offline compiler (ocloc). GGML_SYCL_BMG_AOT=AUTO (default)
# enables AOT when ocloc is present (dev hosts with the GPU compute runtime)
# and falls back to JIT-only (spir64) otherwise, so compiler-only environments
# such as the SYCL CI runners (which ship icpx but not ocloc) still link. Set
# ON/OFF to force.
#
# Both Battlemage dies are AOT-targeted together (there is no per-die
# GGML_SYCL_BMG_AOT toggle) because a G31-only host with no G21 present would
# otherwise cold-JIT every kernel on first use just as a G21-only host would
# for G31: measured on this fork's G31 (Arc Pro B70) under driver 26.31, the
# JIT compiler is pathologically slow enough that the default SYCL watchdog
# (GGML_SYCL_OP_TIMEOUT_MS) kills the process mid-compile, which reads as a
# permanent device hang rather than a one-time warm-up cost (llama.cpp-u1pn).
# ocloc accepts both device targets in one AOT invocation, so this costs
# extra device-link time but no extra runtime dependency.
set(GGML_SYCL_BMG_AOT "AUTO" CACHE STRING "Battlemage AOT: ON, OFF, or AUTO (detect ocloc)")
if (GGML_SYCL_BMG_AOT STREQUAL "AUTO")
    find_program(GGML_SYCL_OCLOC ocloc)
    if (GGML_SYCL_OCLOC)
        set(GGML_SYCL_BMG_AOT_ENABLED ON)
    else()
        set(GGML_SYCL_BMG_AOT_ENABLED OFF)
    endif()
elseif (GGML_SYCL_BMG_AOT)
    set(GGML_SYCL_BMG_AOT_ENABLED ON)
else()
    set(GGML_SYCL_BMG_AOT_ENABLED OFF)
endif()
if (GGML_SYCL_BMG_AOT_ENABLED)
    message(STATUS "ggml-sycl: Battlemage AOT enabled (-fsycl-targets=intel_gpu_bmg_g21,intel_gpu_bmg_g31,spir64)")
    set(GGML_SYCL_INTEL_TARGETS "intel_gpu_bmg_g21,intel_gpu_bmg_g31,spir64")
else()
    message(STATUS "ggml-sycl: Battlemage AOT disabled; JIT only (-fsycl-targets=spir64) [ocloc not found or GGML_SYCL_BMG_AOT=OFF]")
    set(GGML_SYCL_INTEL_TARGETS "spir64")
endif()
if (GGML_SYCL_CPU_DEVICE)
    # AOT-compile an x86_64 device image so the OpenCL CPU device has one of its own
    # (llama.cpp-16of). Without it the CPU device JITs the spir64 image, and that image
    # carries -cl-intel-greater-than-4GB-buffer-required in its recorded build options
    # (see the GPU-scoped option further down), which Intel's OpenCL CPU compiler rejects
    # outright -- so GGML_SYCL_CPU_OFFLOAD=1 could not compile a single kernel and threw
    # on the first op submitted to the CPU queue.
    # This MUST be appended here rather than via a second -fsycl-targets at the use site:
    # the flag is not additive, and a duplicate is dropped with a -Woffload-target warning.
    set(GGML_SYCL_INTEL_TARGETS "${GGML_SYCL_INTEL_TARGETS},spir64_x86_64")
    message(STATUS "ggml-sycl: CPU device image enabled (-fsycl-targets=${GGML_SYCL_INTEL_TARGETS})")
endif()

# Enable SPIR-V split barrier extension for cooperative ESIMD kernels on Arc GPUs
# Split barriers allow non-blocking arrival + deferred wait, improving performance
# over monolithic esimd::barrier() by overlapping compute with synchronization.
# Required for: __spirv_ControlBarrierArriveINTEL / __spirv_ControlBarrierWaitINTEL
# The BMG per-target translator opts are added only when AOT is enabled (the
# intel_gpu_bmg_g21/g31 targets only exist in -fsycl-targets in that case), and
# each AOT target needs its own -Xspirv-translator invocation -- the translator
# option is not itself comma-list-aware across -fsycl-targets entries.
target_link_options(ggml-sycl PRIVATE
    "SHELL:-Xspirv-translator=spir64 -spirv-ext=+SPV_INTEL_split_barrier")
if (GGML_SYCL_BMG_AOT_ENABLED)
    target_link_options(ggml-sycl PRIVATE
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g21 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g31 -spirv-ext=+SPV_INTEL_split_barrier")
endif()
if (GGML_SYCL_CPU_DEVICE)
    # Same per-target rule as the BMG entries above: the CPU image is a separate
    # -fsycl-targets entry, so it needs its own -Xspirv-translator invocation or the
    # device link fails with "RequiresExtension: Feature requires the following SPIR-V
    # extension: SPV_INTEL_split_barrier" and llvm-spirv exit code 18. Measured
    # 2026-09-18: omitting this failed the link of libggml-sycl and 7 test binaries
    # AFTER a full 44-minute recompile, because the miss only surfaces at device-link
    # time -- every translation unit compiles clean first.
    target_link_options(ggml-sycl PRIVATE
        "SHELL:-Xspirv-translator=spir64_x86_64 -spirv-ext=+SPV_INTEL_split_barrier")
endif()

# Device-link cost (llama.cpp-vuy0). The device link of libggml-sycl -- and of
# every test executable that embeds the backend objects through
# ggml-sycl-private-fixtures -- is ~97% ocloc: sycl-post-link splits the device
# code into ~112 images per AOT target and llvm-foreach AOT-compiles them one at
# a time (~715 s per BMG target, three fattn/mmvq images ~80% of it). None of
# the three controls below changes a single device byte: the split images,
# the options ocloc compiles them with and the embedded binaries are identical
# (scripts/sycl-device-image-inventory.sh compares them); only scheduling and
# reuse change. Two images -- the ESIMD fattn kernels and the MXFP4 MoE DPAS
# kernels -- come out of IGC with different ISA from run to run on their own,
# uncached and serial; a cache hit returns whichever variant was stored, so
# rebuilds stop re-rolling them.
#
# 1. -fsycl-max-parallel-link-jobs: run the per-image llvm-spirv/ocloc steps N
#    at a time. A cold link then costs about the largest image per target
#    (~300 s) instead of the sum. ocloc peaks at ~1.4 GB per job.
# 2. ocloc's persistent compiler cache: the split images are almost always
#    byte-identical to the previous link's, and a hit returns the stored binary
#    bit for bit. -allow_caching is needed on the ocloc command line AND
#    NEO_CACHE_PERSISTENT=1 in its environment, which the launcher below sets
#    together with a toolchain-keyed NEO_CACHE_DIR. Without that environment
#    the flag caches nothing, so it is only added where the launcher runs.
# 3. A Ninja pool bounding concurrent device links. A full build has ~49 of
#    them, and without the pool only ninja -j (nproc by default) caps how many
#    run at once; with it the pool depth does. Links started together also
#    miss the cache together.
#    Memory, not cores, sets the depth: one link is N ocloc jobs x ~1.4 GB plus
#    the whole-module llvm-link/sycl-post-link, ~12-13 GB at N=8, so the default
#    depth of 2 bounds device linking at ~26 GB of this host's 246 GB.
set(GGML_SYCL_DEVICE_LINK_JOBS "8" CACHE STRING
    "Parallel llvm-spirv/ocloc jobs per SYCL device link (-fsycl-max-parallel-link-jobs)")
option(GGML_SYCL_OCLOC_CACHE
    "Reuse ocloc binaries for unchanged SYCL device images across links (toolchain-keyed persistent cache)" ON)
set(GGML_SYCL_DEVICE_LINK_POOL "2" CACHE STRING
    "Maximum concurrent SYCL device links under Ninja")
foreach(_var GGML_SYCL_DEVICE_LINK_JOBS GGML_SYCL_DEVICE_LINK_POOL)
    if (NOT "${${_var}}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "${_var} must be a positive integer, got '${${_var}}'")
    endif()
endforeach()

set(_ggml_sycl_device_link_options)
if (GGML_SYCL_DEVICE_LINK_JOBS GREATER 1)
    list(APPEND _ggml_sycl_device_link_options "-fsycl-max-parallel-link-jobs=${GGML_SYCL_DEVICE_LINK_JOBS}")
endif()

# The launcher (sycl-device-link.sh) also gives each link a private TMPDIR that
# it removes on exit or signal; killed links used to strand ~700 MB of icpx-*
# temporaries and ocloc outputs each. <LANG>_LINKER_LAUNCHER needs CMake 3.21.
if (NOT WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
    set(_ggml_sycl_device_link_launcher "${CMAKE_CURRENT_SOURCE_DIR}/sycl-device-link.sh")
    if (GGML_SYCL_OCLOC_CACHE AND GGML_SYCL_BMG_AOT_ENABLED)
        list(APPEND _ggml_sycl_device_link_launcher --ocloc-cache)
        list(APPEND _ggml_sycl_device_link_options
            "SHELL:-Xsycl-target-backend=intel_gpu_bmg_g21 -allow_caching"
            "SHELL:-Xsycl-target-backend=intel_gpu_bmg_g31 -allow_caching")
    endif()
    list(APPEND _ggml_sycl_device_link_launcher --)
    set_property(GLOBAL PROPERTY GGML_SYCL_DEVICE_LINK_LAUNCHER "${_ggml_sycl_device_link_launcher}")
    set_property(GLOBAL PROPERTY GGML_SYCL_DEVICE_LINK_OPTIONS "${_ggml_sycl_device_link_options}")
    if (CMAKE_GENERATOR MATCHES "Ninja")
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS ggml_sycl_device_link=${GGML_SYCL_DEVICE_LINK_POOL})
    endif()

    # Routing of the other device-linking targets lives in a module so that
    # tests/test-sycl-device-link-embedding.sh can run it inside a small
    # parent project.
    include("${CMAKE_CURRENT_SOURCE_DIR}/sycl-device-link-routing.cmake")
    ggml_sycl_route_device_link(ggml-sycl)
    ggml_sycl_defer_device_link_routing()
endif()
target_link_options(ggml-sycl PRIVATE ${_ggml_sycl_device_link_options})

# The Q4_K prompt projection kernels (q4-prompt.cpp) are ESIMD kernels written for the 256-register file. In an AOT
# build the grf_size<256> property does not reach an ESIMD kernel (a plain SYCL kernel gets it), and
# -ze-opt-large-grf-kernel does not either: without the auto large-GRF mode those kernels come out at 128 registers
# with about 10 KiB of scratch spill per thread. The mode lets IGC retry a spilling kernel with 256 registers, so on
# a device link it recompiles every kernel of that link that spills at 128. It therefore goes on a link of its own:
# ggml-sycl-prompt holds the prompt kernels and the few-row int4 kernels (q4-int4-rows.cpp) and nothing else, and
# the device code of ggml-sycl stays as it was. It is always a shared library, whatever BUILD_SHARED_LIBS says,
# because a static archive has no device link of its own. The G31 and G21 images both get the mode: the int4 kernels
# run on both cards, the other kernels of the library are launched on the G31 alone.
#
# It needs the BMG AOT targets (the option names a BMG target) and Linux (its entry points are exported by default
# symbol visibility, with no dllexport). Without them q4-prompt.cpp is compiled into ggml-sycl and the kernels run at
# 128 registers, as the other ESIMD kernels do.
if (GGML_SYCL_BMG_AOT_ENABLED AND GGML_SYCL_TARGET STREQUAL "INTEL" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(ggml-sycl-prompt SHARED q4-prompt.cpp q4-prompt.hpp q4-prompt-split.hpp xmx-compat.hpp
                                        norm-prompt.cpp norm-prompt.hpp norm-prompt-plan.hpp
                                        q4-int8-prompt.cpp q4-int8-prompt.hpp q4-int8-plan.hpp
                                        q4-int4-rows.cpp q4-int4-rows.hpp q4-int4-tile.hpp q4-int4-plan.hpp)
    set_target_properties(ggml-sycl-prompt PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        VERSION ${GGML_VERSION}
        SOVERSION ${GGML_VERSION_MAJOR})
    if (GGML_BACKEND_DL)
        # Beside the backend module, as it sits beside libggml-base.
        set_target_properties(ggml-sycl-prompt PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
        if (GGML_BACKEND_DIR)
            install(TARGETS ggml-sycl-prompt LIBRARY DESTINATION ${GGML_BACKEND_DIR})
        else()
            install(TARGETS ggml-sycl-prompt LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    else()
        install(TARGETS ggml-sycl-prompt LIBRARY)
    endif()
    # The library depends on the SYCL runtime only (no ggml symbol), so no ggml library is linked.
    target_compile_options(ggml-sycl-prompt PRIVATE "-Wno-narrowing" "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}")
    target_link_options(ggml-sycl-prompt PRIVATE
        "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}"
        -Xsycl-target-backend=spir64 "-cl-intel-greater-than-4GB-buffer-required"
        "SHELL:-Xspirv-translator=spir64 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g21 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g31 -spirv-ext=+SPV_INTEL_split_barrier"
        ${_ggml_sycl_device_link_options}
        "SHELL:-Xsycl-target-backend=intel_gpu_bmg_g31 -options -Xsycl-target-backend=intel_gpu_bmg_g31 -ze-opt-enable-auto-large-GRF-mode"
        "SHELL:-Xsycl-target-backend=intel_gpu_bmg_g21 -options -Xsycl-target-backend=intel_gpu_bmg_g21 -ze-opt-enable-auto-large-GRF-mode")
    if (GGML_SYCL_CPU_DEVICE)
        target_link_options(ggml-sycl-prompt PRIVATE
            "SHELL:-Xspirv-translator=spir64_x86_64 -spirv-ext=+SPV_INTEL_split_barrier")
    endif()
    if (GGML_SYCL_PROFILING_DEBUG)
        target_compile_options(ggml-sycl-prompt PRIVATE "-g" "-fsycl-device-code-split=per_kernel"
                               "-fsycl-instrument-device-code" "-fdebug-info-for-profiling" "-gline-tables-only")
        target_link_options(ggml-sycl-prompt PRIVATE "-fsycl-instrument-device-code")
    endif()
    if (IntelSYCL_FOUND)
        target_link_libraries(ggml-sycl-prompt PRIVATE IntelSYCL::SYCL_CXX)
    else()
        target_compile_options(ggml-sycl-prompt PRIVATE "-fsycl")
        target_link_options(ggml-sycl-prompt PRIVATE "-fsycl")
    endif()
    if (COMMAND ggml_sycl_route_device_link)
        ggml_sycl_route_device_link(ggml-sycl-prompt)
    endif()
    target_link_libraries(ggml-sycl PRIVATE ggml-sycl-prompt)
else()
    target_sources(ggml-sycl PRIVATE q4-prompt.cpp norm-prompt.cpp q4-int8-prompt.cpp q4-int4-rows.cpp)
endif()

# Link against oneDNN (primary math backend for Intel targets)
set(GGML_SYCL_DNNL 0)
set(GGML_SYCL_MKL_FALLBACK_ENABLED 0)

# Deprecation warning for old GGML_SYCL_DNN flag
if(DEFINED GGML_SYCL_DNN)
    message(DEPRECATION "GGML_SYCL_DNN is deprecated. oneDNN is now the primary backend for Intel targets.")
endif()

# New option for MKL fallback
option(GGML_SYCL_USE_MKL_FALLBACK "Enable oneMKL as optional fallback math backend" OFF)

if (GGML_SYCL_TARGET STREQUAL "INTEL")
    # oneDNN is REQUIRED for Intel targets (primary math backend)
    find_package(DNNL REQUIRED)
    if(DNNL_FOUND)
        if (NOT DEFINED DNNL_GPU_VENDOR)
            set(DNNL_GPU_VENDOR "INTEL")
        endif()

        if("${GGML_SYCL_TARGET}" STREQUAL "${DNNL_GPU_VENDOR}")
            target_link_libraries(ggml-sycl PRIVATE DNNL::dnnl)
            set(GGML_SYCL_DNNL 1)
            get_target_property(CONFIGS DNNL::dnnl IMPORTED_CONFIGURATIONS)
            foreach(CONFIG ${CONFIGS})
                get_target_property(DNNL_LIB DNNL::dnnl IMPORTED_LOCATION_${CONFIG})
                message(STATUS "Found oneDNN (primary): ${DNNL_LIB}")
            endforeach()
        else()
            message(FATAL_ERROR
                "oneDNN must be compiled for INTEL target.
                 llama.cpp: ${GGML_SYCL_TARGET}, oneDNN: ${DNNL_GPU_VENDOR}")
        endif()
    endif()

    # Link TBB when available. cpu-dispatch.cpp uses oneapi::tbb::parallel_for
    # under a __has_include gate, so if the headers are visible at compile time
    # the library must be visible at link time or BFD fails the shared-object
    # link with undefined-reference errors on the tbb::detail::r1 runtime.
    find_package(TBB QUIET)
    if(TBB_FOUND)
        target_link_libraries(ggml-sycl PRIVATE TBB::tbb)
        message(STATUS "Found TBB for ggml-sycl CPU dispatch: ${TBB_DIR}")
    endif()

    # solve_tri.cpp calls oneMKL BLAS directly for batched TRSM, so Intel SYCL
    # builds must link the SYCL BLAS component even when other math paths use oneDNN.
    find_package(MKL REQUIRED)
    target_link_libraries(ggml-sycl PRIVATE MKL::MKL_SYCL::BLAS)
    set(GGML_SYCL_MKL_FALLBACK_ENABLED 1)
    message(STATUS "Found oneMKL BLAS for SYCL solve_tri")
else()
    # For NVIDIA/AMD: oneDNN is optional (they use oneMath with cuBLAS/rocBLAS)
    find_package(DNNL QUIET)
    if(DNNL_FOUND)
        if (NOT DEFINED DNNL_GPU_VENDOR)
            set(DNNL_GPU_VENDOR "INTEL")
        endif()
        if("${GGML_SYCL_TARGET}" STREQUAL "${DNNL_GPU_VENDOR}")
            target_link_libraries(ggml-sycl PRIVATE DNNL::dnnl)
            set(GGML_SYCL_DNNL 1)
            message(STATUS "Found oneDNN for ${GGML_SYCL_TARGET}")
        endif()
    endif()
endif()

# SYCL queue profiling is not set through a compile definition here. The enable_profiling queue property is added by
# default_queue_properties() (ggml-sycl/common.hpp) and by the dpct create_queue_impl() overloads
# (ggml-sycl/dpct/helper.hpp), and only when the resolver in queue-profiling.hpp answers on:
# GGML_SYCL_QUEUE_PROFILING=1, or a requested profiling diagnostic with the knob unset. A compile definition read by an
# `#ifdef` inside those header-only inline functions would not be interposition-safe across translation units, which is
# why the decision is an out-of-line function in common.cpp.
#
# On the Level Zero v2 adapter a profiling queue reads a device timestamp for every command, so the default is off:
# turning it off measured GPT-OSS 20B decode 12 to 26 % faster and a Qwen prefill 34 % faster, nothing slower.

target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_DNNL=${GGML_SYCL_DNNL})
target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_MKL_FALLBACK=${GGML_SYCL_MKL_FALLBACK_ENABLED})
if (GGML_SYCL_XMX_GEMM)
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_XMX_GEMM)
    message(STATUS "XMX GEMM enabled (experimental, known to be 5-11x slower for quantized models)")
endif()

# Link against oneCCL for tensor parallelism collective operations
set(GGML_SYCL_CCL 0)
option(GGML_SYCL_ONECCL "Enable oneCCL for tensor parallelism collectives" ON)
if(GGML_SYCL_ONECCL)
    find_package(oneCCL QUIET)
    if(oneCCL_FOUND)
        if (TARGET oneCCL)
            target_link_libraries(ggml-sycl PRIVATE oneCCL)
        elseif (TARGET ccl)
            target_link_libraries(ggml-sycl PRIVATE ccl)
        else()
            message(FATAL_ERROR "oneCCL was found but neither imported target 'oneCCL' nor 'ccl' is available")
        endif()
        set(GGML_SYCL_CCL 1)
        message(STATUS "Found oneCCL: enabled for tensor parallelism")
    else()
        message(STATUS "oneCCL not found, tensor parallelism will use manual ALL_REDUCE")
    endif()
else()
    message(STATUS "oneCCL support disabled by the user")
endif()
target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_CCL=${GGML_SYCL_CCL})

if (GGML_SYCL_F16)
    if (GGML_SYCL_TARGET STREQUAL "AMD")
        message(WARNING "AMD target does not entirely support FP16 in the SYCL backend.")
    endif()
    # The directory-scoped add_compile_definitions reaches ggml-sycl's own TUs
    # (this CMakeLists builds the ggml-sycl backend library). The target-scoped
    # PUBLIC definition on `ggml` propagates the flag to every consumer that
    # links ggml — notably src/llama-graph.cpp, which needs it to cast Q at
    # graph-build time via GGML_SYCL_FATTN_Q_TYPE (declared in ggml-sycl.h).
    # Both are required: the first scope serves ggml-sycl code, the second
    # scope serves llama code. They are not redundant.
    add_compile_definitions(GGML_SYCL_F16)
    target_compile_definitions(ggml PUBLIC GGML_SYCL_F16)
endif()

if (GGML_SYCL_SUPPORT_XMX)
    add_compile_definitions(GGML_SYCL_SUPPORT_XMX)
endif()

if (GGML_SYCL_XMX_EMULATION)
    # xmx-compat.hpp: dpas and joint_matrix in software, so kernels run on devices without their XMX shape
    add_compile_definitions(GGML_SYCL_XMX_EMULATION)
endif()

if (GGML_SYCL_TARGET STREQUAL "INTEL")
    # AOT (Battlemage) + JIT fallback, or JIT-only, per the GGML_SYCL_BMG_AOT
    # decision computed above (GGML_SYCL_INTEL_TARGETS). AOT avoids runtime JIT
    # overhead but needs ocloc; JIT-only keeps compiler-only environments building.
    target_compile_options(ggml-sycl PRIVATE "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}")
    target_link_options(ggml-sycl PRIVATE "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}")

    # Force WARP_SIZE=32 for Intel to match MMQ tile sizes (32) and fix division-by-zero
    # issues in load_tiles_q4_0. Intel hardware supports subgroup size 32.
    add_compile_definitions(GGML_SYCL_WARP_SIZE=32)
    # Enable stateless addressing for >4GB device allocations (required for VRAM arena).
    # Without this, kernels use 32-bit offsets and hang when reading beyond 4GB.
    # See: https://github.com/intel/compute-runtime/blob/master/programmers-guide/ALLOCATIONS_GREATER_THAN_4GB.md
    #
    # The option MUST be scoped to the GPU target rather than passed with -Xs
    # (llama.cpp-16of). -Xs applies it to EVERY device target, which records it in the
    # SPIR-V module's build options; those options are replayed at JIT time on whatever
    # device loads the module, and Intel's OpenCL CPU compiler rejects the option outright
    # ("Unrecognized build options: -cl-intel-greater-than-4GB-buffer-required" ->
    # "Compilation failed"). That made GGML_SYCL_CPU_OFFLOAD=1 unable to compile a single
    # kernel: the CPU device initialised fine and then threw on the first op submitted to
    # it, so the whole cpu-dispatch path was dead while looking merely misconfigured.
    # Isolated 2026-09-18 with a 12-line SYCL program: identical source, flag present ->
    # CPU FAIL / both GPUs PASS; flag scoped as below -> CPU PASS / both GPUs PASS.
    # spir64 is named explicitly because -Xsycl-target-backend needs a target to attach
    # to; it is already in GGML_SYCL_INTEL_TARGETS (computed above) in every
    # configuration, AOT or JIT-only. Do NOT add another -fsycl-targets here: every
    # consumer derives its target list from GGML_SYCL_INTEL_TARGETS, and a second
    # -fsycl-targets is silently dropped ("offloading target 'spir64' is similar to
    # target 'spir64' already specified; will be ignored"), taking any extra target with
    # it -- so the build goes green having built no new device image at all. Change the
    # variable at its computation site instead. Find every consumer with
    #   cat ggml/src/ggml-sycl/CMakeLists.txt | grep -n 'fsycl-targets=\${GGML_SYCL_INTEL_TARGETS}'
    # (there are several -- ggml-sycl itself plus per-test targets); an earlier revision
    # of this comment pinned two line numbers and they were stale within one edit.
    target_link_options(ggml-sycl PRIVATE
        -Xsycl-target-backend=spir64 "-cl-intel-greater-than-4GB-buffer-required")
elseif (GGML_SYCL_TARGET STREQUAL "NVIDIA")
    add_compile_definitions(GGML_SYCL_WARP_SIZE=32)
elseif (GGML_SYCL_TARGET STREQUAL "AMD")
    # INFO: Allowed Sub_group_sizes are not consistent through all
    # hip targets. For example, 64 is used for certain models, but the backend
    # does not support it.
    # Target archs tested working: gfx1030, gfx1031, (Only tested sub_group_size = 32)
    add_compile_definitions(GGML_SYCL_WARP_SIZE=32)
else()
    # default for other target
    add_compile_definitions(GGML_SYCL_WARP_SIZE=32)
endif()

if (GGML_SYCL_GRAPH)
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_GRAPH)
endif()

# Optional VTune ITT API profiling support
option(GGML_SYCL_PROFILE "Enable VTune ITT API profiling instrumentation" OFF)
if (GGML_SYCL_PROFILE)
    # Find ITT library from oneAPI installation
    if (DEFINED ENV{ONEAPI_ROOT})
        set(ITT_ROOT "$ENV{ONEAPI_ROOT}/vtune/latest" CACHE PATH "Path to VTune installation")
    else()
        set(ITT_ROOT "/opt/intel/oneapi/vtune/latest" CACHE PATH "Path to VTune installation")
    endif()

    find_path(ITT_INCLUDE_DIR ittnotify.h
        PATHS ${ITT_ROOT}/sdk/include ${ITT_ROOT}/include
        NO_DEFAULT_PATH)
    find_library(ITT_LIBRARY NAMES ittnotify
        PATHS ${ITT_ROOT}/sdk/lib64 ${ITT_ROOT}/lib64
        NO_DEFAULT_PATH)

    if (ITT_INCLUDE_DIR AND ITT_LIBRARY)
        target_include_directories(ggml-sycl PRIVATE ${ITT_INCLUDE_DIR})
        target_link_libraries(ggml-sycl PRIVATE ${ITT_LIBRARY})
        target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_PROFILE)
        message(STATUS "VTune ITT profiling enabled: ${ITT_LIBRARY}")
    else()
        message(WARNING "VTune ITT library not found. Profiling disabled.
            ITT_INCLUDE_DIR=${ITT_INCLUDE_DIR}
            ITT_LIBRARY=${ITT_LIBRARY}
            Set ITT_ROOT to your VTune installation path.")
    endif()
endif()

# Link against oneMath for NVIDIA/AMD (Intel uses oneDNN as primary)
if (GGML_SYCL_TARGET STREQUAL "INTEL")
    # Intel uses oneDNN as primary math backend (configured above)
    # MKL is only used if GGML_SYCL_USE_MKL_FALLBACK=ON
    if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(SYCL_COMPILER ON)
    endif()
    if(GGML_SYCL_MKL_FALLBACK_ENABLED)
        target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_USE_INTEL_ONEMKL)
    endif()
    message(STATUS "Intel SYCL backend: oneDNN primary, MKL fallback=${GGML_SYCL_MKL_FALLBACK_ENABLED}")

else()
    find_package(oneMath QUIET)
    if (NOT oneMath_FOUND)
        message(STATUS "oneMath not found: oneMath will be automatically downloaded")
        # Use FetchContent to automatically pull and build oneMath
        include(FetchContent)
        set(BUILD_FUNCTIONAL_TESTS False)
        set(BUILD_EXAMPLES False)
        set(TARGET_DOMAINS blas)
        if (GGML_SYCL_TARGET STREQUAL "NVIDIA")
            set(ENABLE_MKLCPU_BACKEND False)
            set(ENABLE_MKLGPU_BACKEND False)
            set(ENABLE_CUBLAS_BACKEND True)
        elseif (GGML_SYCL_TARGET STREQUAL "AMD")
            set(ENABLE_MKLCPU_BACKEND False)
            set(ENABLE_MKLGPU_BACKEND False)
            set(ENABLE_ROCBLAS_BACKEND True)
            # Ensure setting a string variable here is not overriden by oneMath CACHE variables
            cmake_policy(SET CMP0126 NEW)
            # Setting the device architecture is only needed and useful for AMD devices in oneMath
            set(HIP_TARGETS ${GGML_SYCL_DEVICE_ARCH} CACHE STRING "oneMath HIP target" FORCE)
        endif()
        FetchContent_Declare(
            ONEMATH
            GIT_REPOSITORY https://github.com/uxlfoundation/oneMath.git
            GIT_TAG 8efe85f5aaebb37f1d8c503b7af66315feabf142
        )
        FetchContent_MakeAvailable(ONEMATH)
        # Create alias to match with find_package targets name
        function(onemath_alias target)
            if (TARGET ${target}_obj)
                # Silence verbose warnings from external libraries
                target_compile_options(${target}_obj PRIVATE -w)
            endif()
            if (TARGET ${target})
                add_library(ONEMATH::${target} ALIAS ${target})
            endif()
        endfunction()
        onemath_alias(onemath)
        onemath_alias(onemath_blas_mklcpu)
        onemath_alias(onemath_blas_mklgpu)
        onemath_alias(onemath_blas_cublas)
        onemath_alias(onemath_blas_rocblas)
    endif()

    # Below oneMath compile-time dispatching is used for better performance
    if (GGML_SYCL_TARGET STREQUAL "NVIDIA")
        target_link_libraries(ggml-sycl PRIVATE ONEMATH::onemath_blas_cublas)
        target_compile_options(ggml-sycl PRIVATE "-fsycl-targets=nvptx64-nvidia-cuda")
        target_link_options(ggml-sycl PRIVATE "-fsycl-targets=nvptx64-nvidia-cuda")
        target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_NVIDIA)
    elseif (GGML_SYCL_TARGET STREQUAL "AMD")
        if (NOT GGML_SYCL_DEVICE_ARCH)
            message(FATAL_ERROR "Can't enable SYCL hip backend, GGML_SYCL_DEVICE_ARCH has not been set.")
        endif()
        target_link_libraries(ggml-sycl PRIVATE ONEMATH::onemath_blas_rocblas)
        target_compile_options(ggml-sycl PRIVATE "-fsycl-targets=amdgcn-amd-amdhsa")
        target_link_options(ggml-sycl PRIVATE "-fsycl-targets=amdgcn-amd-amdhsa")
        target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_AMD)
    else()
        # Fallback to oneMath runtime dispatcher
        target_link_libraries(ggml-sycl PRIVATE ONEMATH::onemath)
        target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_GENERIC)
    endif()
endif()

if (GGML_SYCL_DEVICE_ARCH)
    target_compile_options(ggml-sycl PRIVATE -Xsycl-target-backend --offload-arch=${GGML_SYCL_DEVICE_ARCH})
    target_link_options(ggml-sycl PRIVATE -Xsycl-target-backend --offload-arch=${GGML_SYCL_DEVICE_ARCH})
endif()

# =============================================================================
# llama.cpp-9goq: everything from this point to the end of the file is test
# scaffolding -- no further statement here configures the ordinary ggml-sycl
# target itself (verified: `target_(compile_definitions|link_libraries|
# include_directories|compile_options|sources)(ggml-sycl ...)` has no match
# past this line). Gate all of it behind BUILD_TESTING, the same variable the
# two earlier blocks at the top of this file (~:119, ~:130) already use, so
# that LLAMA_BUILD_TESTS=OFF (which never calls include(CTest), leaving
# BUILD_TESTING unset/false -- see root CMakeLists.txt) stops every one of
# these ~120 add_executable() test targets and their add_test() registrations
# from being added at all, instead of silently ignoring LLAMA_BUILD_TESTS as
# they did before this fix.
#
# Deliberately NOT re-indented: reformatting ~4800 lines by one level would
# touch every line in the region other implementers are concurrently adding
# test blocks to, turning a two-line wrap into a whole-file diff and a
# guaranteed merge collision (same reason CLAUDE.md forbids a whole-file
# clang-format -i). CMake does not care about indentation; only the two
# boundary lines (this one and the matching endif() at EOF) change semantics.
# Re-indent tracked as llama.cpp-44jq (blocked on the concurrent branches
# landing).
if (BUILD_TESTING)

# =============================================================================
# XMX ESIMD Tests
# =============================================================================
option(GGML_SYCL_BUILD_XMX_TESTS "Build XMX ESIMD unit tests" OFF)

# llama.cpp-yg0d: `NOT GGML_BACKEND_DL` is load-bearing. Under
# -DGGML_BACKEND_DL=ON the ggml-sycl target is a MODULE library, and CMake hard-
# errors on target_link_libraries(<test> ... ggml-sycl) -- "Target 'ggml-sycl' of
# type MODULE_LIBRARY may not be linked into another target". Nine of the tests
# below link it, so the whole block must stand down under DL; otherwise the
# nightly intel Docker image (.devops/intel.Dockerfile configures
# -DGGML_BACKEND_DL=ON) dies at configure time. Extending THIS condition rather
# than nesting a guard inside the body is deliberate -- it hands DL builds to the
# else() branch, which keeps the DISABLED placeholders and so preserves the
# visible-absence property that llama.cpp-u2mz established.
if (GGML_SYCL_BUILD_XMX_TESTS AND GGML_SYCL_TARGET STREQUAL "INTEL" AND NOT GGML_BACKEND_DL)
    message(STATUS "Building XMX ESIMD unit tests")

    # Common SYCL compile/link options for tests
    set(XMX_TEST_SYCL_OPTIONS
        "-fsycl"
        "-fsycl-targets=intel_gpu_bmg_g21,intel_gpu_bmg_g31,spir64"
        "-Wno-narrowing"
    )

    # ⚠️ UNIFIED_KERNEL_TEST_STANDALONE IS RETIRED. Do not reintroduce it.
    #
    # Every target below that compiles unified-kernel.cpp used to define it, on
    # the premise that the define made that TU self-contained -- it supplied
    # stub definitions of g_ggml_sycl_debug, g_ggml_sycl_debug_forced_off and
    # ggml_sycl_info() "for symbols normally provided by common.cpp", so a test
    # need not link the backend library.
    #
    # That premise was false. unified-kernel.cpp:25 includes mmvq.hpp, and
    # mmvq.hpp:16 includes common.hpp unconditionally -- sixteen lines BEFORE
    # the #ifdef. common.hpp's real declarations are therefore always in scope,
    # so the stubs were not stale copies that drifted; they were unconditional
    # redefinitions, and no retyping could have made them legal. That is why
    # GGML_SYCL_BUILD_XMX_TESTS=ON failed to configure-and-build at all
    # (llama.cpp-9c0s): three hard errors in the production file, hit by every
    # one of these targets regardless of its own source.
    #
    # The fix is to stop pretending and link the library: no define, and
    # ggml-base + ggml + ggml-sycl on the link line. test-xmx-config below
    # already had exactly this shape.
    #
    # The define was ALSO not just stubs, which is the part worth remembering.
    # It selected different IMPLEMENTATIONS at five further sites --
    # unified-kernel.cpp:7850/7859 used raw queue_.memcpy/memset where
    # production uses mem_copy_async/mem_fill_async over mem_handle, and
    # :9174/:9262 took a raw-pointer deferred-copy path instead of the
    # handle-retaining one. So these tests, had they ever built, would have
    # been exercising a memory path that production does not take, against the
    # one subsystem this fork's canonical-memory contract governs. Linking the
    # real library is not merely cheaper than maintaining stubs; it is the only
    # arrangement in which these tests test the shipped code.

    # Options for the eight targets that compile unified-kernel.cpp as their own
    # TU. This is XMX_TEST_SYCL_OPTIONS plus the two split-barrier translator
    # requests, collected so the eight stay identical.
    #
    # ⚠️ AOT IS REQUIRED HERE. Do not "contain the cost" by dropping the target
    # list, however tempting the arithmetic is -- unified-kernel.cpp is ~12,700
    # lines of SYCL and ocloc-compiling it eight times really does dominate the
    # build. It was tried, and it produces a test binary that builds, links and
    # then dies at run time:
    #
    #   test-esimd-prefetch, test_slm_capacity_max_tile:
    #   sycl::exception: No device image found for external symbol
    #   ggml_sycl_unified::unified_matmul_xmx_kernel_impl<8,16,32>
    #   (thrown from launch_unified_matmul; SIGABRT, core dumped)
    #
    # Measured 2026-08-01 on the B50, JIT vs AOT, same sources and the same
    # libggml-sycl.so: JIT aborts at test 6 of 8; AOT passes 8 of 8. The cause
    # is the mismatch, not JIT as such. These targets link libggml-sycl, whose
    # device images are AOT, while their own would be JIT -- and a device symbol
    # defined in one image is not resolvable from the other. Every target here
    # links that library, so the whole set has to match it.
    #
    # This is also a live hazard in 7881f453d, which relocated two of these
    # tests JIT-only and recorded "NOT YET VERIFIED: neither target has been
    # compiled in this configuration and neither has been run". The
    # configuration does not work.
    set(SYCL_UNIFIED_KERNEL_TEST_OPTIONS ${XMX_TEST_SYCL_OPTIONS})
    set(SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS
        ${XMX_TEST_SYCL_OPTIONS}
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g21 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g31 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=spir64 -spirv-ext=+SPV_INTEL_split_barrier"
    )

    # Test 1: XMX Hardware Detection Tests
    # This test is standalone and only needs xmx-esimd-common.hpp
    add_executable(test-xmx-hardware-detect
        tests/test-xmx-hardware-detect.cpp
    )
    target_include_directories(test-xmx-hardware-detect PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-hardware-detect PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-xmx-hardware-detect PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-xmx-hardware-detect PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-hardware-detect PRIVATE IntelSYCL::SYCL_CXX)
    endif()

    # Test 2: XMX ESIMD Basic Operations Tests
    # This test is standalone and only needs xmx-esimd-common.hpp
    add_executable(test-xmx-esimd-basic
        tests/test-xmx-esimd-basic.cpp
    )
    target_include_directories(test-xmx-esimd-basic PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-esimd-basic PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-xmx-esimd-basic PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-xmx-esimd-basic PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-esimd-basic PRIVATE IntelSYCL::SYCL_CXX)
    endif()

    # Test 6: XMX MoE MXFP4 Fused Kernel Tests
    # Tests the fused MXFP4 MoE GEMM kernel with E8M0 exponents and kvalues LUT
    add_executable(test-xmx-moe-mxfp4
        tests/test-xmx-moe-mxfp4.cpp
    )
    target_include_directories(test-xmx-moe-mxfp4 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-moe-mxfp4 PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-xmx-moe-mxfp4 PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-xmx-moe-mxfp4 PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    target_link_libraries(test-xmx-moe-mxfp4 PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-moe-mxfp4 PRIVATE IntelSYCL::SYCL_CXX)
    endif()

    # Register tests with CTest
    include(CTest)
    add_test(NAME xmx-hardware-detect COMMAND test-xmx-hardware-detect)
    add_test(NAME xmx-esimd-basic COMMAND test-xmx-esimd-basic)
    add_test(NAME xmx-moe-mxfp4 COMMAND test-xmx-moe-mxfp4)

    # Test: MoE MXFP4 DP4A vs Scalar Correctness
    # Verifies that DP4A-accelerated MXFP4 dot product matches scalar FP32 reference
    # within Q8_1 quantization tolerance bounds
    add_executable(test-moe-mxfp4-dp4a
        tests/test-moe-mxfp4-dp4a.cpp
    )
    target_include_directories(test-moe-mxfp4-dp4a PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-moe-mxfp4-dp4a PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-moe-mxfp4-dp4a PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-moe-mxfp4-dp4a PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    if (IntelSYCL_FOUND)
        target_link_libraries(test-moe-mxfp4-dp4a PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME moe-mxfp4-dp4a COMMAND test-moe-mxfp4-dp4a)

    # Test: MXFP4 vectorized per-block dequant equivalence (Track A Task 1)
    # Host-only: compares dequant_mxfp4_block_half8 to the scalar
    # dequant_mxfp4_half byte-exact across 256 qs patterns x 8 exponents.
    add_executable(test-mxfp4-vector-dequant
        tests/test-mxfp4-vector-dequant.cpp
    )
    target_include_directories(test-mxfp4-vector-dequant PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-mxfp4-vector-dequant PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-mxfp4-vector-dequant PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-mxfp4-vector-dequant PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    if (IntelSYCL_FOUND)
        target_link_libraries(test-mxfp4-vector-dequant PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME mxfp4-vector-dequant COMMAND test-mxfp4-vector-dequant)

    # Set test properties
    set_tests_properties(xmx-hardware-detect xmx-esimd-basic xmx-moe-mxfp4 moe-mxfp4-dp4a mxfp4-vector-dequant PROPERTIES
        LABELS "sycl;xmx"
        TIMEOUT 120
    )

    # These four exit 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).  Listed
    # separately from the block above rather than folded into it because
    # mxfp4-vector-dequant is host-only -- it never returns 77, so claiming it can
    # would be documenting a path that does not exist.
    set_tests_properties(xmx-hardware-detect xmx-esimd-basic xmx-moe-mxfp4 moe-mxfp4-dp4a PROPERTIES
        SKIP_RETURN_CODE 77
    )

    # MoE MXFP4 tests need longer timeout for large matrix tests
    set_tests_properties(xmx-moe-mxfp4 PROPERTIES
        TIMEOUT 300
    )

    # Test 7 (MMQ XMX Dispatch Integration) used to be registered here. Moved
    # outside this guard (see the "un-guarded" section after the endif) because
    # GGML_SYCL_BUILD_XMX_TESTS defaults OFF, so it never built -- same pattern
    # as Test 14/15 above and llama.cpp-5exz generally (llama.cpp-9c0s).

    # Test 8: Unified Kernel Tests
    # Tests the unified matmul kernel architecture with Q4_0 support
    add_executable(test-unified-kernel
        tests/test-unified-kernel.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-unified-kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-unified-kernel PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-unified-kernel PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-unified-kernel PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-unified-kernel PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-unified-kernel PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME unified-kernel COMMAND test-unified-kernel)
    set_tests_properties(unified-kernel PROPERTIES
        LABELS "sycl;unified;matmul"
        TIMEOUT 180
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # Test 9: XMX Compute Path Tests
    # Tests the XMX dpas compute path using joint_matrix extensions
    add_executable(test-xmx-compute
        tests/test-xmx-compute.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-xmx-compute PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-compute PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-xmx-compute PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-xmx-compute PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-xmx-compute PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-compute PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME xmx-compute COMMAND test-xmx-compute)
    set_tests_properties(xmx-compute PROPERTIES
        LABELS "sycl;xmx;unified;matmul"
        TIMEOUT 300
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # Test 10: XMX Default Enable Tests
    # Tests that XMX is enabled by default and uses XMXCapabilities
    add_executable(test-xmx-default-enable
        tests/test-xmx-default-enable.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-xmx-default-enable PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-default-enable PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-xmx-default-enable PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-xmx-default-enable PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-xmx-default-enable PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-default-enable PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME xmx-default-enable COMMAND test-xmx-default-enable)
    set_tests_properties(xmx-default-enable PROPERTIES
        LABELS "sycl;xmx;unified;default"
        TIMEOUT 120
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # Test 11: XMX Optimization Tests (TDD)
    # Tests double-buffering optimization for XMX kernel
    add_executable(test-xmx-optimization
        tests/test-xmx-optimization.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-xmx-optimization PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-optimization PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-xmx-optimization PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-xmx-optimization PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-xmx-optimization PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-optimization PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME xmx-optimization COMMAND test-xmx-optimization)
    set_tests_properties(xmx-optimization PROPERTIES
        LABELS "sycl;xmx;unified;optimization;tdd"
        TIMEOUT 300
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # Test 12: XMXConfig struct unit tests
    # Tests hardware-queried dimensions for ESIMD dpas kernel configuration
    add_executable(test-xmx-config
        tests/test-xmx-config.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-xmx-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-xmx-config PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-xmx-config PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-xmx-config PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-xmx-config PRIVATE ggml-sycl ggml-base ggml)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-xmx-config PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME xmx-config COMMAND test-xmx-config)
    set_tests_properties(xmx-config PROPERTIES
        LABELS "sycl;xmx;unified;config"
        TIMEOUT 60
    )

    # Test 13: ESIMD Vectorized Dequantization Tests
    # Tests vectorized Q4_0 and Q8_0 dequantization for ESIMD dpas kernels
    add_executable(test-esimd-vectorized-dequant
        tests/test-esimd-vectorized-dequant.cpp
    )
    target_include_directories(test-esimd-vectorized-dequant PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-esimd-vectorized-dequant PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_link_options(test-esimd-vectorized-dequant PRIVATE ${XMX_TEST_SYCL_OPTIONS})
    target_compile_definitions(test-esimd-vectorized-dequant PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    if (IntelSYCL_FOUND)
        target_link_libraries(test-esimd-vectorized-dequant PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME esimd-vectorized-dequant COMMAND test-esimd-vectorized-dequant)
    set_tests_properties(esimd-vectorized-dequant PROPERTIES
        LABELS "sycl;xmx;esimd;dequant"
        TIMEOUT 120
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # NOTE: Test 14 (kernel-dispatch) and Test 15 (sycl-dispatch-tuning) used to
    # be registered here.  Both were moved outside this guard (see the
    # "un-guarded" section after the endif) because GGML_SYCL_BUILD_XMX_TESTS
    # defaults OFF, so neither ever built -- llama.cpp-5exz.

    # Test 16: ESIMD SLM Prefetch Optimization Tests (Task llama.cpp-attk)
    # Tests LSC prefetch with cache hints for memory/compute overlap
    add_executable(test-esimd-prefetch
        tests/test-esimd-prefetch.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-esimd-prefetch PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-esimd-prefetch PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-esimd-prefetch PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    # XMX_TEST_STANDALONE stays: that one is xmx-esimd-common.hpp's own switch
    # and is unrelated to the retired UNIFIED_KERNEL_TEST_STANDALONE.
    target_compile_definitions(test-esimd-prefetch PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        XMX_TEST_STANDALONE=1
    )
    target_link_libraries(test-esimd-prefetch PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-esimd-prefetch PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME esimd-prefetch COMMAND test-esimd-prefetch)
    set_tests_properties(esimd-prefetch PROPERTIES
        LABELS "sycl;xmx;esimd;prefetch;lsc"
        TIMEOUT 180
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77
    )

    # NOTE: the unified-cache / mem_handle / allocator suite used to be
    # registered here -- unified-cache-fast-path, unified-cache-bugs,
    # sycl-layout-choice, sycl-kv-view-resolution, mem-handle-eviction,
    # mem-handle-wrong-device, mem-ops and sycl-runtime-alloc.  None of them is
    # an XMX or ESIMD test and none compiles device-kernel code of its own, yet
    # all sat behind GGML_SYCL_BUILD_XMX_TESTS, which defaults OFF -- so the one
    # subsystem this fork's core design constraint governs had no running tests
    # at all.  They are registered after the endif now; see llama.cpp-5exz.

    # Test 18: UnifiedKernel Operation Tests (TDD)
    # Tests RMS norm and SiLU mul operations for persistent kernel
    #
    # ⚠️ These two are the ONLY tests of the twelve named in llama.cpp-5exz that
    # are still here, and it is a measured result rather than a judgement call.
    # They were moved outside the guard in 7881f453d and the build FAILED, so
    # they were moved back in de1c62fa0.
    #
    # TWO independent breakages, neither caused by the move (llama.cpp-9c0s).
    # ONE of them is now fixed:
    #
    #   1. FIXED.  unified-kernel.cpp could not be compiled standalone at all,
    #      which broke every target here including those whose own source was
    #      fine.  The cause was not stub drift but a false premise -- see the
    #      UNIFIED_KERNEL_TEST_STANDALONE note at the top of this guard.  All
    #      eight unified-kernel.cpp targets now link ggml-sycl instead.
    #
    #   2. REPAIRED by llama.cpp-u2mz -- but NOT YET BUILT, see the warning
    #      below.  tests/test-unified-kernel-persistent.cpp had rotted against
    #      the production API.  The drift, and its repair, were both narrower
    #      than this comment used to claim:
    #
    #        - "no member named 'type_size' in 'StridedCopyMeta'" -- real.  The
    #          struct (unified-kernel.hpp:295-302) carries src_type/dst_type and
    #          src_size/dst_size instead; the test now sets all four, matching
    #          how ggml-sycl.cpp:90755-90758 fills it.
    #        - "no member named 'pad'" -- WRONG for StridedCopyMeta and right
    #          only there.  SetRowsMeta DOES have `pad`, so the two `meta.pad`
    #          writes on that struct were always legal; only the StridedCopyMeta
    #          one was not.
    #        - five pointer-vs-const-reference mismatches -- real, and the fix
    #          is NOT to dereference host-side.  The contract changed direction:
    #          add_set_rows/add_strided_copy now COPY the meta into the
    #          OperationDescriptor (`op.set_rows_meta = meta;
    #          op.has_embedded_meta = true;` at unified-kernel.cpp:8600 and
    #          :8624), so the test passes its host struct and the three
    #          sycl::malloc_device<*Meta> staging buffers are simply gone.
    #
    #      The EXTERNAL ggml_sycl_test_extract_layer_index claim was FALSE and
    #      is retracted.  The symbol is defined at ggml-sycl.cpp:89939 (added by
    #      2c49f9e13) and is exported from the built library -- settled against
    #      the artifact rather than the source:
    #        nm -D --defined-only build/bin/libggml-sycl.so \
    #          | grep _Z34ggml_sycl_test_extract_layer_indexPKc   # -> T
    #      The mangling matches the test's declaration, so that branch links.
    #
    # ⚠️ The repair was made in a lane that is not permitted to build, so
    # GGML_SYCL_BUILD_XMX_TESTS=ON is EXPECTED to configure and build and has
    # NOT been confirmed to.  Verify with a single target first:
    #     ./scripts/sycl-build.sh -r  (with -DGGML_SYCL_BUILD_XMX_TESTS=ON)
    #     ninja -C build test-unified-kernel-persistent
    # If it still fails, fix it forward -- do NOT comment the target out.  A
    # test deleted to make a flag green is the exact failure mode
    # llama.cpp-5exz documents.
    #
    # Target count, since three previous revisions of this comment each got it
    # wrong ("twelve of the thirteen" -- both numbers): this guard contains 14
    # add_executable calls. Count it without hardcoding line numbers, which is
    # how the earlier figures went stale:
    #     awk '/^if \(GGML_SYCL_BUILD_XMX_TESTS AND/,/^else\(\)$/' CMakeLists.txt \
    #       | grep -v '^ *#' | grep -c add_executable      # -> 14
    # (the `grep -v` matters: this comment block mentions the command it runs,
    # so counting without it returns 15 and counts this line)
    # The else() branch at the bottom of the guard registers the same 14 names as
    # DISABLED placeholders when the option is OFF; keep the two in sync.
    add_executable(test-unified-kernel-ops
        tests/test-unified-kernel-ops.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-unified-kernel-ops PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-unified-kernel-ops PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-unified-kernel-ops PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-unified-kernel-ops PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-unified-kernel-ops PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-unified-kernel-ops PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME unified-kernel-ops COMMAND test-unified-kernel-ops)
    set_tests_properties(unified-kernel-ops PROPERTIES
        LABELS "sycl;unified;ops;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 180
    )

    # Test 19: UnifiedKernel Persistent Execution Integration Tests
    # Tests the persistent plan-build-execute workflow. See the note above.
    add_executable(test-unified-kernel-persistent
        tests/test-unified-kernel-persistent.cpp
        unified-kernel.cpp
    )
    target_include_directories(test-unified-kernel-persistent PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(test-unified-kernel-persistent PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_OPTIONS})
    target_link_options(test-unified-kernel-persistent PRIVATE ${SYCL_UNIFIED_KERNEL_TEST_LINK_OPTIONS})
    target_compile_definitions(test-unified-kernel-persistent PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-unified-kernel-persistent PRIVATE ggml-base ggml ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-unified-kernel-persistent PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME unified-kernel-persistent COMMAND test-unified-kernel-persistent)
    set_tests_properties(unified-kernel-persistent PROPERTIES
        LABELS "sycl;unified;persistent;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 300
    )
else()
    # llama.cpp-u2mz: make the ABSENCE of these fourteen tests VISIBLE.
    #
    # With the option OFF -- the default, and therefore what every sweep on this
    # machine actually configures -- none of the targets above is created, so
    # none of their ctest names exists. `ctest -R xmx-config` then prints
    # "No tests were found" and EXITS 0, which is indistinguishable from a pass;
    # that is the first trap named in this ticket, and it was live on all
    # fourteen names.
    #
    # ctest cannot be made to fail on a zero-match, so the fix is to make the
    # match non-zero: register each name as a DISABLED placeholder. ctest then
    # lists it (`ctest -N -R xmx-config` prints it) and reports it under
    # "The following tests did not run: ... (Disabled)" instead of silently
    # finding nothing. A DISABLED test's COMMAND is never executed, so it is safe
    # that these name a `cmake -E echo` rather than a binary, and they add
    # nothing to the runtime of any sweep.
    #
    # KEEP THIS LIST IN SYNC with the add_test(NAME ...) calls in the guard
    # above. Machine-checkable -- the two sides must print the same 14 names:
    #   awk '/^if \(GGML_SYCL_BUILD_XMX_TESTS AND/,/^else\(\)$/' CMakeLists.txt \
    #     | grep -oP 'add_test\(NAME \K\S+' | sort
    #   awk '/^else\(\)$/,/^endif\(\)$/' CMakeLists.txt \
    #     | grep -oP '^    +\K[a-z0-9-]+$' | sort
    foreach(_xmx_absent_test
        xmx-hardware-detect
        xmx-esimd-basic
        xmx-moe-mxfp4
        moe-mxfp4-dp4a
        mxfp4-vector-dequant
        unified-kernel
        xmx-compute
        xmx-default-enable
        xmx-optimization
        xmx-config
        esimd-vectorized-dequant
        esimd-prefetch
        unified-kernel-ops
        unified-kernel-persistent
    )
        # The guard is `GGML_SYCL_BUILD_XMX_TESTS AND GGML_SYCL_TARGET STREQUAL
        # "INTEL" AND NOT GGML_BACKEND_DL`, so name all three conditions -- on a
        # non-Intel SYCL target the option alone is not enough, and under
        # GGML_BACKEND_DL=ON no setting of the other two builds these at all
        # (ggml-sycl is then a MODULE library that cannot be linked into a test
        # executable -- llama.cpp-yg0d).
        add_test(NAME ${_xmx_absent_test}
            COMMAND ${CMAKE_COMMAND} -E echo
                    "not built: needs -DGGML_SYCL_BUILD_XMX_TESTS=ON and GGML_SYCL_TARGET=INTEL and GGML_BACKEND_DL=OFF")
        set_tests_properties(${_xmx_absent_test} PROPERTIES
            DISABLED TRUE
            LABELS "sycl;xmx;not-built")
    endforeach()
endif()

# =============================================================================
# Un-guarded SYCL tests
#
# Everything below this point is registered OUTSIDE the
# GGML_SYCL_BUILD_XMX_TESTS guard above, which defaults OFF.  A test registered
# inside that guard is not merely skipped -- its target is never created, so it
# does not appear in the ctest registry at all, and `ctest -R <name>` reports
# success because it matched zero tests.  That is llama.cpp-5exz.
#
# Two rules for anything added here.
#
# 1. Compile options.  XMX_TEST_SYCL_OPTIONS is defined INSIDE the guard and is
#    unavailable here.  A test with no device kernel code of its own needs only
#    `-fsycl -Wno-narrowing` to link against the prebuilt ggml-sycl library --
#    not the AOT target list -- so use SYCL_LINK_ONLY_TEST_OPTIONS below.  A
#    test that really does compile device kernels (i.e. that pulls in
#    unified-kernel.cpp) belongs inside the guard.
#
# 2. LABELS.  CLAUDE.md's throttled sweep runs
#    `-LE 'residency|mem-handle|cache'`, and -LE is a SUBSTRING regex over the
#    labels.  A label containing any of those three words excludes the test
#    from the only sweep that would run it -- guarded out of the build, then
#    filtered out of the run, two independent layers of invisibility.  So a
#    label here must avoid those substrings unless the test is genuinely a
#    member of the GPU-allocating OOM-hazard family (note "unified-cache"
#    contains "cache" and would be excluded; use "unified").
#
# ENVIRONMENT pins ONEAPI_DEVICE_SELECTOR=level_zero:1 (the B50 validation
# card) on every test here that touches a device.  This is load-bearing, not
# decoration: test-unified-cache-bugs setenv()s itself to level_zero:0 -- the
# B70 benchmark card -- when nothing is set, so an unpinned `ctest` would
# perturb a benchmark in progress.
# =============================================================================

set(SYCL_LINK_ONLY_TEST_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)

# test-kernel-dispatch was DELETED by llama.cpp-u2mz. It defined its own
# `namespace ggml_sycl_unified_test` copy of KernelPath, XMXConfig,
# get_esimd_min_batch() and select_kernel_path() -- "mirror the definitions
# without SYCL dependencies" -- included no project header and linked nothing,
# and the mirror had already drifted: production select_kernel_path() grew an
# ESIMD_LARGE_TILE path (unified-kernel.cpp:4148) the copy did not model, so it
# was green while disagreeing with the code it was named after.
#
# The real thing IS testable, and a replacement is worth writing: both
# select_kernel_path() and get_esimd_min_batch() are `inline` in
# unified-kernel.hpp (:1172 and :875), so a test that includes that header calls
# the production definitions -- it needs -fsycl and the SYCL include dir, which
# this target deliberately lacked, but no extra link dependency.

# Winner-string -> kernel mapping for the dispatch-tuning JSON loader:
# unified_matmul, mmvq_coalesced/mmvq_soa, onednn_*, mmq_soa (llama.cpp-bqtu,
# llama.cpp-la7d), plus a multi-entry case that loads one JSON with several
# distinct (type,m,n,k) keys into one cache and asserts lookup discriminates
# between them (llama.cpp-la7d). Host-only. The repo-root
# tests/test-dispatch-tuning.cpp twin was an unregistered duplicate and is
# gone (llama.cpp-la7d).
add_executable(test-sycl-dispatch-tuning
    tests/test-dispatch-tuning.cpp
    dispatch-tuning.cpp
)
target_include_directories(test-sycl-dispatch-tuning PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-sycl-dispatch-tuning PRIVATE ggml)
add_test(NAME sycl-dispatch-tuning COMMAND test-sycl-dispatch-tuning)
set_tests_properties(sycl-dispatch-tuning PROPERTIES
    LABELS "sycl;dispatch;tuning"
    TIMEOUT 60
)

# KV per-layer slice sizing (llama.cpp-2120): the buffer must be divided by the
# layers that actually HOLD KV, not by the model's total layer count.  Pure
# arithmetic over the real kv_tier_manager -- no device, no allocation, so it is
# safe at any parallelism and safe in a subagent.  It compiles kv-tier-manager.cpp
# directly and stubs only unified_cache_get_layer_vram_bytes(), so it exercises
# the shipped class rather than a mock of it.
#
# It needs -fsycl solely because unified-cache.hpp (for placement_plan) pulls in
# SYCL headers; there is no device kernel here, hence
# SYCL_LINK_ONLY_TEST_OPTIONS per rule 1 above.  ggml-base alone satisfies the
# link (ggml_log_internal); linking ggml would also pull libggml-sycl.so, whose
# own copy of unified_cache_get_layer_vram_bytes would collide with the stub.
#
# NAME: deliberately not "kv-tier-manager".  ctest -R/-E take UNANCHORED
# regexes, so a gate named after the thing it guards lands inside any
# pre-existing exclusion of that name.  Checked against the exclusions in force:
# .github/workflows/* exclude "test-llama-archs", "tokenizer" and
# "test-backend-ops"; CLAUDE.md's throttled sweep excludes labels matching
# residency|mem-handle|cache.  "sycl-kv-slice-sizing" and its labels below hit
# none of them.
add_executable(test-kv-slice-sizing
    tests/test-kv-slice-sizing.cpp
    kv-tier-manager.cpp
)
target_include_directories(test-kv-slice-sizing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-kv-slice-sizing PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-kv-slice-sizing PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-kv-slice-sizing PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-kv-slice-sizing PRIVATE ggml-base)
add_test(NAME sycl-kv-slice-sizing COMMAND test-kv-slice-sizing)
set_tests_properties(sycl-kv-slice-sizing PROPERTIES
    # No ONEAPI_DEVICE_SELECTOR: this test never creates a queue.  LD_LIBRARY_PATH
    # is still needed -- the binary links the SYCL runtime because of the headers.
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    LABELS "sycl;kv;sizing;hostonly"
    TIMEOUT 60
)

# llama.cpp-2jim: the compute-extra recycling pool (compute-extra-recycle.hpp) that lets a COMPUTE buffer's reset park
# its stale per-tensor extras and the next rebuild adopt them, driven on the host with buffer_reset's generation rule:
# key separation, adopt-once, no creation in an alternating-shape steady state, every extra released exactly once and
# at most three graphs held. Header-only and free of SYCL: plain C++, no queue, no device, no model, so it is safe at
# any parallelism and safe in a subagent.
add_executable(test-sycl-compute-extra-recycle
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-compute-extra-recycle.cpp
)
target_include_directories(test-sycl-compute-extra-recycle PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
set_target_properties(test-sycl-compute-extra-recycle PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-compute-extra-recycle COMMAND test-sycl-compute-extra-recycle)
set_tests_properties(sycl-compute-extra-recycle PROPERTIES
    LABELS "sycl;alloc;hostonly"
    TIMEOUT 60
)

# llama.cpp-9qjy: the native BF16-weight MUL_MAT kernels (mul-mat-bf16.hpp) and
# the shape contract that admits them, checked against a double-precision
# reference. The kernels are header-only and need no backend state, so the test
# compiles them directly (device code, JIT spir64: SYCL_LINK_ONLY_TEST_OPTIONS
# without the AOT list is enough) and links ggml-base alone for the BF16
# converters. It allocates a few MB of USM on whatever device the selector
# picks and runs for seconds: the registration pins opencl:cpu so it never
# touches a GPU; run the binary under a GPU selector to check the same kernels
# there. NAME carries none of the substrings the throttled sweep excludes
# (residency|mem-handle|cache), and neither do the labels.
add_executable(test-sycl-bf16-mul-mat
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-bf16-mul-mat.cpp
)
target_include_directories(test-sycl-bf16-mul-mat PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-bf16-mul-mat PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-bf16-mul-mat PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-bf16-mul-mat PRIVATE ggml-base)
set_target_properties(test-sycl-bf16-mul-mat PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-bf16-mul-mat COMMAND test-sycl-bf16-mul-mat)
set_tests_properties(sycl-bf16-mul-mat PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};ONEAPI_DEVICE_SELECTOR=opencl:cpu"
    LABELS "sycl;bf16;kernel;hostonly"
    TIMEOUT 300
)

# DSV4_HC_PRE/COMB/POST and LIGHTNING_INDEXER kernels against an independent double-precision oracle, and TOP_K_MASK
# against a bit-exact one, so a kernel that diverges from its op fails before it reaches a model. Host-only: the kernels
# run on the opencl:cpu device, so no GPU, no model and no unified cache is touched. The kernels are header-only
# (dsv4-hc-kernels.hpp, lightning-indexer-kernel.hpp, top-k-mask-kernel.hpp) and the test compiles the SAME headers
# dsv4-hc.cpp / lightning-indexer.cpp / top-k-mask.cpp launch; it links ggml-base only, for the reference quantizers
# that build the indexer's K and the f16 conversion of the top-k mask's cells. -fsycl without an AOT target list: the
# device image is JIT compiled for opencl:cpu. Pinned to opencl:cpu so an unpinned ctest never enumerates the iGPU.
add_executable(test-sycl-dsv4-hc-kernels
    tests/test-dsv4-hc-kernels.cpp
)
target_include_directories(test-sycl-dsv4-hc-kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-dsv4-hc-kernels PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-dsv4-hc-kernels PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-dsv4-hc-kernels PRIVATE ggml-base)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-dsv4-hc-kernels PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-dsv4-hc-kernels PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-dsv4-hc-kernels COMMAND test-sycl-dsv4-hc-kernels)
set_tests_properties(sycl-dsv4-hc-kernels PROPERTIES
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # exits 77 when no opencl:cpu device is visible; without this ctest renders the skip as FAILED
    SKIP_RETURN_CODE 77
    LABELS "sycl;dsv4;hostonly"
    TIMEOUT 300
)

# llama.cpp-i7kf: the SYCL "ggml_internal_top_k_rows" (the row lists of the Qwen4 decode room) against the CPU op, bit
# for bit. --rule runs the per-entry rule by a host loop and creates no SYCL object; without it the kernel runs on the
# opencl:cpu device. Same link-only options as the test above.
add_executable(test-sycl-top-k-rows
    tests/test-sycl-top-k-rows.cpp
)
target_include_directories(test-sycl-top-k-rows PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-top-k-rows PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-top-k-rows PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-top-k-rows PRIVATE ggml-base ggml-cpu)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-top-k-rows PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-top-k-rows PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-top-k-rows-rule COMMAND test-sycl-top-k-rows --rule)
add_test(NAME sycl-top-k-rows COMMAND test-sycl-top-k-rows)
set_tests_properties(sycl-top-k-rows-rule sycl-top-k-rows PROPERTIES
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # the kernel run exits 77 when no opencl:cpu device is visible
    SKIP_RETURN_CODE 77
    LABELS "sycl;hostonly"
    TIMEOUT 300
)

# llama.cpp-f04t: the linear kernel ggml_sycl_op_unary uses for a contiguous src and dst gives the same bits as the
# strided generic kernel, for every op that goes through it, F32 and F16. The kernels and functors are header-only
# (unary-op-kernels.hpp), so the test compiles the SAME code element_wise.cpp launches. It allocates a few MB of USM on
# one device and loads no model; no ggml library is linked. Pinned to the B50 like the other device tests here; exit 77
# (ctest SKIP) when no GPU is visible. `test-sycl-unary-contiguous --timing` is the manual A/B, not a ctest.
add_executable(test-sycl-unary-contiguous
    tests/test-unary-contiguous.cpp
)
target_include_directories(test-sycl-unary-contiguous PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-unary-contiguous PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-unary-contiguous PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-unary-contiguous PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-unary-contiguous PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-unary-contiguous COMMAND test-sycl-unary-contiguous)
set_tests_properties(sycl-unary-contiguous PROPERTIES
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    LABELS "sycl;elementwise;device"
    TIMEOUT 600
)

# llama.cpp-3aos: per-layer KV sizing (placement_kv_info::kv_bytes_for_layer(),
# placement_plan::kv_size_for_layer()) -- Gemma 4 E4B's heterogeneous SWA/
# full/shared-KV layers and n_seq_max scaling for --parallel > 1. Same shape
# as test-kv-slice-sizing above: needs -fsycl only because unified-cache.hpp
# pulls in SYCL headers, no device kernel and no queue, so
# SYCL_LINK_ONLY_TEST_OPTIONS + ggml-base alone. placement_kv_info/
# placement_plan's methods under test are inline in the header; kv-tier-
# manager.cpp is compiled in (llama.cpp-7yv9) because the test also drives
# the real kv_tier_manager::configure_from_plan() that turns those per-layer
# sizes into allocations, stubbing unified_cache_get_layer_vram_bytes() the
# same way test-kv-slice-sizing does.
add_executable(test-sycl-kv-layer-sizing
    tests/test-sycl-kv-layer-sizing.cpp
    kv-tier-manager.cpp
    kv-runtime-demotion.cpp
)
target_include_directories(test-sycl-kv-layer-sizing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-kv-layer-sizing PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-kv-layer-sizing PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-kv-layer-sizing PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-kv-layer-sizing PRIVATE ggml-base)
add_test(NAME sycl-kv-layer-sizing COMMAND test-sycl-kv-layer-sizing)
set_tests_properties(sycl-kv-layer-sizing PROPERTIES
    # No ONEAPI_DEVICE_SELECTOR: this test never creates a queue.  LD_LIBRARY_PATH
    # is still needed -- the binary links the SYCL runtime because of the headers.
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # llama.cpp-3aos: "hostonly" (no hyphen) matches the sibling
    # sycl-kv-slice-sizing's own spelling.
    LABELS "sycl;kv;sizing;hostonly"
    TIMEOUT 60
)

# llama.cpp-5efe C4 (part b): the indexer cache counts toward a demoted layer's host-KV demand.  The real
# placement_plan::kv_demand_for_layer() and the real plan_runtime_kv_demotion(); no device, no queue.  Same
# arrangement as test-sycl-kv-layer-sizing above (header-only plan, no libggml-sycl).
add_executable(test-sycl-kv-demand-idx
    tests/test-sycl-kv-demand-idx.cpp
    kv-runtime-demotion.cpp
)
target_include_directories(test-sycl-kv-demand-idx PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-kv-demand-idx PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-kv-demand-idx PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-kv-demand-idx PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-kv-demand-idx PRIVATE ggml-base)
add_test(NAME sycl-kv-demand-idx COMMAND test-sycl-kv-demand-idx)
set_tests_properties(sycl-kv-demand-idx PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    LABELS "sycl;host;kv;hostonly"
    TIMEOUT 60
)

# llama.cpp-5efe C4 (part c): the planner's host-weight accounting is split by host backing.  The real placement_plan
# (charge_host_weight, the four terms, update_expert_placement); header-only plan, so no libggml-sycl, like
# test-sycl-kv-demand-idx above.
add_executable(test-sycl-host-backing-accounting
    tests/test-sycl-host-backing-accounting.cpp
)
target_include_directories(test-sycl-host-backing-accounting PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-host-backing-accounting PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-host-backing-accounting PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-host-backing-accounting PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-host-backing-accounting PRIVATE ggml-base)
add_test(NAME sycl-host-backing-accounting COMMAND test-sycl-host-backing-accounting)
set_tests_properties(sycl-host-backing-accounting PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    LABELS "sycl;host;placement;hostonly"
    TIMEOUT 60
)

# llama.cpp-5efe C4 (part b): a stream_dma refusal of a file-mapped source is terminal in get_rows' slice loop (the real
# loop over a fake stream_dma) and the registry predicate stream_dma reads.  getrows-dma-retry.hpp and alloc-registry.hpp
# are header-only and SYCL-free, so this target builds without -fsycl or ggml-base, like test-kv-runtime-demotion below.
add_executable(test-sycl-getrows-refusal-terminal
    tests/test-sycl-getrows-refusal-terminal.cpp
)
target_include_directories(test-sycl-getrows-refusal-terminal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-getrows-refusal-terminal COMMAND test-sycl-getrows-refusal-terminal)
set_tests_properties(sycl-getrows-refusal-terminal PROPERTIES
    LABELS "sycl;host;getrows;hostonly"
    TIMEOUT 60
)

# Runtime KV demotion decision (llama.cpp-uize/llama.cpp-3px1).  Deliberately a
# pure host-linkable TU with no include of unified-cache.hpp (the c-8lff siting
# lesson: an enum placed in unified-cache.hpp "would not have linked" for a
# host-only harness).  Same arrangement as test-zone-sizing (CMakeLists.txt
# :4320-4350), same reason -- the TU includes no SYCL header, so this target
# needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor ggml-base and builds in
# seconds. kv-runtime-demotion.cpp is ALSO globbed into libggml-sycl (the
# file(GLOB) at :83) and compiled there with -fsycl like every other backend
# TU -- that is the production build Task 5 links against, this target is the
# host-only one.
# Staying SYCL-header-free is therefore a live constraint, not incidental: any
# future #include of a SYCL/unified-cache header here would still compile in
# the production TU but break this test's build.
add_executable(test-kv-runtime-demotion
    tests/test-kv-runtime-demotion.cpp
    kv-runtime-demotion.cpp
)
target_include_directories(test-kv-runtime-demotion PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-kv-runtime-demotion COMMAND test-kv-runtime-demotion)
set_tests_properties(sycl-kv-runtime-demotion PROPERTIES
    LABELS "sycl;kv;demotion;hostonly"
    TIMEOUT 60
)

# KV region registry, scope and guard (llama.cpp-moua L3c) and the decode room's
# slot table: header-only (kv-region-registry.hpp, kv-decode-room-slots.hpp),
# SYCL-free like test-kv-runtime-demotion above, so it
# needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor ggml-base. The tests run threads
# (the scope is thread_local, the lock witness is per thread), hence Threads.
add_executable(test-kv-region-registry
    tests/test-kv-region-registry.cpp
)
target_include_directories(test-kv-region-registry PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
find_package(Threads REQUIRED)
target_link_libraries(test-kv-region-registry PRIVATE Threads::Threads)
add_test(NAME sycl-kv-region-registry COMMAND test-kv-region-registry)
set_tests_properties(sycl-kv-region-registry PROPERTIES
    LABELS "sycl;kv;hostonly"
    TIMEOUT 60
)

# The chunk lease holder table (chunk-lease-holders.hpp), which GGML_SYCL_LEASE_HOLDERS=1 uses to name the code that
# holds each VRAM arena chunk lease: header-only and SYCL-free, so it needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor
# ggml-base. One case claims from eight threads, hence Threads.
add_executable(test-chunk-lease-holders
    tests/test-chunk-lease-holders.cpp
)
target_include_directories(test-chunk-lease-holders PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(test-chunk-lease-holders PRIVATE Threads::Threads)
add_test(NAME sycl-chunk-lease-holders COMMAND test-chunk-lease-holders)
set_tests_properties(sycl-chunk-lease-holders PROPERTIES
    LABELS "sycl;hostonly"
    TIMEOUT 60
)

# Which failed pinned staging attempts print their [STAGE-TRACE] line (stage-trace-sampling.hpp): header-only and
# SYCL-free, so it needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor ggml-base. The source contract
# tests/test-sycl-stage-trace-sampling-source.py pins that alloc_pinned_stage_handle asks it.
add_executable(test-stage-trace-sampling
    tests/test-stage-trace-sampling.cpp
)
target_include_directories(test-stage-trace-sampling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-stage-trace-sampling COMMAND test-stage-trace-sampling)
set_tests_properties(sycl-stage-trace-sampling PROPERTIES
    LABELS "sycl;hostonly"
    TIMEOUT 60
)

# The same suite under ThreadSanitizer (llama.cpp-moua L4 1a fold). Three of the
# registry's guarantees -- the slot table's shared_lock pin in claim(), the slot
# spin lock's acquire/release ordering and the generation read under that lock --
# are visible only as data races, so a plain build passes a regression of any of
# them. The closure is the test and the headers it includes, all compiled into
# this target with -fsanitize=thread; nothing prebuilt (ggml-sycl,
# the SYCL runtime) is linked, so no un-instrumented object can hide a race.
# detect_deadlocks=0: the suite's descending-order lock controls are deliberate
# lock-order inversions, which TSan's deadlock detector would report on a clean
# tree. Data races stay fatal (halt_on_error, exitcode 66).
# Registered only when the compiler can build and link a threaded TSan program;
# otherwise nothing is registered (a vacuous pass would read as coverage).
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-fsanitize=thread")
set(CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=thread")
set(CMAKE_REQUIRED_LIBRARIES Threads::Threads)
check_cxx_source_compiles("
#include <thread>
int main() { int x = 0; std::thread t([&] { x = 1; }); t.join(); return x - 1; }
" GGML_SYCL_HAVE_TSAN)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
unset(CMAKE_REQUIRED_LIBRARIES)
# GGML_SANITIZE_ADDRESS / GGML_SANITIZE_THREAD add their sanitizer at directory scope
# (ggml/src/CMakeLists.txt), which the check above does not see: with either set this target
# would carry two sanitizers (or the same one twice), and ASan and TSan do not combine.
if (GGML_SYCL_HAVE_TSAN AND NOT GGML_SANITIZE_ADDRESS AND NOT GGML_SANITIZE_THREAD)
    add_executable(test-sycl-kv-region-registry-tsan
        tests/test-kv-region-registry.cpp
    )
    target_include_directories(test-sycl-kv-region-registry-tsan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    # The sanitizer runtime owns operator new here; the suite's allocation-counting case runs in the plain target.
    target_compile_definitions(test-sycl-kv-region-registry-tsan PRIVATE KV_REGISTRY_TEST_NO_ALLOC_DETECTOR)
    target_compile_options(test-sycl-kv-region-registry-tsan PRIVATE -fsanitize=thread -g -O1)
    target_link_options(test-sycl-kv-region-registry-tsan PRIVATE -fsanitize=thread)
    target_link_libraries(test-sycl-kv-region-registry-tsan PRIVATE Threads::Threads)
    add_test(NAME sycl-kv-region-registry-tsan COMMAND test-sycl-kv-region-registry-tsan)
    set_tests_properties(sycl-kv-region-registry-tsan PROPERTIES
        LABELS "sycl;kv;hostonly;tsan"
        TIMEOUT 300
        ENVIRONMENT "TSAN_OPTIONS=detect_deadlocks=0:halt_on_error=1:exitcode=66"
    )
elseif (NOT GGML_SYCL_HAVE_TSAN)
    message(STATUS "ggml-sycl: no ThreadSanitizer support in this compiler; "
                   "sycl-kv-region-registry-tsan is not registered")
else()
    message(STATUS "ggml-sycl: GGML_SANITIZE_ADDRESS or GGML_SANITIZE_THREAD is set, which already "
                   "instruments this build; sycl-kv-region-registry-tsan is not registered")
endif()

# Production geometry census (llama.cpp-moua L4 1b): kv-geometry-census.hpp reads
# one shared-zone TLSF (frontier_walk + block_census) into the geometry
# kv_region_fit consumes. Header-only and SYCL-free like the targets above; the
# test also drives tests/kv-region-test-model.hpp and pins the two readings equal.
add_executable(test-kv-geometry-census
    tests/test-kv-geometry-census.cpp
    kv-runtime-demotion.cpp
)
target_include_directories(test-kv-geometry-census PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-kv-geometry-census COMMAND test-kv-geometry-census)
set_tests_properties(sycl-kv-geometry-census PROPERTIES
    LABELS "sycl;kv;hostonly"
    TIMEOUT 60
)

# Pending-range primitive (llama.cpp-moua L4): pending-range.hpp is the
# term-filtered record/clear/retag set, the draws inside an owner's ranges, the
# keyed WEIGHT draw, replace_within's block core and the device-wide queries,
# over tlsf_allocator's allocate_at / allocate_excluding. Header-only, SYCL-free.
add_executable(test-pending-range
    tests/test-pending-range.cpp
)
target_include_directories(test-pending-range PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-pending-range COMMAND test-pending-range)
set_tests_properties(sycl-pending-range PROPERTIES
    LABELS "sycl;kv;hostonly"
    TIMEOUT 60
)

# Host-weight create-set record (llama.cpp-moua L4 1c; th32pre test 1r):
# host-create-record.hpp is the one wire converter, the thread-local pending slot
# and the stage-scoped holder. Header-only; it includes ggml-sycl.h for the wire
# struct and nothing else, so the test needs no -fsycl and links nothing but
# threads (the slot is per thread, and one arm checks that on a second thread).
add_executable(test-host-create-record
    tests/test-host-create-record.cpp
)
target_include_directories(test-host-create-record PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-host-create-record PRIVATE Threads::Threads)
add_test(NAME sycl-host-create-record COMMAND test-host-create-record)
set_tests_properties(sycl-host-create-record PROPERTIES
    LABELS "sycl;memory;planner;tdd;hostonly"
    TIMEOUT 60
)

# oneDNN PP placement answers (llama.cpp-1d0n): which devices may run oneDNN PP
# on a multi-device plan, and whether the plan may add WOQ second copies; and
# the admission predicate plus per-route batch floor (llama.cpp-je3b).
# onednn-pp-placement.hpp is header-only and SYCL-free, like the gate below.
add_executable(test-onednn-pp-placement
    tests/test-onednn-pp-placement.cpp
)
target_include_directories(test-onednn-pp-placement PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-onednn-pp-placement COMMAND test-onednn-pp-placement)
set_tests_properties(sycl-onednn-pp-placement PROPERTIES
    LABELS "sycl;onednn;hostonly"
    TIMEOUT 60
)

# The oneDNN primitive cache (gemm.hpp, llama.cpp-3rgf): an entry a caller holds outlives its replacement by another
# engine's call, and only a creation failure that says the descriptor cannot be built is remembered. It builds real
# matmul primitives on oneDNN's CPU engine under a pinned opencl:cpu selector, so no work goes to a GPU and Level Zero
# is not loaded (the OpenCL loader still lists the GPUs' render nodes).
if (NOT GGML_BACKEND_DL AND GGML_SYCL_DNNL)
    add_executable(test-sycl-onednn-primitive-cache
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-onednn-primitive-cache.cpp
    )
    target_include_directories(test-sycl-onednn-primitive-cache PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-onednn-primitive-cache PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-onednn-primitive-cache PRIVATE "-fsycl")
    target_compile_definitions(test-sycl-onednn-primitive-cache PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-onednn-primitive-cache PRIVATE ggml-sycl ggml-base DNNL::dnnl)
    add_test(NAME sycl-onednn-primitive-cache COMMAND test-sycl-onednn-primitive-cache)
    set_tests_properties(sycl-onednn-primitive-cache PROPERTIES
        LABELS "sycl;onednn;hostonly"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 60
    )
endif()

# Layer-streaming auto-activation gate (llama.cpp-40j4). Same arrangement as
# test-kv-runtime-demotion above: layer-streaming-gate.hpp is header-only and
# includes no SYCL header, so this target builds without -fsycl or ggml-base.
add_executable(test-layer-streaming-gate
    tests/test-layer-streaming-gate.cpp
)
target_include_directories(test-layer-streaming-gate PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-layer-streaming-gate COMMAND test-layer-streaming-gate)
set_tests_properties(sycl-layer-streaming-gate PROPERTIES
    LABELS "sycl;streaming;hostonly"
    TIMEOUT 60
)

# KV context room cost (llama.cpp-w013, llama.cpp-7fmt): kv-room-cost.hpp is the
# per-layer arithmetic hold_kv_context_room weighs with, plus the measured CPU
# expert rates and the split mapping. Header-only; it includes ggml.h for
# ggml_type and calls nothing in ggml-base, so the test needs no -fsycl and links
# nothing. It pins the measured GPT-OSS and Qwen3.8 shapes against the measured
# decode verdicts (ticket comments c-ncj4, c-plz8).
add_executable(test-kv-room-cost
    tests/test-kv-room-cost.cpp
)
target_include_directories(test-kv-room-cost PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
add_test(NAME sycl-kv-room-cost COMMAND test-kv-room-cost)
set_tests_properties(sycl-kv-room-cost PROPERTIES
    LABELS "sycl;kv;planner;hostonly"
    TIMEOUT 60
)

# Inkling Task 30f (llama.cpp-vuw7): Inkling's rel bias bucket rule and row lookup (fattn-rel.hpp). SYCL-free header,
# no -fsycl, links nothing. Pins the rule against the API comment in ggml.h.
add_executable(test-fattn-rel-bucket
    tests/test-fattn-rel-bucket.cpp
)
target_include_directories(test-fattn-rel-bucket PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME sycl-fattn-rel-bucket COMMAND test-fattn-rel-bucket)
set_tests_properties(sycl-fattn-rel-bucket PROPERTIES
    LABELS "sycl;fattn;hostonly"
    TIMEOUT 60
)

# llama.cpp-pdlw: the plan of the row-list flash attention (fattn-qsa-rows.hpp). SYCL-free header, no -fsycl; reads
# tensor headers only. ggml-base builds the tensors.
add_executable(test-sycl-fattn-qsa-rows-plan
    tests/test-sycl-fattn-qsa-rows-plan.cpp
)
target_include_directories(test-sycl-fattn-qsa-rows-plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-sycl-fattn-qsa-rows-plan PRIVATE ggml-base)
add_test(NAME sycl-fattn-qsa-rows-plan COMMAND test-sycl-fattn-qsa-rows-plan)
set_tests_properties(sycl-fattn-qsa-rows-plan PROPERTIES
    LABELS "sycl;fattn;hostonly"
    TIMEOUT 60
)

# llama.cpp-pdlw: the row-list flash attention on a card, against the CPU backend and the masked kernel. With --time it
# prints the kernel's median device time on the timed cases. No model; it allocates about 1 GB of device buffers, so it is
# serial and outside the default sweep (mem-handle).
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-fattn-qsa-rows
        tests/test-sycl-fattn-qsa-rows.cpp
    )
    target_include_directories(test-sycl-fattn-qsa-rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test-sycl-fattn-qsa-rows PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-sycl-fattn-qsa-rows PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_libraries(test-sycl-fattn-qsa-rows PRIVATE ggml-base ggml ggml-sycl)
    set_target_properties(test-sycl-fattn-qsa-rows PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-fattn-qsa-rows COMMAND test-sycl-fattn-qsa-rows)
    set_tests_properties(sycl-fattn-qsa-rows PROPERTIES
        LABELS "sycl;fattn;device;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
else()
    add_test(NAME sycl-fattn-qsa-rows COMMAND ${CMAKE_COMMAND} -E echo
             "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly)")
    set_tests_properties(sycl-fattn-qsa-rows PROPERTIES
        DISABLED TRUE
        LABELS "sycl;fattn;device;mem-handle;not-built")
endif()

# llama.cpp-o6kh: an NVFP4 KV cache on a card: SET_ROWS writes the CPU backend's bytes, and the row-list flash attention
# reads them. No model and a few MB of device buffers; serial and outside the default sweep (mem-handle), like the other
# row-list device test.
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-kv-nvfp4
        tests/test-sycl-kv-nvfp4.cpp
    )
    target_include_directories(test-sycl-kv-nvfp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test-sycl-kv-nvfp4 PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-sycl-kv-nvfp4 PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_libraries(test-sycl-kv-nvfp4 PRIVATE ggml-base ggml ggml-sycl)
    set_target_properties(test-sycl-kv-nvfp4 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-kv-nvfp4 COMMAND test-sycl-kv-nvfp4)
    set_tests_properties(sycl-kv-nvfp4 PROPERTIES
        LABELS "sycl;fattn;device;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
    )
else()
    add_test(NAME sycl-kv-nvfp4 COMMAND ${CMAKE_COMMAND} -E echo
             "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly)")
    set_tests_properties(sycl-kv-nvfp4 PROPERTIES
        DISABLED TRUE
        LABELS "sycl;fattn;device;mem-handle;not-built")
endif()

# llama.cpp-36j0: the MoE executor's per-layer cost. The header includes only
# ggml.h, kv-room-cost.hpp and the STL: host-only, no -fsycl, links only
# ggml-base. Pins the Qwen3.8/B70 and GPT-OSS/B50 shapes the brief measured.
add_executable(test-moe-exec-cost
    tests/test-moe-exec-cost.cpp
)
target_include_directories(test-moe-exec-cost PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-moe-exec-cost PRIVATE ggml-base)  # GGML_ASSERT in the header resolves ggml_abort
add_test(NAME sycl-moe-exec-cost COMMAND test-moe-exec-cost)
set_tests_properties(sycl-moe-exec-cost PROPERTIES
    LABELS "sycl;moe;planner;hostonly"
    TIMEOUT 60
)

# llama.cpp-36j0 Task 4: the MoE executor's knobs and its once-per-change [MOE-EXEC] log. Host-only like
# test-moe-exec-cost: the header includes moe-exec-cost.hpp and the STL, links only ggml-base.
add_executable(test-moe-exec-policy
    tests/test-moe-exec-policy.cpp
)
target_include_directories(test-moe-exec-policy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-moe-exec-policy PRIVATE ggml-base)  # GGML_ASSERT in the header resolves ggml_abort
add_test(NAME sycl-moe-exec-policy COMMAND test-moe-exec-policy)
set_tests_properties(sycl-moe-exec-policy PROPERTIES
    LABELS "sycl;moe;planner;hostonly"
    TIMEOUT 60
)

# TKV-13 (B2) step 1: the DAG-consumption check that will let the SYCL
# backend defer a pending host-computed demoted-layer attention result
# instead of blocking on it (docs/plans/2026-08-27-tkv13-b2-addendum.md
# §2, §6 step 1). attn-host-dispatch.cpp includes only ggml.h -- no
# unified-cache.hpp, no SYCL header -- so unlike test-kv-slice-sizing above
# it needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor -fsycl at all; it links
# ggml-base for real ggml_tensor/ggml_init/ggml_view_1d, exactly the
# "host-only, no -fsycl, links ggml-base" shape test-dmmv-coalesced-q4-0-oracle
# already establishes below. attn-host-dispatch.cpp is ALSO globbed into
# libggml-sycl (the file(GLOB) at :83) and compiled there with -fsycl like
# every other backend TU. It is live there: the TU hosts the dependency walk
# ggml_sycl_op_consumes_tensor uses for the MoE scatter flush. This target is
# the host-only proof of the walk.
add_executable(test-attn-host-dispatch
    tests/test-attn-host-dispatch.cpp
    attn-host-dispatch.cpp
)
target_include_directories(test-attn-host-dispatch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-attn-host-dispatch PRIVATE ggml-base)
set_target_properties(test-attn-host-dispatch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-attn-host-dispatch COMMAND test-attn-host-dispatch)
set_tests_properties(sycl-attn-host-dispatch PROPERTIES
    LABELS "sycl;attn;tkv13;hostonly"
    TIMEOUT 30
)

# Expert-deferral dependency walk (llama.cpp-ax5u): the same pure TU, driven
# with a residual-stream DAG whose path count is exponential, to pin that each
# node is expanded once per query and the answer matches an exhaustive walk.
add_executable(test-tensor-depends-on-visits
    tests/test-tensor-depends-on-visits.cpp
    attn-host-dispatch.cpp
)
target_include_directories(test-tensor-depends-on-visits PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-tensor-depends-on-visits PRIVATE ggml-base)
set_target_properties(test-tensor-depends-on-visits PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-tensor-depends-on-visits COMMAND test-tensor-depends-on-visits)
set_tests_properties(sycl-tensor-depends-on-visits PROPERTIES
    LABELS "sycl;moe;hostonly"
    TIMEOUT 30
)

# TKV-13 (B2) step 2: the dedicated persistent thread pool for demoted-layer
# attention (docs/plans/2026-08-27-tkv13-b2-addendum.md §2, §6 step 2). Its
# own class -- NOT a CpuExpertPool generalization (owner ruling 2026-08-27,
# llama.cpp-sbky). Needs -fsycl because attn-host-pool.hpp includes
# common.hpp for the sycl::queue type (SYCL_LINK_ONLY_TEST_OPTIONS per rule 1
# above -- no device kernel code of its own), and links ggml-sycl for
# ggml_sycl_is_shutting_down() (unified-cache.cpp) exactly like
# CpuExpertPool's own destructor guard.
#
# The test constructs its queue with sycl::cpu_selector_v, not a level_zero
# selector -- it exercises only thread/queue-lifecycle logic (init/submit/
# shutdown), never a device kernel or device allocation -- so it deliberately
# carries NO ONEAPI_DEVICE_SELECTOR override: pinning to level_zero here would
# ask the CPU selector to find a CPU device on a backend that doesn't expose
# one and break the test outright. LD_LIBRARY_PATH is still required -- the
# binary links the SYCL runtime because of the headers.
# llama.cpp-9goq: `NOT GGML_BACKEND_DL` is load-bearing, same reason as the
# XMX-test guard above (llama.cpp-yg0d) -- under -DGGML_BACKEND_DL=ON
# ggml-sycl is a MODULE library and CMake hard-errors on
# target_link_libraries(<test> ... ggml-sycl): "Target 'ggml-sycl' of type
# MODULE_LIBRARY may not be linked into another target". This test needs the
# real compiled attn-host-pool.cpp/unified-cache.cpp object code (it calls
# ggml_sycl_is_shutting_down()), so unlike a header-only fixture it cannot
# dodge the MODULE restriction by simply omitting the link -- it must either
# link the ordinary module (DL=OFF only) or be disabled under DL. A disabled
# placeholder ctest entry is registered in the `else()` branch rather than
# leaving the name unregistered, because a guard that removes the add_test()
# call entirely makes `ctest -R <name>` report success by matching zero
# tests (llama.cpp-5exz, documented above for the XMX family).
if (NOT GGML_BACKEND_DL)
    add_executable(test-attn-host-pool
        tests/test-attn-host-pool.cpp
        attn-host-pool.cpp
    )
    target_include_directories(test-attn-host-pool PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-attn-host-pool PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-attn-host-pool PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_compile_definitions(test-attn-host-pool PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-attn-host-pool PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-attn-host-pool PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-attn-host-pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-attn-host-pool COMMAND test-attn-host-pool)
    set_tests_properties(sycl-attn-host-pool PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;attn;tkv13;hostonly"
        TIMEOUT 30
    )
else()
    add_test(NAME sycl-attn-host-pool
        COMMAND ${CMAKE_COMMAND} -E echo
                "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly for ggml_sycl_is_shutting_down())")
    set_tests_properties(sycl-attn-host-pool PROPERTIES
        DISABLED TRUE
        LABELS "sycl;attn;tkv13;hostonly;not-built")
endif()

# The asynchronous-failure latch (llama.cpp-kjoc). The latch test is host-only and enumerates no device. The delivery
# probe runs host tasks (no kernel, no allocation) on a CPU SYCL device and skips (77) on a host that has none, so it is
# host-only too; its GPU run is by hand, with --gpu. Both link ggml-sycl for common.cpp's latch.
if (NOT GGML_BACKEND_DL)
    foreach(_t test-sycl-async-failure-latch test-sycl-async-handler-delivery)
        if (_t STREQUAL "test-sycl-async-failure-latch")
            add_executable(${_t} tests/test-async-failure-latch.cpp)
        else()
            add_executable(${_t} tests/test-async-handler-delivery.cpp)
        endif()
        target_include_directories(${_t} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../../include
            ${SYCL_INCLUDE_DIR}
        )
        target_compile_options(${_t} PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
        target_link_options(${_t} PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
        target_link_libraries(${_t} PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
        if (IntelSYCL_FOUND)
            target_link_libraries(${_t} PRIVATE IntelSYCL::SYCL_CXX)
        endif()
        set_target_properties(${_t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endforeach()
    add_test(NAME sycl-async-failure-latch COMMAND test-sycl-async-failure-latch)
    set_tests_properties(sycl-async-failure-latch PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;kjoc;hostonly"
        TIMEOUT 30
    )
    # The selector is pinned to the CPU device: a host-only probe must not enumerate the GPUs through Level Zero, and
    # a caller's pinned level_zero: selector would otherwise hide the CPU device and turn the probe into a skip.
    add_test(NAME sycl-async-handler-delivery COMMAND test-sycl-async-handler-delivery)
    set_tests_properties(sycl-async-handler-delivery PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};ONEAPI_DEVICE_SELECTOR=opencl:cpu"
        LABELS "sycl;kjoc;hostonly"
        SKIP_RETURN_CODE 77
        TIMEOUT 30
    )
else()
    foreach(_n sycl-async-failure-latch sycl-async-handler-delivery)
        add_test(NAME ${_n} COMMAND ${CMAKE_COMMAND} -E echo "not built: needs -DGGML_BACKEND_DL=OFF")
        set_tests_properties(${_n} PROPERTIES DISABLED TRUE LABELS "sycl;kjoc;hostonly;not-built")
    endforeach()
endif()

# The measured-tenant section: the tenant element's layout, the cohort table and
# the visitor accumulator. context-tenant-measure.hpp names only ggml types, so
# this needs neither -fsycl nor a device; it compiles the .cpp itself (the same
# file libggml-sycl gets from the file(GLOB) at :83) and links ggml-base alone.
add_executable(test-context-tenant-measure
    tests/test-context-tenant-measure.cpp
    context-tenant-measure.cpp
)
target_include_directories(test-context-tenant-measure PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-context-tenant-measure PRIVATE ggml-base)
set_target_properties(test-context-tenant-measure PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-context-tenant-measure COMMAND test-context-tenant-measure)
set_tests_properties(sycl-context-tenant-measure PROPERTIES
    LABELS "sycl;tenant;hostonly"
    TIMEOUT 30
)

# The non-FA staging cohort: the route classifier and the staging size the
# dispatch and the measure visitor share, and the visitor itself. nonfa-stage.hpp
# names only ggml types, so this is host-only like the test above, and it
# compiles the same context-tenant-measure.cpp the library gets.
add_executable(test-context-nonfa-stage
    tests/test-context-nonfa-stage.cpp
    context-tenant-measure.cpp
)
target_include_directories(test-context-nonfa-stage PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-context-nonfa-stage PRIVATE ggml-base)
set_target_properties(test-context-nonfa-stage PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-context-nonfa-stage COMMAND test-context-nonfa-stage)
set_tests_properties(sycl-context-nonfa-stage PROPERTIES
    LABELS "sycl;tenant;hostonly"
    TIMEOUT 30
)

# Which F32 x F32 MUL_MAT nodes run as one oneDNN matmul instead of one GEMM per plane: the predicate in
# nonfa-stage.hpp, every accept and decline condition and the three Inkling shapes. Host-only like the test above;
# it names no tenant cohort, so it carries the classification labels only.
add_executable(test-sycl-mul-mat-f32-batched-route
    tests/test-sycl-mul-mat-f32-batched-route.cpp
)
target_include_directories(test-sycl-mul-mat-f32-batched-route PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-sycl-mul-mat-f32-batched-route PRIVATE ggml-base)
set_target_properties(test-sycl-mul-mat-f32-batched-route PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-sycl-mul-mat-f32-batched-route COMMAND test-sycl-mul-mat-f32-batched-route)
set_tests_properties(test-sycl-mul-mat-f32-batched-route PROPERTIES
    LABELS "sycl;hostonly"
    TIMEOUT 30
)

# The published section of a context and the load's compute-term ledger (llama.cpp-moua
# L4 step 3): runtime-context-section.hpp reads a runtime-context descriptor once into an
# owning section, classifies a candidate's coverage and holds the late check's rule. It names
# only the public ABI structs and the cohort table, so it needs neither -fsycl nor a device.
# The test also includes src/llama-context-tenant.h to pin the backend's tenant key equal to
# llama's digest.
add_executable(test-runtime-context-section
    tests/test-runtime-context-section.cpp
    context-tenant-measure.cpp
)
target_include_directories(test-runtime-context-section PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../src
)
target_link_libraries(test-runtime-context-section PRIVATE ggml-base)
set_target_properties(test-runtime-context-section PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-runtime-context-section COMMAND test-runtime-context-section)
set_tests_properties(sycl-runtime-context-section PROPERTIES
    LABELS "sycl;tenant;hostonly"
    TIMEOUT 30
)

# The residency probe's pure core (llama.cpp-moua L4 step 3d, llama.cpp-5cim): residency-probe.hpp answers, from
# one input value, which layers a context's plan leaves in host memory, by fitting the KV slots behind the tenant
# head slots on each device's shared zone.  SYCL-free like test-kv-runtime-demotion above, so it needs no device;
# the backend proc that will fill its geometry is step 1d's.
add_executable(test-residency-probe-core
    tests/test-residency-probe-core.cpp
    kv-runtime-demotion.cpp
    context-tenant-measure.cpp
)
target_include_directories(test-residency-probe-core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../src
)
target_link_libraries(test-residency-probe-core PRIVATE ggml-base)
set_target_properties(test-residency-probe-core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-residency-probe-core COMMAND test-residency-probe-core)
set_tests_properties(sycl-residency-probe-core PROPERTIES
    LABELS "sycl;tenant;probe;hostonly"
    TIMEOUT 60
)

# The tenant claim scope and the registry entry that holds a context's slot table (llama.cpp-moua L4 step 3c).
# Host only: the scope and the table name no device.
add_executable(test-tenant-claim-scope
    tests/test-tenant-claim-scope.cpp
    context-tenant-measure.cpp
)
target_include_directories(test-tenant-claim-scope PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../src
)
target_link_libraries(test-tenant-claim-scope PRIVATE ggml-base Threads::Threads)
set_target_properties(test-tenant-claim-scope PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-tenant-claim-scope COMMAND test-tenant-claim-scope)
set_tests_properties(sycl-tenant-claim-scope PROPERTIES
    LABELS "sycl;tenant;hostonly"
    TIMEOUT 30
)

# The resolver counter's gating: a host return of a staged source counts only
# inside the device-dispatch region and not inside a host executor. Synthetic
# tensors, no device (an F32 tensor never reaches the multi-GPU control-storage
# query), so it carries `hostonly` like test-attn-host-pool above. It links the
# ordinary ggml-sycl module for the counter's object code, so it is guarded and
# placeholdered for GGML_BACKEND_DL exactly as that test is.
if (NOT GGML_BACKEND_DL)
    add_executable(test-resolver-host-return-count
        tests/test-resolver-host-return-count.cpp
    )
    target_include_directories(test-resolver-host-return-count PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-resolver-host-return-count PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-resolver-host-return-count PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_compile_definitions(test-resolver-host-return-count PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-resolver-host-return-count PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-resolver-host-return-count PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-resolver-host-return-count PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-resolver-host-return-count COMMAND test-resolver-host-return-count)
    set_tests_properties(sycl-resolver-host-return-count PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;resolver;hostonly"
        TIMEOUT 30
    )
else()
    add_test(NAME sycl-resolver-host-return-count
        COMMAND ${CMAKE_COMMAND} -E echo
                "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly for the resolver counter)")
    set_tests_properties(sycl-resolver-host-return-count PROPERTIES
        DISABLED TRUE
        LABELS "sycl;resolver;hostonly;not-built")
endif()

# TKV-13 (B2) step 4: identity-case correctness harness
# (docs/plans/2026-08-27-tkv13-b2-addendum.md §4.3, §7 step 4). Proves the
# landed wrapper's mechanism -- routing FLASH_ATTN_EXT through AttnHostPool
# instead of calling ggml_backend_graph_compute() directly on the calling
# thread -- changes WHO calls the CPU kernel and WHEN the host blocks, never
# a single byte of output. ggml_sycl_dispatch_host_flash_attn itself
# (ggml-sycl.cpp) is `static` (internal linkage in that TU) and cannot be
# linked into a separate test binary -- see the long comment at the top of
# the test file for why this harness instead reconstructs the wrapper's own
# two call lines against the real AttnHostPool class, and why a raw call to
# ggml_compute_forward_flash_attn_ext was rejected (it needs a
# ggml_graph_plan-sized params->wdata/threadpool a bare caller cannot safely
# fabricate). Same shape as test-attn-host-pool above -- needs -fsycl only
# for attn-host-pool.hpp's sycl::queue type, cpu_selector_v, no device.
# llama.cpp-9goq: same `NOT GGML_BACKEND_DL` guard as test-attn-host-pool
# above, for the same reason -- this target also links attn-host-pool.cpp and
# the ordinary ggml-sycl module for its real object code, which CMake refuses
# to link into another target once GGML_BACKEND_DL makes ggml-sycl a MODULE
# library. See the comment on test-attn-host-pool for the disabled-placeholder
# rationale (llama.cpp-5exz).
if (NOT GGML_BACKEND_DL)
    add_executable(test-attn-host-flash-attn-identity
        tests/test-attn-host-flash-attn-identity.cpp
        attn-host-pool.cpp
    )
    target_include_directories(test-attn-host-flash-attn-identity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-attn-host-flash-attn-identity PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-attn-host-flash-attn-identity PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_compile_definitions(test-attn-host-flash-attn-identity PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-attn-host-flash-attn-identity PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-attn-host-flash-attn-identity PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-attn-host-flash-attn-identity PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-attn-host-flash-attn-identity COMMAND test-attn-host-flash-attn-identity)
    set_tests_properties(sycl-attn-host-flash-attn-identity PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;attn;tkv13;hostonly"
        TIMEOUT 30
    )
else()
    add_test(NAME sycl-attn-host-flash-attn-identity
        COMMAND ${CMAKE_COMMAND} -E echo
                "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly for ggml_sycl_is_shutting_down())")
    set_tests_properties(sycl-attn-host-flash-attn-identity PROPERTIES
        DISABLED TRUE
        LABELS "sycl;attn;tkv13;hostonly;not-built")
endif()

# TKV-13 (B2) step 5.1: sustained host DDR5 read bandwidth roofline
# prerequisite (docs/plans/2026-08-27-tkv13-b2-addendum.md §5.1). Pure host
# C++ -- no ggml, no SYCL header at all -- so unlike every other target in
# this file it needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor -fsycl. Not a
# ctest target: it is a benchmark the lead runs manually and records numbers
# from, mirroring the bench-dnnl-ops precedent above (add_executable, no
# add_test).
add_executable(bench-host-kv-bandwidth
    tests/bench-host-kv-bandwidth.cpp
)
target_link_libraries(bench-host-kv-bandwidth PRIVATE Threads::Threads)
set_target_properties(bench-host-kv-bandwidth PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# TKV-13 (B2) step 5.2: B50 VRAM read bandwidth roofline prerequisite
# (docs/plans/2026-08-27-tkv13-b2-addendum.md §5.2). A standalone SYCL
# microbench with its OWN raw-API device buffer -- not part of the ggml-sycl
# backend or the unified cache, exactly like bench-dnnl-ops above -- so it
# needs a real device kernel compile (not SYCL_LINK_ONLY_TEST_OPTIONS) but no
# AOT target list: it is JIT-compiled at first launch like bench-dnnl-ops,
# which is fine for a benchmark that warms up before timing. Not a ctest
# target and NEVER run by an implementer -- GPU work stays lead-run per
# CLAUDE.md; this only builds the binary for the lead to invoke manually,
# selector-pinned, single runs.
add_executable(bench-device-vram-bandwidth
    tests/bench-device-vram-bandwidth.cpp
)
target_compile_options(bench-device-vram-bandwidth PRIVATE "-fsycl")
target_link_options(bench-device-vram-bandwidth PRIVATE "-fsycl")
if (IntelSYCL_FOUND)
    target_link_libraries(bench-device-vram-bandwidth PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(bench-device-vram-bandwidth PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Tiny model-free packed-K live lifecycle.  This compiles the Intel production
# packed consumer leaf from fattn-xmx-f16-v2.hpp, so its device image must use
# the same AOT/JIT target set and split-barrier options as libggml-sycl.
# Its deterministic incomplete dependency is a native Level Zero event.
find_library(LEVEL_ZERO_LOADER
    NAMES ze_loader
    HINTS
        ENV LEVEL_ZERO_V1_SDK_PATH
        ENV LEVEL_ZERO_SDK_PATH
    PATH_SUFFIXES lib lib/x64
    REQUIRED)
if (GGML_SYCL_TARGET STREQUAL "INTEL" AND NOT GGML_BACKEND_DL)
add_executable(test-fattn-packed-k-lifecycle
    tests/test-fattn-packed-k-lifecycle.cpp
)
target_include_directories(test-fattn-packed-k-lifecycle PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-fattn-packed-k-lifecycle PRIVATE
    "-fsycl"
    "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}"
    "-Wno-narrowing"
)
target_link_options(test-fattn-packed-k-lifecycle PRIVATE
    "-fsycl"
    "-fsycl-targets=${GGML_SYCL_INTEL_TARGETS}"
    "SHELL:-Xspirv-translator=spir64 -spirv-ext=+SPV_INTEL_split_barrier"
)
if (GGML_SYCL_BMG_AOT_ENABLED)
    target_link_options(test-fattn-packed-k-lifecycle PRIVATE
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g21 -spirv-ext=+SPV_INTEL_split_barrier"
        "SHELL:-Xspirv-translator=intel_gpu_bmg_g31 -spirv-ext=+SPV_INTEL_split_barrier")
endif()
target_compile_definitions(test-fattn-packed-k-lifecycle PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-fattn-packed-k-lifecycle PRIVATE
    ggml-sycl-private-fixtures ${LEVEL_ZERO_LOADER})
foreach(_packed_k_checkpoint IN ITEMS
        sidecar-before-initial-fill
        sidecar-zero-to-update
        sidecar-unregister-overlap
        materializer-zero-to-pack
        packed-first-to-merge)
    add_test(NAME fattn-packed-k-lifecycle-${_packed_k_checkpoint}
        COMMAND test-fattn-packed-k-lifecycle --checkpoint ${_packed_k_checkpoint})
    set_tests_properties(fattn-packed-k-lifecycle-${_packed_k_checkpoint} PROPERTIES
        LABELS "sycl;fattn;lifecycle;live"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
endforeach()
endif()

# MMQ XMX dispatch integration: XMX-path selection, MMQ fallback, and edge
# cases (empty batch, non-aligned dims). Moved outside the guard
# (llama.cpp-9c0s) -- it spent its life behind GGML_SYCL_BUILD_XMX_TESTS
# (defaults OFF) and so never built, same as test-kernel-dispatch and
# test-sycl-dispatch-tuning above (llama.cpp-5exz).
#
# It compiles xmx-esimd-common.hpp in XMX_TEST_STANDALONE mode, which under
# that define is pure host-side device-info queries (dev.get_info<...>()) --
# no parallel_for/submit/joint_matrix of its own -- so per rule 1 above it
# needs only SYCL_LINK_ONLY_TEST_OPTIONS, not the AOT target list. It needs a
# GPU: main() calls sycl::device::get_devices(gpu) and exits 77 if none is
# found, so SKIP_RETURN_CODE 77 below is what makes ctest render that as
# *skipped*. It returned 1 until llama.cpp-k208 -- a hard FAILURE on a
# CPU-only runner, which is the mirror image of the exit-0 vacuous pass that
# ticket is named for.
add_executable(test-mmq-xmx-dispatch
    tests/test-mmq-xmx-dispatch.cpp
)
target_include_directories(test-mmq-xmx-dispatch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-mmq-xmx-dispatch PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-mmq-xmx-dispatch PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-mmq-xmx-dispatch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    XMX_TEST_STANDALONE=1
)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mmq-xmx-dispatch PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME mmq-xmx-dispatch COMMAND test-mmq-xmx-dispatch)
set_tests_properties(mmq-xmx-dispatch PROPERTIES
    LABELS "sycl;xmx;dispatch"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # The test exits 77 when no GPU is present. Without this, ctest renders that
    # as FAILED rather than the intended Skipped.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Reader-writer lock optimization on the cache-hit fast path (TDD).
# LABELS drop the old "cache" -- see rule 2 above.
# This fixture compiles unified-cache.cpp directly and relies on the static
# ggml-sycl target to close its full internal symbol graph. A MODULE library is
# not linkable into an executable, so the same partial-TU fixture is invalid in
# DL builds; dynamic lifecycle/module coverage remains registered above.
if (NOT GGML_BACKEND_DL)
add_executable(test-unified-cache-fast-path
    tests/test-unified-cache-fast-path.cpp
    unified-cache.cpp
    model-lifecycle.cpp
    pinned-pool.cpp
)
target_include_directories(test-unified-cache-fast-path PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-unified-cache-fast-path PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-unified-cache-fast-path PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-unified-cache-fast-path PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-unified-cache-fast-path PRIVATE ggml-base ggml)
if (IntelSYCL_FOUND)
    target_link_libraries(test-unified-cache-fast-path PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME unified-cache-fast-path COMMAND test-unified-cache-fast-path)
set_tests_properties(unified-cache-fast-path PROPERTIES
    LABELS "sycl;unified;fast-path;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
    SKIP_RETURN_CODE 77
)
endif() # direct-source static SYCL fixture

# ExpertPrefetcher ownership handoff, model identity, dependency, cancellation,
# and completed-request GC. The fixture injects already-submitted requests and
# therefore does not need a model or the B70 certification device.
if (NOT GGML_BACKEND_DL)
add_executable(test-expert-prefetch-runtime
    tests/test-expert-prefetch-runtime.cpp
)
target_include_directories(test-expert-prefetch-runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-expert-prefetch-runtime PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-expert-prefetch-runtime PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-expert-prefetch-runtime PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-expert-prefetch-runtime PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-expert-prefetch-runtime PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME expert-prefetch-runtime COMMAND test-expert-prefetch-runtime)
set_tests_properties(expert-prefetch-runtime PROPERTIES
    LABELS "sycl;expert;prefetch;handle;tdd"
    # Do not pin this lifecycle-only fixture to the second Level Zero GPU: it
    # needs any SYCL device and does not exercise B70 staging or certification.
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)
endif()

# Evict accounting, realloc failure handling, unaligned hash.
# LABELS carry "cache": it allocates through a real device cache and peaks near
# 8.5 GB RSS, so it is a member of the family rule 2 describes and runs by name
# or in the serial cache|mem-handle pass, never in the throttled sweep.
if (NOT GGML_BACKEND_DL)
add_executable(test-unified-cache-bugs
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-unified-cache-bugs.cpp
)
target_include_directories(test-unified-cache-bugs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-unified-cache-bugs PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-unified-cache-bugs PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-unified-cache-bugs PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-unified-cache-bugs PRIVATE ggml-sycl-private-fixtures)
add_test(NAME unified-cache-bugs COMMAND test-unified-cache-bugs)
set_tests_properties(unified-cache-bugs PROPERTIES
    LABELS "sycl;unified;cache;bugfix;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 180
)

# Synthetic KV/view pointer resolution and handle publication.
# LABELS drop the old "mem-handle" -- see rule 2 above.
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-kv-view-resolution
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-kv-view-resolution.cpp
)
target_include_directories(test-sycl-kv-view-resolution PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-kv-view-resolution PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-kv-view-resolution PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-kv-view-resolution PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-kv-view-resolution PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-kv-view-resolution COMMAND test-sycl-kv-view-resolution)
set_tests_properties(sycl-kv-view-resolution PROPERTIES
    LABELS "sycl;kv;view;handle;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};GGML_SYCL_TEST_KV_VIEW_RUNTIME=0"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# mem_handle eviction lifecycle (RESEARCH-A4, llama.cpp-2jmzn): cache_generation
# bumps + entry removal across the sync and async eviction paths.
# LABELS drop the old "cache" and "mem-handle" -- see rule 2 above.
endif() # static SYCL backend fixture

# Direct internal-TU fixture: static ggml-sycl supplies the remaining runtime,
# watchdog, queue, debug, and placement definitions. Do not manufacture mocks
# for the DL build that would test a different dependency graph.
if (NOT GGML_BACKEND_DL)
add_executable(test-mem-handle-eviction
    tests/test-mem-handle-eviction.cpp
)
target_include_directories(test-mem-handle-eviction PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-mem-handle-eviction PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-mem-handle-eviction PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-mem-handle-eviction PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_RETAINED_PUBLICATION_TESTING=1
    GGML_SYCL_PRIVATE_TESTING=1
)
# This fixture exercises private failpoints in a complete embedded backend.
# Linking ggml here also loads the ordinary ggml-sycl DSO, interposes calls
# between the two copies, and leaves DSO globals holding owners from the
# embedded allocation domain during process teardown.
target_link_libraries(test-mem-handle-eviction PRIVATE ggml-sycl-private-fixtures)
add_test(NAME mem-handle-eviction COMMAND test-mem-handle-eviction)
set_tests_properties(mem-handle-eviction PROPERTIES
    LABELS "sycl;handle;eviction;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
    SKIP_RETURN_CODE 77
    # A run in which any case skipped proves nothing about that case, so it
    # fails rather than reading green. A whole-binary skip prints other text
    # and still reports as Skipped through SKIP_RETURN_CODE.
    FAIL_REGULAR_EXPRESSION "PASSED WITH SKIPS"
)
if (Python3_Interpreter_FOUND)
    add_test(NAME mem-handle-eviction-b70-repeat-clean-exit
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-repeat-clean-exit.py
            3 $<TARGET_FILE:test-mem-handle-eviction>)
    set_tests_properties(mem-handle-eviction-b70-repeat-clean-exit PROPERTIES
        LABELS "sycl;handle;eviction;B70;repeat;clean-exit;mem-handle"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        TIMEOUT 360
        SKIP_RETURN_CODE 77)
endif()

# BUILD_TESTING must not alter the ordinary backend DSO. The failure injector
# is compiled only into the direct-source executable above; prove the library's
# dynamic symbol table remains production-clean.
if (CMAKE_NM AND Python3_Interpreter_FOUND)
    add_test(NAME sycl-retained-publication-no-export
        COMMAND ${Python3_EXECUTABLE} -c [=[
import subprocess
import sys
symbols = subprocess.check_output([sys.argv[1], "-D", "--defined-only", sys.argv[2]], text=True)
if "fail_next_retained_handle_publication_for_test" in symbols:
    raise SystemExit("retained-publication test seam escaped into the ordinary ggml-sycl DSO")
]=] ${CMAKE_NM} $<TARGET_FILE:ggml-sycl>)
    set_tests_properties(sycl-retained-publication-no-export PROPERTIES
        LABELS "sycl;host;source-contract;exports;python")
endif()
endif() # direct-source static SYCL fixture

# mem_handle device identity and wrong-device resolution (llama.cpp-32dg8.15.11).
# Single-GPU: tests 1-4 run; multi-device tests skip gracefully.
# LABELS drop the old "cache" and "mem-handle" -- see rule 2 above.
#
# ⚠️ DELIBERATE EXCEPTION to rule 1: this target and test-mem-ops below set no
# target_compile_options/target_link_options at all, unlike their five siblings
# in this section which use SYCL_LINK_ONLY_TEST_OPTIONS. That is inherited
# verbatim from the original guarded registration -- neither had those calls
# even inside the guard with XMX_TEST_SYCL_OPTIONS. It was left alone when the
# tests were relocated (llama.cpp-5exz) rather than normalised, because
# silently "tidying" code while moving it turns a mechanical change into an
# unreviewed behavioural one. Both compile and pass without the options; they
# link ggml-sycl rather than compiling SYCL of their own. Do not add the
# options as a cleanup -- if they are ever needed it will be because something
# real changed, and that deserves its own commit.
if (NOT GGML_BACKEND_DL)
add_executable(test-mem-handle-wrong-device
    tests/test-mem-handle-wrong-device.cpp
    unified-cache.cpp
    model-lifecycle.cpp
    pinned-pool.cpp
    mem-handle.cpp
)
target_include_directories(test-mem-handle-wrong-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-mem-handle-wrong-device PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-mem-handle-wrong-device PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-mem-handle-wrong-device PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
    GGML_SYCL_RETENTION_IDENTITY_TESTING=1
)
# Direct sources provide the seam-bearing TUs; linking ggml-sycl here would
# add a second implementation and silently exercise the ordinary DSO instead.
target_link_libraries(test-mem-handle-wrong-device PRIVATE ggml-base ggml)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mem-handle-wrong-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME mem-handle-wrong-device COMMAND test-mem-handle-wrong-device)
set_tests_properties(mem-handle-wrong-device PROPERTIES
    LABELS "sycl;handle;device-identity;tdd"
    # llama.cpp-9trn: two of this binary's eleven cases (test_wrong_device_
    # direct_resolve_fails and test_wrong_device_weight_handle_fails, each a
    # TEST_SKIP("fewer than 2 GPU devices available")), plus the wrong-device
    # resolve(1) half of test_chunk_lease_tripwire_and_wrong_device_resolve,
    # require a second visible GPU. Pinned to this single device, they
    # silently TEST_SKIP'd every run -- proving nothing. This host DOES have
    # two discrete cards (B70=level_zero:0, B50=level_zero:1; the iGPU must
    # never be admitted), so widening to level_zero:0,1 was tried. It does
    # NOT work today: with two real devices visible, the CHUNK_LEASE
    # wrong-device assertion ("wrong-device CHUNK_LEASE slice resolve must
    # return null") fails -- not a production bug, but a pre-existing test
    # defect (that assertion targets a HOST-PINNED CHUNK_LEASE handle, and
    # mem_handle::resolve(int) deliberately treats host-pinned/host-mmap
    # pointers as device-agnostic -- see the comment above resolve(int) in
    # mem-handle.cpp -- so resolve(1) legitimately succeeds and the assertion
    # of null is unsound). It was never caught because it only executes when
    # n_gpu_devices >= 2, which this registration never provided. Filed as
    # llama.cpp-os9t; do not re-widen until that lands. Until then the two
    # 2-GPU-only cases stay exit-77-skipped here -- honest, not silently
    # green (that was the bug).
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    # Without this, ctest renders a 77 exit (any case skipped -- see the exit
    # path in test-mem-handle-wrong-device.cpp) as FAILED rather than Skipped.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Canonical event-returning mem_handle memory operations (llama.cpp-32dg8.15.13).
# LABELS drop the old "cache" and "mem-handle" -- see rule 2 above.
# Sets no compile/link options, same deliberate exception to rule 1 as
# test-mem-handle-wrong-device above; the reasoning is written up there.
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-mem-ops
    tests/test-mem-ops.cpp
)
target_include_directories(test-mem-ops PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_definitions(test-mem-ops PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-mem-ops PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mem-ops PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME mem-ops COMMAND test-mem-ops)
set_tests_properties(mem-ops PROPERTIES
    LABELS "sycl;handle;memory-ops;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # The test exits 77 when no device is present. Without this, ctest renders
    # that as FAILED rather than the intended Skipped -- honest but wrong, and
    # only on a device-less machine, so this host cannot show the difference.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Per-call-site memcpy census (llama.cpp-th86, GGML_SYCL_MEMCPY_SITE_CENSUS):
# copies between two plain host buffers through mem_copy / mem_copy_async take
# mem_copy_direct_submit's host-host branch, and the flushed table must name
# this test's own lines with their counts and direction H2H. It has no device
# kernel of its own, so it takes SYCL_LINK_ONLY_TEST_OPTIONS per rule 1 (the
# no-options form above is test-mem-ops' inherited exception, not a pattern).
# It opens a SYCL queue (the API needs one), so it is a device test pinned like
# test-mem-ops, not a host-only one.
add_executable(test-mem-copy-site-census
    tests/test-mem-copy-site-census.cpp
)
target_include_directories(test-mem-copy-site-census PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-mem-copy-site-census PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-mem-copy-site-census PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-mem-copy-site-census PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-mem-copy-site-census PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mem-copy-site-census PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME mem-copy-site-census COMMAND test-mem-copy-site-census)
set_tests_properties(mem-copy-site-census PROPERTIES
    LABELS "sycl;memory-ops;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MEMCPY_SITE_CENSUS=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# MoE prefill expert streaming ring (llama.cpp-36j0): one WEIGHT-zone
# reservation sliced into mem_handle slots, two epoch regions gated on the
# device, release through the retained-handle drain. Its positive control for
# the release reads the allocation registry (allocation_registry_test_contains,
# GGML_SYCL_PRIVATE_TESTING only), so it links the private fixture carrier, as
# test-mem-handle-eviction does, and never the ordinary ggml-sycl beside it. It
# has no device kernel of its own (SYCL_LINK_ONLY_TEST_OPTIONS per rule 1). It
# allocates device memory, so it carries "cache" and runs serially, outside the
# throttled sweep.
add_executable(test-moe-stream-ring
    tests/test-moe-stream-ring.cpp
)
target_include_directories(test-moe-stream-ring PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-stream-ring PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-moe-stream-ring PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-moe-stream-ring PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-moe-stream-ring PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-moe-stream-ring COMMAND test-moe-stream-ring)
set_tests_properties(sycl-moe-stream-ring PROPERTIES
    LABELS "sycl;moe;ring;cache;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped.
    SKIP_RETURN_CODE 77
)

# Copy-overlap spike (llama.cpp-efck, Task 4 of
# docs/plans/2026-10-24-prefill-window-ring.md): times pinned H2D copies on the
# cache's BCS and compute queues alone and under a spin kernel on the backend's
# compute queue, and prints one [COPY-OVERLAP] row per queue. Links the private
# fixture carrier as test-moe-stream-ring does. Its spin kernel is device code
# of its own, which SYCL_LINK_ONLY_TEST_OPTIONS' -fsycl JIT-compiles for spir64
# (as test-sycl-bf16-mul-mat's kernels are); the test warms it before timing.
# It allocates device memory and runs serially. Lead-run on both cards: the
# ENVIRONMENT pins the B50, and the B70 run invokes the binary directly.
add_executable(test-sycl-copy-overlap
    tests/test-sycl-copy-overlap.cpp
)
target_include_directories(test-sycl-copy-overlap PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-copy-overlap PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-copy-overlap PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-copy-overlap PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-copy-overlap PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-copy-overlap COMMAND test-sycl-copy-overlap)
set_tests_properties(sycl-copy-overlap PROPERTIES
    LABELS "sycl;copy;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped.
    SKIP_RETURN_CODE 77
)

# MoE expert loan transaction (llama.cpp-mwmr): resident expert triplets lent to
# the prefill ring, copied to pinned host storage, flipped in the published plan
# and retired on the device. The transaction is file-static in ggml-sycl.cpp, so
# its cases are private seams there and this links the private fixture carrier,
# as test-mem-handle-eviction does, never the ordinary ggml-sycl beside it. No
# device kernel of its own (SYCL_LINK_ONLY_TEST_OPTIONS). It allocates device
# memory, so it carries "cache" and runs serially, outside the throttled sweep;
# GGML_SYCL_STRICT_LEASES=1 makes an ownerless lease abort the run. Lead-run.
add_executable(test-moe-expert-loan
    tests/test-moe-expert-loan.cpp
)
target_include_directories(test-moe-expert-loan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-expert-loan PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-moe-expert-loan PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-moe-expert-loan PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-moe-expert-loan PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-moe-expert-loan COMMAND test-moe-expert-loan)
set_tests_properties(sycl-moe-expert-loan PROPERTIES
    LABELS "sycl;cache;moe"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_STRICT_LEASES=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped.
    SKIP_RETURN_CODE 77
)

# STAGED_RING (llama.cpp-o9uw, plan Task 8 of llama.cpp-36j0): a host expert the
# prompt's stream phase staged into a ring slot answers the resolver as a
# PRIMARY_DEVICE operand whose lease is the slot, only for a prompt build, and a
# later micro-batch reads its own slot, not the earlier one's. It fills the
# phase's stage table through a GGML_SYCL_PRIVATE_TESTING seam and runs the
# resolver on the backend's own queue, so it links the private fixture carrier
# like test-moe-stream-ring. No device kernel of its own
# (SYCL_LINK_ONLY_TEST_OPTIONS). It allocates device memory, so it carries
# "cache" and runs serially.
add_executable(test-moe-staged-ring-route
    tests/test-moe-staged-ring-route.cpp
)
target_include_directories(test-moe-staged-ring-route PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-staged-ring-route PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-moe-staged-ring-route PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-moe-staged-ring-route PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-moe-staged-ring-route PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-moe-staged-ring-route COMMAND test-moe-staged-ring-route)
set_tests_properties(sycl-moe-staged-ring-route PROPERTIES
    LABELS "sycl;moe;ring;cache;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 120
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped.
    SKIP_RETURN_CODE 77
)

# Unregistered-external-pointer byte-contract authority (llama.cpp-fxrg).
# Regression for the P0 where several ggml-sycl.cpp call sites minted
# mem_handles for unregistered external pointers with a 3-arg call against the
# 4-param ggml_sycl_copy_handle_for_raw_ptr(ptr, layout, device,
# operation_bytes), leaving operation_bytes at its `= 0` default. That resolves
# to extent 0, and aborts the first real copy through it. Direct sources, same
# reasoning as test-mem-handle-wrong-device above: this needs its own compiled
# copy of mem-ops.cpp (for ggml_sycl::mem_copy / require_resolved_range)
# alongside the other seam-bearing TUs, not the ordinary DSO.
add_executable(test-mem-handle-byte-contract
    tests/test-mem-handle-byte-contract.cpp
    unified-cache.cpp
    model-lifecycle.cpp
    pinned-pool.cpp
    mem-handle.cpp
    mem-ops.cpp
)
target_include_directories(test-mem-handle-byte-contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_definitions(test-mem-handle-byte-contract PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# Direct sources provide the seam-bearing TUs; linking ggml-sycl here would
# add a second implementation and silently exercise the ordinary DSO instead.
target_link_libraries(test-mem-handle-byte-contract PRIVATE ggml-base ggml)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mem-handle-byte-contract PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME mem-handle-byte-contract COMMAND test-mem-handle-byte-contract)
set_tests_properties(mem-handle-byte-contract PROPERTIES
    LABELS "sycl;handle;memory-ops;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    # The binary exits 77 when its device-dependent cases (the mem_copy-refusal
    # proof) skipped on a device-less host -- without this, ctest renders that
    # as Passed with the actual regression check silently absent.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Runtime allocation policy: reserve/allocate/rollback, tier selection, scoped
# unified_alloc lifetime, offload-pool hit/miss accounting.
endif() # static SYCL backend fixture

# Like the two direct-source cache fixtures above, this target depends on the
# static backend to complete unified-cache.cpp's internal symbol closure.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-runtime-alloc
    tests/test-unified-runtime-alloc.cpp
    unified-cache.cpp
    model-lifecycle.cpp
    pinned-pool.cpp
)
target_include_directories(test-sycl-runtime-alloc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    # llama.cpp-me60 (F7): the top-level tests/ directory, so
    # tests/test-unified-runtime-alloc.cpp can #include the shared
    # tests/sycl-spin-kernel.hpp (also used by
    # tests/test-sycl-event-status-blocking-probe.cpp and
    # tests/test-sycl-onednn-graph-scratch-direct.cpp).
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests
)
target_compile_options(test-sycl-runtime-alloc PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-runtime-alloc PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-runtime-alloc PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_ALLOCATOR_TRANSACTION_TESTING=1
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-runtime-alloc PRIVATE ggml-base ggml)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-runtime-alloc PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-runtime-alloc COMMAND test-sycl-runtime-alloc)
set_tests_properties(sycl-runtime-alloc PROPERTIES
    LABELS "sycl;allocator;runtime;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 180
    # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
    # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
    SKIP_RETURN_CODE 77
)

# llama.cpp-me60: two of test-sycl-runtime-alloc's own cases each end by
# calling shutdown_unified_cache() and REQUIRE it to succeed. A refusal in
# one poisons the process for the other -- measured to leave the cache
# partially torn down, unsafe for anything that runs afterward in the SAME
# process (see either case's own comment in
# tests/test-unified-runtime-alloc.cpp for the two independent hardware
# findings this covers) -- which is exactly why they are registered
# separately rather than sharing a process with each other or with any
# other case in this binary. The plain sycl-runtime-alloc registration
# above does not run either of them at all (see the "(skipping ...)" line
# in main()'s default path) for that same reason. These two entries invoke
# the SAME already-built binary with `--case <name>` so each runs alone, in
# its own process, with the same ENVIRONMENT/LABELS/TIMEOUT/SKIP_RETURN_CODE
# as the registration above.
add_test(NAME sycl-runtime-alloc-flag-slab-survives-after-pool-reclaim
    COMMAND test-sycl-runtime-alloc --case onednn_graph_scratch_flag_slab_survives_module_shutdown_after_pool_reclaim
)
set_tests_properties(sycl-runtime-alloc-flag-slab-survives-after-pool-reclaim PROPERTIES
    LABELS "sycl;allocator;runtime;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 180
    SKIP_RETURN_CODE 77
)
add_test(NAME sycl-runtime-alloc-flag-slab-released-at-shutdown
    COMMAND test-sycl-runtime-alloc --case onednn_graph_scratch_flag_slab_released_at_module_shutdown
)
set_tests_properties(sycl-runtime-alloc-flag-slab-released-at-shutdown PROPERTIES
    LABELS "sycl;allocator;runtime;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 180
    SKIP_RETURN_CODE 77
)
# The arena teardown's refusal classes: a teardown refused before it freed any chunk leaves the arena as it was, one
# refused after it freed a chunk leaves it partly freed and closed. Its own process, because its arms arm process-wide
# test hooks. It allocates arenas on the device, so it carries `cache` and runs with that family, not in the sweep, and
# alone (RUN_SERIAL): one arm holds a settle thread at a barrier, and a parallel test's load would only slow it.
set(SYCL_ARENA_TEARDOWN_TEST_ENV
    "ONEAPI_DEVICE_SELECTOR=level_zero:1"
    "LD_LIBRARY_PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
)
add_test(NAME sycl-runtime-alloc-arena-teardown-refusal-classes
    COMMAND test-sycl-runtime-alloc --case arena_teardown_refusal_classes
)
set_tests_properties(sycl-runtime-alloc-arena-teardown-refusal-classes PROPERTIES
    LABELS "sycl;allocator;runtime;cache;tdd"
    ENVIRONMENT "${SYCL_ARENA_TEARDOWN_TEST_ENV}"
    TIMEOUT 180
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
)
# The release of the last model: with no model live a cache gives back its PP MoE ring, its oneDNN pair and the arena
# nothing holds; a claimed ring slot, a reserved pair or a chunk lease keeps them and is named; a load's start reserves
# the released arena again and runs the release a failed load deferred; and a device's published terms go back to a
# default load_published_terms, their start values. Its own process, because its first arm reads a process where
# nothing has been published. It allocates arenas on the device, one at a time: 64 MiB ones, and for the two arms whose
# start reserves the arena again a 2 GiB early arena, which holds the 912 MiB of the start's default zones with room.
# So it carries `cache` and runs alone with that family, not in the sweep.
add_test(NAME sycl-runtime-alloc-last-release-empties-the-arena
    COMMAND test-sycl-runtime-alloc --case last_release_empties_the_arena
)
set_tests_properties(sycl-runtime-alloc-last-release-empties-the-arena PROPERTIES
    LABELS "sycl;allocator;runtime;cache;tdd"
    ENVIRONMENT "${SYCL_ARENA_TEARDOWN_TEST_ENV}"
    TIMEOUT 180
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
)
endif() # direct-source static SYCL fixture

# Test: numerics of the SYCL Q2_0 device functions (dequantize_q2_0, vec_dot_q2_0_q8_1)
# against a double-precision oracle (llama.cpp-s36q phase 4). Header-only: it includes
# dequantize.hpp / vecdotq.hpp and launches the functions itself, so it links no backend
# library. Runs on the OpenCL CPU device and touches no GPU. Built once per dfloat width,
# because dequantize_q2_0 computes in dfloat (half under GGML_SYCL_F16, float otherwise)
# and a single build would leave the other arithmetic path unexercised. The F16 flag is a
# directory-wide definition when GGML_SYCL_F16 is ON, so each variant sets it explicitly.
foreach (_q2_0_variant f16 f32)
    set(_q2_0_target test-sycl-q2-0-kernels)
    if (_q2_0_variant STREQUAL "f32")
        set(_q2_0_target test-sycl-q2-0-kernels-f32)
    endif()
    add_executable(${_q2_0_target}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-q2-0-kernels.cpp
    )
    target_include_directories(${_q2_0_target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(${_q2_0_target} PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(${_q2_0_target} PRIVATE "-fsycl")
    target_compile_definitions(${_q2_0_target} PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        GGML_SYCL_PRIVATE_TESTING=1
    )
    if (_q2_0_variant STREQUAL "f16")
        target_compile_definitions(${_q2_0_target} PRIVATE GGML_SYCL_F16)
    else()
        target_compile_options(${_q2_0_target} PRIVATE "-UGGML_SYCL_F16")
    endif()
    add_test(NAME ${_q2_0_target} COMMAND ${_q2_0_target})
    set_tests_properties(${_q2_0_target} PROPERTIES
        LABELS "sycl;quant;hostonly;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 120
    )
endforeach()

# Test: the NVFP4 dot product's decode on the host. Compares the table and the arithmetic E2M1
# decode bit for bit and runs vec_dot_nvfp4_q8_1 against a format oracle. Header-only like the
# Q2_0 test above, but it opens no queue: it calls the inline functions from main(). Built once,
# since neither decode computes in dfloat. The selector is pinned so a queue added later still
# cannot reach a GPU.
add_executable(test-sycl-nvfp4-decode-host
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-nvfp4-decode-host.cpp
)
target_include_directories(test-sycl-nvfp4-decode-host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-nvfp4-decode-host PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-nvfp4-decode-host PRIVATE "-fsycl")
target_compile_definitions(test-sycl-nvfp4-decode-host PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
add_test(NAME test-sycl-nvfp4-decode-host COMMAND test-sycl-nvfp4-decode-host)
set_tests_properties(test-sycl-nvfp4-decode-host PROPERTIES
    LABELS "sycl;quant;hostonly"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: unified-cache layout and multi-device placement choices, plus the
# fused-gate_up expert-tensor classifier regression guard (llama.cpp-zozu).
#
# Registered OUTSIDE the GGML_SYCL_BUILD_XMX_TESTS guard (which defaults OFF)
# so it always builds -- it spent its life inside that guard and therefore
# never compiled, which is llama.cpp-5exz.  Mirrors the _residency_test loop
# and test-sycl-reset-model-weight-lease-preserve below: this test has no
# device kernel code of its own, so it only needs -fsycl to link against the
# prebuilt ggml-sycl library, not the full XMX AOT target list
# (XMX_TEST_SYCL_OPTIONS is defined inside the guard and is unavailable here).
#
# It needs no GPU by default: main() runs the fused-role guard and then a block
# driven by make_mock_sycl_info() via test_sycl_info_override_guard, and the
# backend section SKIPs unless GGML_SYCL_TEST_LAYOUT_CHOICE_BACKEND=1.
#
# LABELS deliberately DROP the old "cache" label.  CLAUDE.md's throttled sweep
# runs `-LE 'residency|mem-handle|cache'`, so keeping "cache" would have left
# this test excluded from the very sweep it was just un-hidden for -- guarded
# out of the build, then filtered out of the run.  It allocates no GPU memory
# in the default path, so it does not belong in that hazard denylist.
# ENVIRONMENT pins the B50 rather than the B70 benchmark card, matching
# test-sycl-reset-model-weight-lease-preserve, so that if anything does touch a
# device it cannot perturb a benchmark in progress.
set(LAYOUT_CHOICE_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-layout-choice
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-layout-choice.cpp
)
target_include_directories(test-sycl-layout-choice PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-layout-choice PRIVATE ${LAYOUT_CHOICE_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-layout-choice PRIVATE ${LAYOUT_CHOICE_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-layout-choice PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-layout-choice PRIVATE ggml-sycl-private-fixtures)
add_test(NAME sycl-layout-choice COMMAND test-sycl-layout-choice)
set_tests_properties(sycl-layout-choice PROPERTIES
    LABELS "sycl;layout;planner;tdd"
    # GGML_SYCL_Q8_DENSE_AOS=1 is a supported opt-in that legitimately flips the
    # Q8_0 EMBEDDING/OUTPUT_WEIGHT policy answers this test pins; keep the test
    # deterministic regardless of the ambient shell.
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_Q8_DENSE_AOS=0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 180
)
# The one case that needs the AOS opt-in, which the process reads once (llama.cpp-2ca6).
add_test(NAME sycl-layout-choice-q8-dense-aos COMMAND test-sycl-layout-choice unnamed-dense-under-aos)
set_tests_properties(sycl-layout-choice-q8-dense-aos PROPERTIES
    LABELS "sycl;layout;planner;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_Q8_DENSE_AOS=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# Test: mem_handle::resolve() is a MUTATING operation on shared state
# (llama.cpp-c48l).  extra->data_handle[dev] is resolved concurrently by every
# context thread of a model, so a handle that publishes cached_/leased_entry_
# without synchronisation corrupts a sycl::event refcount and double-releases a
# cache-entry lease -- observed as a SIGSEGV inside resolve() itself.
#
# CPU-only by construction: it builds DIRECT/WEIGHT handles by hand and never
# touches a device, a queue, or the unified cache.  It is therefore registered
# OUTSIDE the _residency_test loop below, whose "cache;residency;mem-handle"
# labels are exactly what CLAUDE.md's throttled sweep excludes
# (-LE 'residency|mem-handle|cache').  Putting a GPU-free test behind that
# filter would hide it from the sweep it belongs in; the labels here
# deliberately avoid every word in that pattern.
set(MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-mem-handle-concurrent-resolve
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mem-handle-concurrent-resolve.cpp
)
target_include_directories(test-sycl-mem-handle-concurrent-resolve PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-mem-handle-concurrent-resolve PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-mem-handle-concurrent-resolve PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-mem-handle-concurrent-resolve PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# The fixture defines a private mem_handle factory and calls private allocator
# seams. Use the single private backend carrier; linking ordinary ggml-sycl as
# well would duplicate backend process globals and their teardown.
target_link_libraries(test-sycl-mem-handle-concurrent-resolve PRIVATE
    ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-mem-handle-concurrent-resolve PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-mem-handle-concurrent-resolve COMMAND test-sycl-mem-handle-concurrent-resolve)
set_tests_properties(test-sycl-mem-handle-concurrent-resolve PROPERTIES
    LABELS "sycl;handle;concurrency;tdd"
    TIMEOUT 120
)

# Test: release_retained_referencing() drops the retained handles that still
# reference an allocation owner -- queued, in the drain worker's hands, or
# parked for command-graph lifetime -- by owner-control identity, keeps what
# is not known complete, and never frees under an incomplete event. Owners
# come from the private fixture factory and incomplete events from a
# host_task on the CPU SYCL device, so the selector is pinned to it: no GPU.
add_executable(test-sycl-retained-reap
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-retained-reap.cpp
)
target_include_directories(test-sycl-retained-reap PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-retained-reap PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-retained-reap PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-retained-reap PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-retained-reap PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-retained-reap PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-retained-reap COMMAND test-sycl-retained-reap)
set_tests_properties(test-sycl-retained-reap PROPERTIES
    LABELS "sycl;handle;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: a device command waiting on a CPU expert job's ring entry runs only after the entry is signalled -- by the
# job half, its destructor, or signal-all -- a recycled entry parks the next job's command again, an entry whose
# stream was not waited stays in use, and a pool job whose prologue throws releases the device before the process
# ends (llama.cpp-qwn5); a retained-handle record published while a ring holds a job's gate carries it, so the drain
# worker holds the record's handles until the gate opens, and a pool job whose prologue waits on its input marker
# finishes while another thread waits natively on device work behind that job (llama.cpp-42zj; `--native-counterpart`
# runs only that case with the worker's old native wait, prints REPRODUCED or NOT_REPRODUCED, and is not registered
# as a test). It opens a Level Zero GPU, so it is
# labelled cache (lead-run) and pinned to the B70: no iGPU, whose "VRAM" is host RAM (CLAUDE.md, llama.cpp-403s).
# ENVIRONMENT replaces an outer ONEAPI_DEVICE_SELECTOR, so the card is this one. It exits 77 without a GPU. The child
# arms re-exec the binary through /proc/self/exe and inherit the selector.
add_executable(test-sycl-cpu-job-signal-ring
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-cpu-job-signal-ring.cpp
)
target_include_directories(test-sycl-cpu-job-signal-ring PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-cpu-job-signal-ring PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-cpu-job-signal-ring PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-cpu-job-signal-ring PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-cpu-job-signal-ring PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-cpu-job-signal-ring PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-cpu-job-signal-ring COMMAND test-sycl-cpu-job-signal-ring)
set_tests_properties(test-sycl-cpu-job-signal-ring PROPERTIES
    LABELS "sycl;moe;cache;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 180
)

# Test: the host pool's inference-phase gate (grow_zone, grow_into) skips only
# for a TRANSACTION-kind L0 token, and its warning names the calling site. A real
# pinned_chunk_pool on the OpenCL CPU device with 1 MB chunks, so the selector is
# pinned to it: no GPU. The assert-mode arms re-exec the binary.
add_executable(test-sycl-pool-phase-gate
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-pool-phase-gate.cpp
)
target_include_directories(test-sycl-pool-phase-gate PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-pool-phase-gate PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-pool-phase-gate PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-pool-phase-gate PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-pool-phase-gate PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-pool-phase-gate PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-pool-phase-gate COMMAND test-sycl-pool-phase-gate)
set_tests_properties(test-sycl-pool-phase-gate PROPERTIES
    LABELS "sycl;handle;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: mem_handle_identity (the non-owning value a compare-only cache keeps in
# place of a mem_handle) and the tenant cohort tag.  Real owner controls from the
# private fixture factory with an injected release backend, so the selector is
# pinned to the OpenCL CPU device: no GPU.
add_executable(test-sycl-mem-handle-identity
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mem-handle-identity.cpp
)
target_include_directories(test-sycl-mem-handle-identity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-mem-handle-identity PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-mem-handle-identity PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-mem-handle-identity PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-mem-handle-identity PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-mem-handle-identity PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-mem-handle-identity COMMAND test-sycl-mem-handle-identity)
set_tests_properties(test-sycl-mem-handle-identity PROPERTIES
    LABELS "sycl;handle;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: L0, the re-plan transaction mutex, and the always-compiled witness
# (ggml_sycl_replan_token, ggml_sycl_replan_token_held, GGML_SYCL_WITNESS).
# The real objects of unified-cache.cpp in the private carrier: nesting, kinds,
# the try and outermost-only forms, threads, and the witness death arms scored
# by message in re-exec'd children. No queue is created; the selector is pinned
# to the OpenCL CPU device anyway: no GPU.
add_executable(test-sycl-replan-token
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-replan-token.cpp
)
target_include_directories(test-sycl-replan-token PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-replan-token PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-replan-token PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-replan-token PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-replan-token PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-replan-token PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-replan-token COMMAND test-sycl-replan-token)
set_tests_properties(test-sycl-replan-token PROPERTIES
    LABELS "sycl;handle;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: the two device-level arena accessors (ggml_sycl_arena_backing, the
# lookup that creates; ggml_sycl_device_has_zones, the one that never does) and
# the committed-side capacity accessors' non-VM bodies. The cache is a real
# unified_cache on the OpenCL CPU device, registered through
# unified_cache_register_for_queue(), so the selector is pinned to it: no GPU.
add_executable(test-sycl-arena-accessors
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-arena-accessors.cpp
)
target_include_directories(test-sycl-arena-accessors PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-arena-accessors PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-arena-accessors PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-arena-accessors PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-arena-accessors PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-arena-accessors PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-arena-accessors COMMAND test-sycl-arena-accessors)
set_tests_properties(test-sycl-arena-accessors PROPERTIES
    LABELS "sycl;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)

# Test: the zone-exact owner request (unified_cache_zone_allocate_owner) is
# served by its zone or refused there: a full zone refuses without a
# raw-allocation gate reading its figure, and room is served as an exact
# zone-managed block. The cache is a real unified_cache on the OpenCL CPU
# device, registered through unified_cache_register_for_queue(), so the selector
# is pinned to it: no GPU.
add_executable(test-sycl-zone-exact-alloc
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-zone-exact-alloc.cpp
)
target_include_directories(test-sycl-zone-exact-alloc PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-zone-exact-alloc PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-zone-exact-alloc PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-zone-exact-alloc PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-zone-exact-alloc PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-zone-exact-alloc PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-zone-exact-alloc COMMAND test-sycl-zone-exact-alloc)
set_tests_properties(test-sycl-zone-exact-alloc PROPERTIES
    LABELS "sycl;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)

# Test: a context claims its planned dense scratch when it publishes its plan (llama.cpp-8vq2). It replays the failing
# runs' RUNTIME-zone allocations on a mock unified_cache on the OpenCL CPU device, registered through
# unified_cache_register_for_queue(), so the selector is pinned to it: no GPU. It links the backend library, not the
# private fixtures: a retired backing submits a kernel of this binary to the CPU device, and the fixtures' link options
# record the GPU-only -cl-intel-greater-than-4GB-buffer-required for every image, which the CPU compiler rejects.
add_executable(test-sycl-dense-scratch-claim
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-dense-scratch-claim.cpp
)
target_include_directories(test-sycl-dense-scratch-claim PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-dense-scratch-claim PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-dense-scratch-claim PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
# GGML_SYCL_GRAPH: common.hpp declares the context's scratch types under it, and the library defines it privately.
target_compile_definitions(test-sycl-dense-scratch-claim PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_GRAPH
)
target_link_libraries(test-sycl-dense-scratch-claim PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-dense-scratch-claim PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-dense-scratch-claim COMMAND test-sycl-dense-scratch-claim)
set_tests_properties(test-sycl-dense-scratch-claim PROPERTIES
    LABELS "sycl;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)

# Test: the host-only mock unified_cache the lazy-reclaim cases run on. A real unified_cache on the OpenCL CPU
# device, registered through unified_cache_register_for_queue() with a one-chunk arena, so the selector is pinned to
# it: no GPU.
add_executable(test-sycl-lazy-reclaim-mock
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lazy-reclaim-mock.cpp
)
target_include_directories(test-sycl-lazy-reclaim-mock PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-lazy-reclaim-mock PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-lazy-reclaim-mock PRIVATE ${MEM_HANDLE_CONCURRENCY_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-lazy-reclaim-mock PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-lazy-reclaim-mock PRIVATE ggml-sycl-private-fixtures Threads::Threads)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-lazy-reclaim-mock PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-lazy-reclaim-mock COMMAND test-sycl-lazy-reclaim-mock)
set_tests_properties(test-sycl-lazy-reclaim-mock PROPERTIES
    LABELS "sycl;hostonly;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)
# The in-place refusal of a host-pinned source, on a pinned pool capped at 8 MiB in 4 MiB chunks, so exhausting the
# pool pins no more than that. --pinned-refusal runs that case alone.
set(_lazy_reclaim_pinned_refusal_env
    "ONEAPI_DEVICE_SELECTOR=opencl:cpu" "GGML_SYCL_HOST_RESERVE_MB=8" "GGML_SYCL_PINNED_CHUNK_MB=4"
    "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
add_test(NAME test-sycl-lazy-reclaim-mock-pinned-refusal COMMAND test-sycl-lazy-reclaim-mock --pinned-refusal)
set_tests_properties(test-sycl-lazy-reclaim-mock-pinned-refusal PROPERTIES
    LABELS "sycl;hostonly;tdd"
    ENVIRONMENT "${_lazy_reclaim_pinned_refusal_env}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)

# Test: retain_handles_until_event() must route a handle by THIS thread's
# recording state (llama.cpp-oze0).  Its guard was
# ggml_sycl_graph_recording_active(), true whenever ANY thread records, while
# the sink that guard selects is thread_local -- so a non-recording thread fell
# through to the process-global graph_unwaitable list, which
# drain_retained_handles() does not wait on.  get_rows' two staging cohorts
# (get_rows:seq_device in VRAM SCRATCH, get_rows_indices_small_host in host
# STAGING) then stayed live across a graph boundary and the zone reset was
# correctly refused, aborting graph launch in test-thread-safety.
#
# CPU-only by construction: DIRECT handle views over stack buffers plus
# default-constructed (already complete) events -- no device, queue or cache.
# Registered outside the _residency_test loop below and labelled to avoid every
# word in CLAUDE.md's throttled-sweep denylist (-LE 'residency|mem-handle|cache'),
# which is about memory-exhaustion hazard rather than subject matter; a GPU-free
# gate carrying one of those words would be hidden from the sweep it belongs in.
set(GRAPH_RETENTION_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-graph-retention-scope
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-graph-retention-scope.cpp
)
target_include_directories(test-sycl-graph-retention-scope PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-graph-retention-scope PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-graph-retention-scope PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-graph-retention-scope PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-graph-retention-scope PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-graph-retention-scope PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-graph-retention-scope COMMAND test-sycl-graph-retention-scope)
set_tests_properties(test-sycl-graph-retention-scope PROPERTIES
    LABELS "sycl;handle;concurrency;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

add_executable(test-sycl-retained-handoff-barrier
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-retained-handoff-barrier.cpp
)
target_include_directories(test-sycl-retained-handoff-barrier PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-retained-handoff-barrier PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-retained-handoff-barrier PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-retained-handoff-barrier PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-retained-handoff-barrier PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-retained-handoff-barrier PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-retained-handoff-barrier COMMAND test-sycl-retained-handoff-barrier)
set_tests_properties(test-sycl-retained-handoff-barrier PROPERTIES
    LABELS "sycl;handle;concurrency;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: the publisher ticket must leave NO gap in which an owner is invisible to
# drain_retained_handles(true) (llama.cpp-fbj5, plan Task 12c).  This is the oze0
# device-free reproducer (artifacts/oze0/repro-drain-barrier.cpp) with its polarity
# flipped: what it measured as a defect at 79-99% of boundary crossings is the
# behaviour 1f84f1a95's ticket removed, so the same concurrent shape is now a
# contract assertion.  The guard it pins is the `state.publishers == 0` clause of
# the drain predicate; artifacts/fbj5/guard-mutation.diff removes exactly that
# clause and must turn this red.
#
# Distinct from its single-threaded sibling test-sycl-retained-handoff-barrier,
# which covers the ticket's API contract but cannot observe a handoff GAP -- that
# is only visible from another thread while the owner is mid-hold.  The names are
# deliberately NOT prefixes of one another: ctest -R/-E take unanchored substrings,
# so a name ending "-barrier-contended" would silently ride along with every
# filter aimed at the sibling.
#
# CPU-only by construction: DIRECT handle views over stack buffers plus
# default-constructed (already complete) events -- no device, queue or cache, and
# safe at any ctest parallelism.  Labels avoid every word in CLAUDE.md's throttled
# sweep denylist (-LE 'residency|mem-handle|cache'), which is about
# memory-exhaustion hazard rather than subject matter.
add_executable(test-sycl-retained-handoff-contended
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-retained-handoff-contended.cpp
)
target_include_directories(test-sycl-retained-handoff-contended PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-retained-handoff-contended PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-retained-handoff-contended PRIVATE ${GRAPH_RETENTION_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-retained-handoff-contended PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-retained-handoff-contended PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-retained-handoff-contended PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-retained-handoff-contended COMMAND test-sycl-retained-handoff-contended)
set_tests_properties(test-sycl-retained-handoff-contended PROPERTIES
    LABELS "sycl;handle;concurrency;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 180
)

# Test: the scoped transient allocators must decide allocation SHAPE -- role, category, arena
# zone, allocator path -- from THIS thread's recording state (llama.cpp-f9tg).  The three
# scoped_unified_*_temp templates in ggml-sycl.cpp took it from
# ggml_sycl_graph_recording_active(), true whenever ANY thread records, so one context's
# COMPUTE/CONTROL transient was labelled GRAPH and steered out of the SCRATCH zone whenever an
# unrelated context happened to be recording.
#
# Unlike its sibling test-sycl-graph-retention-scope this guards ATTRIBUTION, not correctness:
# the wide predicate is a superset, so it only over-applies graph treatment and fails safe.  The
# corrupted fields are exactly the ones llama.cpp-iiff Phase 0's inventory is built from.
#
# CPU-only by construction: it calls the two pure intent builders in common.hpp and reads/writes
# the recording flags -- no device, queue or cache.  The allocation itself is NOT reachable
# device-free, which is why the decision was extracted from it.  Labels avoid every word in
# CLAUDE.md's throttled-sweep denylist (-LE 'residency|mem-handle|cache'), which is about
# memory-exhaustion hazard rather than subject matter.
set(TRANSIENT_INTENT_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-transient-alloc-intent-scope
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-transient-alloc-intent-scope.cpp
)
target_include_directories(test-sycl-transient-alloc-intent-scope PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-transient-alloc-intent-scope PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-transient-alloc-intent-scope PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-transient-alloc-intent-scope PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-transient-alloc-intent-scope PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-transient-alloc-intent-scope PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-transient-alloc-intent-scope COMMAND test-sycl-transient-alloc-intent-scope)
set_tests_properties(test-sycl-transient-alloc-intent-scope PROPERTIES
    LABELS "sycl;alloc;concurrency;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# H0 (llama.cpp-23mk step 0): the construction-site label on alloc_request, alloc_intent and
# offload_buffer_request.  The labels are default member initialisers (__builtin_FILE/__builtin_LINE),
# whose value depends on where the toolchain evaluates them, so the test asserts it on icpx: `T x{}`
# reports the construction, a braceless `T x;` reports the class definition (why every production
# declaration is written `T x{}`).  CPU-only: nothing allocates or reaches a device or the cache.
add_executable(test-sycl-alloc-site-label
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-alloc-site-label.cpp
)
target_include_directories(test-sycl-alloc-site-label PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-alloc-site-label PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-alloc-site-label PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-alloc-site-label PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-alloc-site-label PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-alloc-site-label PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-alloc-site-label COMMAND test-sycl-alloc-site-label)
set_tests_properties(test-sycl-alloc-site-label PROPERTIES
    LABELS "sycl;alloc;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# What the exit counter dump prints and what the zone chokepoint counts and reports
# (llama.cpp-23mk step 0).  Plain host code over a leaked table: no device, queue or cache is
# reached, so it runs anywhere the library loads.  scripts/check-sycl-counter-dump.py gates that
# the table is compiled into the shipped library; this gates what it does.
add_executable(test-sycl-counter-dump-printer
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-counter-dump-printer.cpp
)
target_include_directories(test-sycl-counter-dump-printer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-counter-dump-printer PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-counter-dump-printer PRIVATE ${TRANSIENT_INTENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-counter-dump-printer PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-counter-dump-printer PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-counter-dump-printer PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-counter-dump-printer COMMAND test-sycl-counter-dump-printer)
set_tests_properties(test-sycl-counter-dump-printer PROPERTIES
    LABELS "sycl;alloc;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
add_test(NAME test-sycl-counter-dump-printer-trace-off COMMAND test-sycl-counter-dump-printer --trace-off)
set_tests_properties(test-sycl-counter-dump-printer-trace-off PROPERTIES
    LABELS "sycl;alloc;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: infer_tensor_usage() (common.hpp) and expert_tensor_role_from_tensor_name()
# (unified-cache.hpp) must classify MoE expert tensors correctly by name,
# including grovemoe's chunked "_chexps" family (llama.cpp-u2mz). This test
# previously existed only as a self-contained mock that reimplemented (and
# diverged from) the real classifiers, so it never observed the real bug: the
# real infer_tensor_usage() did not recognize "_chexps" tensors as expert
# weights, which aborted MUL_MAT_ID with "unresolved planner expert" and was
# only found by a SIGABRT in an unrelated sweep. This version calls the real
# classifiers.
#
# CPU-only by construction: both functions under test are pure string
# classifiers over a tensor name -- no device, queue, or cache is touched.
set(TENSOR_PLACEMENT_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-tensor-placement
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-tensor-placement.cpp
)
target_include_directories(test-sycl-tensor-placement PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-tensor-placement PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-tensor-placement PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-tensor-placement PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# The plan-publication and provisional-placement controls this fixture drives
# are compiled only into the private object backend; the ordinary DSO exports
# none of them.
target_link_libraries(test-sycl-tensor-placement PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-tensor-placement COMMAND test-sycl-tensor-placement)
set_tests_properties(test-sycl-tensor-placement PROPERTIES
    LABELS "sycl;moe;tensor-placement;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: the load-time measure's plan override (llama.cpp-zhcn).  Drives the
# install/clear procs and the plan accessors, the publish refusal and the
# plan-derived multi-GPU latch read.  Host code only: no queue or cache is touched.
# The publish and latch controls it drives are compiled only into the private
# object backend.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-measure-plan-override
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-measure-plan-override.cpp
)
target_include_directories(test-sycl-measure-plan-override PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-measure-plan-override PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-measure-plan-override PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-measure-plan-override PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-measure-plan-override PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-measure-plan-override COMMAND test-sycl-measure-plan-override)
set_tests_properties(test-sycl-measure-plan-override PROPERTIES
    LABELS "sycl;moe;tensor-placement;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: with two models loaded, a weight's, layer's or expert's placement is answered from its own model's plan
# (llama.cpp-7hcy).  Host code only: the weights are stand-ins no device backs, so no queue or cache is touched.
# The publication controls it drives are compiled only into the private object backend.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-two-model-placement
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-two-model-placement.cpp
)
target_include_directories(test-sycl-two-model-placement PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-two-model-placement PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-two-model-placement PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-two-model-placement PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-two-model-placement PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-two-model-placement COMMAND test-sycl-two-model-placement)
set_tests_properties(test-sycl-two-model-placement PROPERTIES
    LABELS "sycl;tensor-placement;cross-model;host;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
# The same binary's --arena cases: the room a second load plans in (llama.cpp-3f0i), on a real unified_cache on the
# OpenCL CPU device.
# And its --zones-* cases: the zones a target builds for the draft model loaded after it (llama.cpp-5ozz), each on its
# own arena on the OpenCL CPU device.
foreach(two_model_case arena zones-q4 zones-row zones-cap)
    add_test(NAME test-sycl-two-model-placement-${two_model_case}
        COMMAND test-sycl-two-model-placement --${two_model_case})
    set_tests_properties(test-sycl-two-model-placement-${two_model_case} PROPERTIES
        LABELS "sycl;tensor-placement;cross-model;hostonly;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
endforeach()
# And --zones-cap-named <MB>: the smaller-attention-scratch step under a cap GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB names
# (llama.cpp-ufix), which is read once a process: a cap, and 0, no cap.
foreach(two_model_cap 512 0)
    add_test(NAME test-sycl-two-model-placement-zones-cap-named-${two_model_cap}
        COMMAND test-sycl-two-model-placement --zones-cap-named ${two_model_cap})
    set_tests_properties(test-sycl-two-model-placement-zones-cap-named-${two_model_cap} PROPERTIES
        LABELS "sycl;tensor-placement;cross-model;hostonly;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
endforeach()
endif()

# Test: the chunk-cap core, the plan_caps copy and the plan scopes (llama.cpp-zhcn;
# H6a).  A PRIVATE_TESTING device buft touches no device, so this needs none.
add_executable(test-sycl-plan-caps
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-plan-caps.cpp
)
target_include_directories(test-sycl-plan-caps PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-plan-caps PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-plan-caps PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-plan-caps PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-plan-caps PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-plan-caps COMMAND test-sycl-plan-caps)
set_tests_properties(test-sycl-plan-caps PROPERTIES
    LABELS "sycl;h6a;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Test: the re-plan hooks ggml_backend_sycl_synchronize_for_replan and
# ggml_backend_sycl_graph_invalidate (llama.cpp-zhcn).  Refusals run anywhere; the
# context arms need a card, so the registration pins level_zero:0,1 and supplies
# GGML_SYCL_TEST_REPLAN_DEVICE=1; a bare run of the binary without it skips the
# context arms and exits 77, which ctest reports as skipped.  A registration
# that left the variable out would report Skipped on a pinned run and prove nothing.
add_executable(test-sycl-replan-hooks
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-replan-hooks.cpp
)
target_include_directories(test-sycl-replan-hooks PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-replan-hooks PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-replan-hooks PRIVATE ${TENSOR_PLACEMENT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-replan-hooks PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-replan-hooks PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-replan-hooks COMMAND test-sycl-replan-hooks)
set_tests_properties(test-sycl-replan-hooks PROPERTIES
    LABELS "sycl;h6a;tdd"
    ENVIRONMENT "GGML_SYCL_TEST_REPLAN_DEVICE=1;ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif()

# Test: ggml_sycl_get_tensor_usage() (ggml-sycl.cpp) -- the production entry
# point wrapping infer_tensor_usage() with a name->usage cache -- must
# classify real ggml_tensor objects (via ggml_new_tensor_2d + ggml_set_name)
# the same way the pure name classifier does. Registered at 3c8f296fd, lost
# with the rest of the tests/CMakeLists.txt registrations (llama.cpp-0igs);
# restored here as it directly complements test-sycl-tensor-placement above.
#
# CPU-only by construction: creates tensors through the CPU backend and never
# touches a SYCL device or queue.
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-tensor-usage
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-tensor-usage.cpp
)
target_include_directories(test-sycl-tensor-usage PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-tensor-usage PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-tensor-usage PRIVATE "-fsycl")
target_compile_definitions(test-sycl-tensor-usage PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-tensor-usage PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-tensor-usage PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-tensor-usage COMMAND test-sycl-tensor-usage)
set_tests_properties(test-sycl-tensor-usage PROPERTIES
    LABELS "sycl;moe;tensor-placement;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Test: ggml_backend_sycl_buffer_reset's COMPUTE branch must bound the compute
# buffer's tensor_extras vector across repeated graph REBUILDS, not just
# repeated graph REUSES (llama.cpp-dfo0, plan task L2). Alternates two
# differently-shaped graphs through ggml_backend_sched, each built in a fresh
# ggml_context over the same raw mem_buffer (mirrors llm_graph_result::reset,
# src/llama-graph.cpp), and reads the post-release extras count via the
# GGML_SYCL_PRIVATE_TESTING-only debug accessor -- ggml_backend_sched does not
# hand test code the compute buffer it allocates internally, so the accessor
# is process-global by design; single-threaded test use only.
#
# Loads no model (a synthetic Q8_0 weight, allocated once) and runs a tiny
# fixed-size graph 20 times: not in the model-loading OOM-hazard family this
# repo tracks (test-llama-archs, test-thread-safety, test-backend-ops), so no
# never-loop caveat applies here. RUN_SERIAL TRUE is still set below, matching
# every other gpu-serial-labelled GPU test in this repo (test-layout-cache,
# tests/CMakeLists.txt:2242; test-sycl-mmvq-q8-0-soa-numerics,
# tests/CMakeLists.txt:2307) -- one GPU test process at a time on this host,
# regardless of OOM risk (llama.cpp-dfo0 plan task L2, quality review
# c-z4cf #2, round-2 citation fix c-b7j9 #1).
endif() # static SYCL backend fixture

# llama.cpp-h9uv: right-sizing ggml_tensor_extra_gpu. Pure compile-time
# static_assert checks over common.hpp -- no GPU, and no construction of
# a ggml_tensor_extra_gpu (which would need mem-handle.cpp/unified-cache.cpp
# linked in, like test-sycl-runtime-alloc above). common.hpp still needs
# SYCL headers (sycl::event, dpct::event_ptr) to parse, so this compiles
# with -fsycl and links IntelSYCL::SYCL_CXX, but touches no device at
# runtime and builds in seconds, not the minutes those direct-source
# fixtures take.
#
# Registered here rather than up near test-sycl-moe-fused-transaction: this
# target's GGML_SYCL_DNNL=${GGML_SYCL_DNNL} compile definition needs that
# variable already set. GGML_SYCL_DNNL defaults to 0 near the top of this
# file and is only set to 1 later (after find_package(DNNL)), so a
# registration above that point silently expands to
# `-DGGML_SYCL_DNNL=` (empty), which fails every `#if GGML_SYCL_DNNL` in
# common.hpp/unified-cache.hpp with "expected value in expression" --
# the same class of ordering bug as the sycl-unified-private-seams Python
# test's find_package(Python3) above it. Down here, alongside the other
# tests that already depend on it, is registration-order-safe.
# It needs SYCL_LINK_ONLY_TEST_OPTIONS (-fsycl -Wno-narrowing) per rule 1
# above solely because common.hpp pulls in SYCL headers for sycl::event and
# dpct::event_ptr -- there is no device kernel here and no ggml-sycl link.
# ggml-base is for the GGML_ABORT in device-slots.hpp.
add_executable(test-sycl-extra-gpu-size
    tests/test-sycl-extra-gpu-size.cpp)
target_include_directories(test-sycl-extra-gpu-size PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-extra-gpu-size PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-extra-gpu-size PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-extra-gpu-size PRIVATE ggml-base)
target_compile_definitions(test-sycl-extra-gpu-size PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
set_target_properties(test-sycl-extra-gpu-size PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-extra-gpu-size COMMAND test-sycl-extra-gpu-size)
set_tests_properties(sycl-extra-gpu-size PROPERTIES
    # No ONEAPI_DEVICE_SELECTOR: this test never creates a queue. LD_LIBRARY_PATH
    # is still needed -- the binary links the SYCL runtime because of the headers.
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    LABELS "sycl;memory;host;tdd"
    TIMEOUT 30
)

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-compute-buffer-extra-reuse
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-compute-buffer-extra-reuse.cpp
)
target_include_directories(test-sycl-compute-buffer-extra-reuse PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-compute-buffer-extra-reuse PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-compute-buffer-extra-reuse PRIVATE "-fsycl")
target_compile_definitions(test-sycl-compute-buffer-extra-reuse PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_backend_sycl_debug_last_compute_buffer_extra_count() exists only under
# GGML_SYCL_PRIVATE_TESTING; the ordinary DSO does not export it.
target_link_libraries(test-sycl-compute-buffer-extra-reuse PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-compute-buffer-extra-reuse COMMAND test-sycl-compute-buffer-extra-reuse)
set_tests_properties(test-sycl-compute-buffer-extra-reuse PROPERTIES
    LABELS "sycl;memory;compute-buffer;tensor-extras;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# llama.cpp-23mk S3-3 (G6): the three oneDNN wrappers outside ggml-sycl.cpp that ask for a scratchpad decline
# without writing, and their callers fall through to the SYCL kernel. A real decline cannot be provoked (every
# family asks for 0 B), so the PRIVATE_TESTING seam ggml_sycl_test_inject_scratchpad_decline forces one at each
# wrapper's decision and counts what the site did. Each arm computes one small graph twice (seam off, seam on) on
# one backend context and checks the counters (the positive control) and the output against a host reference.
# The softmax and MUL oneDNN paths are opt-in and skip graph recording, hence the three variables below.
# Touches the GPU with tiny graphs and loads no model; labelled mem-handle so a sweep leaves it to the lead.
# Unlike the direct-source fixtures (test-fattn-packed-k-lifecycle and the like) this test compiles no device code of its own
# and calls no Level Zero API, so it does not repeat -fsycl-targets, the split-barrier -Xspirv-translator options or
# ${LEVEL_ZERO_LOADER}: ggml-sycl-private-fixtures hands it the backend's own COMPILE/LINK options (its link line carries
# -fsycl-targets=intel_gpu_bmg_g21,intel_gpu_bmg_g31,spir64 and the three split-barrier options, verified with
# `ninja -t commands test-sycl-dnnl-decline-fallthrough`), the same arrangement as test-sycl-compute-buffer-extra-reuse.
if (NOT GGML_BACKEND_DL AND GGML_SYCL_DNNL)
add_executable(test-sycl-dnnl-decline-fallthrough
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-dnnl-decline-fallthrough.cpp
)
target_include_directories(test-sycl-dnnl-decline-fallthrough PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-dnnl-decline-fallthrough PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-dnnl-decline-fallthrough PRIVATE "-fsycl")
target_compile_definitions(test-sycl-dnnl-decline-fallthrough PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-dnnl-decline-fallthrough PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-dnnl-decline-fallthrough COMMAND test-sycl-dnnl-decline-fallthrough)
set_tests_properties(test-sycl-dnnl-decline-fallthrough PROPERTIES
    LABELS "sycl;mem-handle;gpu-serial;decline"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_DISABLE_GRAPH=1;GGML_SYCL_ONEDNN_SOFTMAX=1;GGML_SYCL_ONEDNN_MUL=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 180
)

if (GGML_SYCL_F16 AND GGML_SYCL_DNNL)
    add_test(NAME test-sycl-f16-dot4-decline COMMAND test-sycl-dnnl-decline-fallthrough --dot4)
    set_tests_properties(test-sycl-f16-dot4-decline PROPERTIES
        LABELS "sycl;device;mem-handle;gpu-serial;decline"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;GGML_SYCL_DISABLE_GRAPH=1;GGML_SYCL_F16_DOT4=tiled"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 180)

    # Manual exact-bit diagnostic. Do not enroll this in a model or device sweep.
    add_executable(test-q4r-shared-gate EXCLUDE_FROM_ALL ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-q4r-shared-gate.cpp)
    target_compile_options(test-q4r-shared-gate PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-q4r-shared-gate PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_libraries(test-q4r-shared-gate PRIVATE ggml-base ggml ggml-sycl)

    add_executable(test-sycl-f16-dot4 ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-f16-dot4.cpp)
    target_compile_options(test-sycl-f16-dot4 PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-sycl-f16-dot4 PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_libraries(test-sycl-f16-dot4 PRIVATE ggml-base ggml ggml-sycl)
    add_test(NAME test-sycl-f16-dot4 COMMAND test-sycl-f16-dot4)
    set_tests_properties(test-sycl-f16-dot4 PROPERTIES
        LABELS "sycl;device;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_F16_DOT4=1;GGML_SYCL_GRAPH_MIN_NODES=1;GGML_SYCL_KERNEL_PROFILE=1;GGML_SYCL_QUEUE_PROFILING=1"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 180)
endif()

# The batched F32 MUL_MAT route: a batched F32 x F32 MUL_MAT on dense activations is one oneDNN matmul. Each case
# computes one MUL_MAT graph on the SYCL backend and counts the "dnnl_gemm" site through the PRIVATE_TESTING seam (one
# submission for a taken case, one per plane after an injected decline and for a declined node), and compares the
# output with the loop's and with a double-precision reference. It includes gemm.hpp to clear and read the oneDNN
# primitive cache, so it prints the scratchpad the route's primitive asks for. GGML_SYCL_DISABLE_GRAPH=1: the route
# declines while a command graph records. Touches the GPU with single-op graphs (at most ~205 MB) and loads no model;
# labelled mem-handle so a sweep leaves it to the lead. Built the same way as the test above.
add_executable(test-sycl-mul-mat-f32-batched-device
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mul-mat-f32-batched-device.cpp
)
target_include_directories(test-sycl-mul-mat-f32-batched-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-mul-mat-f32-batched-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-mul-mat-f32-batched-device PRIVATE "-fsycl")
target_compile_definitions(test-sycl-mul-mat-f32-batched-device PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-mul-mat-f32-batched-device PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-mul-mat-f32-batched-device COMMAND test-sycl-mul-mat-f32-batched-device)
set_tests_properties(test-sycl-mul-mat-f32-batched-device PROPERTIES
    LABELS "sycl;device;mem-handle;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_DISABLE_GRAPH=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# The BF16 weight's oneDNN route: above SKINNY_MAX_COLS columns a dense BF16 MUL_MAT is a bf16 copy of its activations
# and one oneDNN bf16 x bf16 -> f32 GEMM. Each case computes one MUL_MAT graph on the SYCL backend (the weight in a
# WEIGHTS buffer), counts the "dnnl_gemm" site through the PRIVATE_TESTING seam (a query and one submission for a taken
# case, none for a declined one, the native kernel after a decline injected on either call), and compares the output
# with double references over bf16(x) and F32 x and with the native kernel's. It also runs the route on an empty planned
# buffer, with the walk's grows limited below the route's copy (the graph must still compute), and on strided src1,
# strided dst and three-plane src1 layouts. GGML_SYCL_DISABLE_GRAPH=1: the route declines while
# a command graph records. The second registration runs the cases with the route switched off (GGML_SYCL_ONEDNN_PP=0)
# and expects none to reach gemm(). Touches the GPU with single-op graphs (at most ~75 MB) and loads no model;
# labelled mem-handle so a sweep leaves it to the lead. Built the same way as the test above.
add_executable(test-sycl-bf16-onednn-mul-mat-device
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-bf16-onednn-mul-mat-device.cpp
)
target_include_directories(test-sycl-bf16-onednn-mul-mat-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-bf16-onednn-mul-mat-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-bf16-onednn-mul-mat-device PRIVATE "-fsycl")
target_compile_definitions(test-sycl-bf16-onednn-mul-mat-device PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-bf16-onednn-mul-mat-device PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-bf16-onednn-mul-mat-device COMMAND test-sycl-bf16-onednn-mul-mat-device)
set_tests_properties(test-sycl-bf16-onednn-mul-mat-device PROPERTIES
    LABELS "sycl;bf16;device;mem-handle;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_DISABLE_GRAPH=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)
add_test(NAME test-sycl-bf16-onednn-mul-mat-device-opt-out
         COMMAND test-sycl-bf16-onednn-mul-mat-device --expect-opt-out)
set_tests_properties(test-sycl-bf16-onednn-mul-mat-device-opt-out PROPERTIES
    LABELS "sycl;bf16;device;mem-handle;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_DISABLE_GRAPH=1;GGML_SYCL_ONEDNN_PP=0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)
endif()
# llama.cpp-9qjy: a BF16 dense weight uploaded to the SYCL backend is admitted by
# supports_op and computed natively from the BF16 bytes through the real dispatch
# (the kernel arithmetic alone is test-sycl-bf16-mul-mat above). Synthetic ~1 MB
# weight, three tiny graphs: no model load, not in the OOM-hazard family. Pinned to
# level_zero:1 like its siblings; SKIP_RETURN_CODE 77 renders "no device" as skipped.
add_executable(test-sycl-bf16-mul-mat-backend
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-bf16-mul-mat-backend.cpp
)
target_include_directories(test-sycl-bf16-mul-mat-backend PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-bf16-mul-mat-backend PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-bf16-mul-mat-backend PRIVATE "-fsycl")
target_compile_definitions(test-sycl-bf16-mul-mat-backend PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-bf16-mul-mat-backend PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-bf16-mul-mat-backend PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-bf16-mul-mat-backend COMMAND test-sycl-bf16-mul-mat-backend)
set_tests_properties(test-sycl-bf16-mul-mat-backend PROPERTIES
    LABELS "sycl;bf16;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Capability probe and microbenchmark for dense BF16 weights on oneDNN: whether bf16 x bf16 -> f32 and the two mixed
# f32 x bf16 orientations create on this card, which implementation and scratchpad oneDNN picks, and their device
# time against the native kernel (mul-mat-bf16.hpp, compiled here directly) and against the F32 -> BF16 activation
# conversion. Standalone like test-sycl-onednn-mxfp4-feasibility: SYCL, oneDNN and the header-only kernel, no
# backend. About 40 MB of device memory, no model. Its kernels are JIT-compiled for spir64 and warmed before timing.
# Lead-run once per card: the ENVIRONMENT pins the B50, and the B70 run invokes the binary directly. Labelled
# mem-handle so a sweep leaves it to the lead. 77 = could not probe (no GPU, no oneDNN build, engine creation failed).
add_executable(test-sycl-bf16-onednn-probe
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-bf16-onednn-probe.cpp
)
target_include_directories(test-sycl-bf16-onednn-probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-bf16-onednn-probe PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-bf16-onednn-probe PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-bf16-onednn-probe PRIVATE
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-bf16-onednn-probe PRIVATE ggml-base)
if (GGML_SYCL_DNNL)
    target_link_libraries(test-sycl-bf16-onednn-probe PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-bf16-onednn-probe PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-bf16-onednn-probe COMMAND test-sycl-bf16-onednn-probe)
set_tests_properties(test-sycl-bf16-onednn-probe PROPERTIES
    LABELS "sycl;bf16;onednn;device;mem-handle;gpu-serial"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# Task 24, step 0 (Inkling 2 Mini plan): the device and host cost of one oneDNN bf16 x bf16 -> f32 strict GEMM per
# active expert, on 128 distinct experts at Inkling's two expert shapes and n = 16 to 128 rows, and a whole prompt node
# against the BF16 direct kernel (moe-bf16-direct.cpp, compiled in) from 16 to 512 tokens. Standalone like the probe
# above: SYCL, oneDNN, the deterministic attribute header and the backend-free kernel, no backend. About 1.6 GB of
# device memory. A measurement for the lead, not a gate, so it registers no ctest and is not part of `all`: the lead
# builds it by name and runs it once on the B70 (the command is in the file header).
add_executable(test-sycl-bf16-expert-gemm-bench EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-bf16-expert-gemm-bench.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/moe-bf16-direct.cpp
)
target_include_directories(test-sycl-bf16-expert-gemm-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-bf16-expert-gemm-bench PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-bf16-expert-gemm-bench PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-sycl-bf16-expert-gemm-bench PRIVATE
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-bf16-expert-gemm-bench PRIVATE ggml-base)
if (GGML_SYCL_DNNL)
    target_link_libraries(test-sycl-bf16-expert-gemm-bench PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-bf16-expert-gemm-bench PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-bf16-expert-gemm-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# llama.cpp-asdt (plan task L2b): the tiered KV buffer's per-VIEW-tensor
# extras must stay bounded across repeated graph rebuilds, the same property
# test-sycl-compute-buffer-extra-reuse checks for the COMPUTE buffer above.
# Allocates real K/V tensors through ggml_backend_sycl_kv_buffer_type via a
# synthetic single-device placement plan (GGML_SYCL_PRIVATE_TESTING-only
# test_set_kv_placement_plan), then alternates two graph shapes through
# ggml_backend_sched, each building fresh views of those K/V tensors in a
# fresh ggml_context over the same raw mem_buffer (mirrors
# llm_graph_result::reset, src/llama-graph.cpp), and reads the tiered KV
# buffer's view_extras count via the GGML_SYCL_PRIVATE_TESTING-only debug
# accessor ggml_backend_sycl_debug_last_kv_view_extra_count().
#
# Loads no model (synthetic tiny K/V tensors, N_LAYERS=3): not in the
# model-loading OOM-hazard family this repo tracks (test-llama-archs,
# test-thread-safety, test-backend-ops). RUN_SERIAL TRUE is still set below,
# matching every other gpu-serial-labelled GPU test in this repo.
#
# It also checks that the buffer releases the extras its init_tensor made for
# its own K/V tensors: it reserves a small VRAM arena when the process has
# none and counts mem_handle chunk leases at the tensor_extra site before the
# buffer, after init and after the free. Because it allocates on the GPU it
# carries `mem-handle`, so the form 2 sweep leaves it to the serial
# `-L 'cache|mem-handle'` family.
#
# Shares the enclosing `if (NOT GGML_BACKEND_DL)` opened above for
# test-sycl-compute-buffer-extra-reuse rather than opening a redundant nested
# one -- both tests close together at the single endif below.
add_executable(test-sycl-kv-view-extra-reuse
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-kv-view-extra-reuse.cpp
)
target_include_directories(test-sycl-kv-view-extra-reuse PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-kv-view-extra-reuse PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-kv-view-extra-reuse PRIVATE "-fsycl")
target_compile_definitions(test-sycl-kv-view-extra-reuse PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_backend_sycl_debug_last_kv_view_extra_count() and
# ggml_sycl::test_set_kv_placement_plan() exist only under
# GGML_SYCL_PRIVATE_TESTING; the ordinary DSO does not export them.
target_link_libraries(test-sycl-kv-view-extra-reuse PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-kv-view-extra-reuse COMMAND test-sycl-kv-view-extra-reuse)
set_tests_properties(test-sycl-kv-view-extra-reuse PROPERTIES
    LABELS "sycl;memory;kv;tensor-extras;gpu-serial;mem-handle"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Exact-owner weight-usage regression: concurrent LIVE A/B models classify a
# same-name tensor differently, then A is reactivated. The lookup must follow
# the exact ModelToken and load boundaries must not clear another live owner.
# This fixture loads no model and performs no GPU work.
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-cross-model-weight-usage
    tests/test-cross-model-weight-usage.cpp
)
target_include_directories(test-cross-model-weight-usage PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-cross-model-weight-usage PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-cross-model-weight-usage PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-cross-model-weight-usage PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-cross-model-weight-usage PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-cross-model-weight-usage PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME cross-model-weight-usage COMMAND test-cross-model-weight-usage)
set_tests_properties(cross-model-weight-usage PROPERTIES
    LABELS "sycl;moe;tensor-placement;cross-model;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Owner-scoped canonical-checksum diagnostic (llama.cpp-x3ou). Two LIVE models
# capture the same tensor name with different data; reactivating the first must
# read its OWN row. Keying the map by bare name fails check 5 alone. Loads no
# model and performs no GPU compute -- it drives the lifecycle C API only.
# The labels deliberately omit cache/residency/mem-handle: the full-sweep
# command in CLAUDE.md excludes those with -LE, and a gate named after what it
# guards is no use if the sweep silently drops it.
add_executable(test-canonical-checksum-owner-scope
    tests/test-canonical-checksum-owner-scope.cpp
)
target_include_directories(test-canonical-checksum-owner-scope PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-canonical-checksum-owner-scope PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-canonical-checksum-owner-scope PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-canonical-checksum-owner-scope PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-canonical-checksum-owner-scope PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-canonical-checksum-owner-scope PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME canonical-checksum-owner-scope COMMAND test-canonical-checksum-owner-scope)
set_tests_properties(canonical-checksum-owner-scope PROPERTIES
    LABELS "sycl;cross-model;diagnostic;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Test: ggml_sycl_classify_tensor() (ggml-sycl.cpp) -- the dense/expert/other
# classifier used for tiered-memory buffer-type routing, distinct from
# tensor_usage/expert_tensor_role above. Registered at 3c8f296fd with bare
# assert() only, which -O3 -DNDEBUG (this project's Release flags) compiles
# out entirely, leaving `return 0` as the sole exit path (llama.cpp-0igs).
# 50723136a already added the `#undef NDEBUG` fix to the source; only the
# registration itself was missing.
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-tensor-placement
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-tensor-placement.cpp
)
target_include_directories(test-tensor-placement PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-tensor-placement PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-tensor-placement PRIVATE "-fsycl")
target_compile_definitions(test-tensor-placement PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-tensor-placement PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-tensor-placement COMMAND test-tensor-placement)
set_tests_properties(test-tensor-placement PROPERTIES
    LABELS "sycl;moe;tensor-placement;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

set(RESIDENCY_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
# llama.cpp-u2mz removed four members of this loop --
# test-sycl-moe-token-major-metadata, test-sycl-moe-direct-final-token-major-bridge,
# test-sycl-moe-glu-q8-artifact-policy and test-sycl-moe-glu-q8-fused-store-policy.
# Each drove a `test_moe_*` helper that exists once in ggml-sycl.cpp (definition)
# plus once in ggml-sycl-test.hpp (declaration) and is called by no production
# path, so a green from them said nothing about the shipped backend. See the
# commit message and docs/backend/sycl-test-inventory.md.
# Tests that read repo sources at run time locate the tree through
# LLAMA_CPP_SOURCE_ROOT (candidate_roots() in each). It is an absolute -D because
# when scripts/sycl-build.sh runs ccache with base_dir (the default; off with
# GGML_SYCL_CCACHE_BASE_DIR=0), ccache rewrites the source path -- and so
# __FILE__ -- relative to the build directory; it leaves -D values alone
# (llama.cpp-vuy0).
get_filename_component(GGML_SYCL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(GGML_SYCL_SOURCE_READING_TESTS
    test-sycl-moe-fused-down-sum-policy
    test-sycl-moe-direct-final-scratch-plan
    test-sycl-moe-same-expert-grouping
    test-sycl-moe-fusion-noactivation
    test-sycl-moe-sequence-graphlet-policy
)
foreach(_residency_test
    test-sycl-mem-handle-lifetime
    test-sycl-residency-reservation
    test-sycl-descriptor-retention
    test-sycl-moe-residency-preflight
    test-sycl-residency-diagnostics
    test-sycl-moe-fused-down-sum-policy
    test-sycl-moe-direct-final-scratch-plan
    test-sycl-moe-same-expert-grouping
    test-sycl-moe-gateup-prepack-policy
    test-sycl-moe-gateup-prepack-scratch
    test-sycl-moe-xmx-tiled-single-layout-policy
    test-sycl-moe-xmx-tiled-single-layout-planner
    test-sycl-moe-xmx-tiled-materialization
    test-sycl-moe-fusion-noactivation
    test-sycl-moe-sequence-graphlet-policy
)
    add_executable(${_residency_test}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/${_residency_test}.cpp
    )
    target_include_directories(${_residency_test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(${_residency_test} PRIVATE ${RESIDENCY_TEST_SYCL_OPTIONS})
    target_link_options(${_residency_test} PRIVATE ${RESIDENCY_TEST_SYCL_OPTIONS})
    target_compile_definitions(${_residency_test} PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        GGML_SYCL_PRIVATE_TESTING=1
    )
    if (_residency_test IN_LIST GGML_SYCL_SOURCE_READING_TESTS)
        target_compile_definitions(${_residency_test} PRIVATE
            LLAMA_CPP_SOURCE_ROOT="${GGML_SYCL_REPO_ROOT}")
    endif()
    target_link_libraries(${_residency_test} PRIVATE ggml-sycl-private-fixtures)
    add_test(NAME ${_residency_test} COMMAND ${_residency_test})
    # LABELS drop the old "cache;residency;mem-handle" -- see rule 2 above
    # (llama.cpp-vrko).  This loop was the LAST holdout in this file: every
    # other block here already follows rule 2, which is why the string reads
    # like the pre-rule vocabulary it is.
    #
    # The three dropped words are the throttled sweep's -LE denylist, so they
    # excluded all 15 members from the only sweep that would run them -- and
    # that is how test-sycl-moe-sequence-graphlet-policy's exit(1)-since-birth
    # state went unnoticed for six weeks.  Rule 2's criterion for carrying them
    # is membership of the GPU-allocating OOM-hazard family, and none of these
    # 15 qualifies.  Checked per file, not assumed from the loop's name: no
    # member calls ggml_backend_sycl_init, ggml_backend_graph_compute,
    # sycl::malloc*, or constructs a sycl::queue/device.  They operate on
    # stack-local unified_cache_entry PODs, mem_handle metadata constructors
    # (from_direct / from_arena_zone / from_weight_lease_snapshot over stack
    # storage), and -- for most of the moe-* members -- runtime source-text
    # greps of the repo tree via <fstream>.  The only apparent counter-example
    # is the sequence-graphlet-policy member's three "sycl::malloc"/
    # "malloc_device" hits, and all three are string literals it greps FOR
    # (:485, :1227, :1332), which is the "with strings stripped" caveat in the
    # ticket.  The u2mz inventory independently classifies that member CPU-ONLY.
    #
    # Sweep membership therefore changes: all 15 were excluded from CLAUDE.md's
    # form-2 throttled sweep and are now included.  That is the point, and it is
    # safe at the -j 1 that form 2 mandates because none of them allocates.
    #
    # Deliberately UNDER-claimed rather than re-topiced.  The 15 are not
    # homogeneous (11 moe-*, 4 handle/residency-diagnostics) and they share ONE
    # property line, so any topic word would be false for some member -- the
    # defect this ticket is about.  "sycl;hostonly;tdd" is true of all 15.
    # Topic selection stays available by name: ctest -R 'moe-.*-policy' etc.,
    # which CLAUDE.md already recommends over label filters.
    #
    # ⚠️ Consequence for CLAUDE.md's form 3, `ctest -L residency`: after this
    # change NO registration in the tree carries a "residency" label, so that
    # command matches zero tests and exits 0 -- a vacuous pass (llama.cpp-5exz's
    # shape).  "cache" and "mem-handle" still resolve, to
    # test-unified-cache-unpin-event (tests/CMakeLists.txt:1425), which is a
    # real device test.  Form 3 needs rewording; raised with the lead.
    set_tests_properties(${_residency_test} PROPERTIES
        LABELS "sycl;hostonly;tdd"
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 120
    )
endforeach()

# ---------------------------------------------------------------------------
# llama.cpp-0igs restoration batch 1: registrations lost near 4974bf53c,
# restored from known-good blocks at 3c8f296fd and adapted to the current
# ggml-base/ggml/ggml-sycl link topology (the old blocks link bare `ggml`,
# which no longer pulls in ggml-sycl as a separate shared library). Selected
# for this batch because each covers a subsystem this branch's 305 commits
# changed (unified cache, mem_handle, KV tier, MoE weight/expert
# classification, fattn dispatch) and none submit device work directly in
# the test itself (a cost/timing probe, see llama.cpp-u2mz).
# ---------------------------------------------------------------------------
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-weight-key-stability
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-weight-key-stability.cpp
)
target_include_directories(test-sycl-weight-key-stability PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-weight-key-stability PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-weight-key-stability PRIVATE "-fsycl")
target_compile_definitions(test-sycl-weight-key-stability PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-weight-key-stability PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-weight-key-stability PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-weight-key-stability COMMAND test-sycl-weight-key-stability)
set_tests_properties(test-sycl-weight-key-stability PROPERTIES
    LABELS "sycl;moe;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-tensor-classification
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-tensor-classification.cpp
)
target_include_directories(test-tensor-classification PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-tensor-classification PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-tensor-classification PRIVATE "-fsycl")
target_compile_definitions(test-tensor-classification PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-tensor-classification PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-tensor-classification PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-tensor-classification COMMAND test-tensor-classification)
set_tests_properties(test-tensor-classification PROPERTIES
    LABELS "sycl;moe;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-kv-planned-device-materialization
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-kv-planned-device-materialization.cpp
)
target_include_directories(test-sycl-kv-planned-device-materialization PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-kv-planned-device-materialization PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-kv-planned-device-materialization PRIVATE "-fsycl")
target_compile_definitions(test-sycl-kv-planned-device-materialization PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# GGML_USE_SYCL arrives with ggml-sycl-private-fixtures (ggml-private-test-registry publishes it).
target_link_libraries(test-sycl-kv-planned-device-materialization PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-kv-planned-device-materialization COMMAND test-sycl-kv-planned-device-materialization)
# Two cards, not one: this fixture's own main() defaults the selector to
# "level_zero:0,1" and its cases materialize across both. Narrowing it to the
# single validation card the other pins use would change what it tests.
# "cache", not "hostonly": it builds a real unified cache on each card and allocates
# through it, the GPU-allocating family rule 2 describes, so it runs by name or in the
# serial cache|mem-handle pass.
set_tests_properties(test-sycl-kv-planned-device-materialization PROPERTIES
    LABELS "sycl;kv;cache;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # Every skip path (no SYCL build, fewer than two devices) exits 77 so it
    # reads as a skip, not a pass.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-q8-scratch
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-q8-scratch.cpp
)
target_include_directories(test-sycl-moe-q8-scratch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-q8-scratch PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-q8-scratch PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-q8-scratch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-q8-scratch PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-q8-scratch PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-moe-q8-scratch COMMAND test-sycl-moe-q8-scratch)
set_tests_properties(test-sycl-moe-q8-scratch PROPERTIES
    LABELS "sycl;moe;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-onednn-pack-m-propagation
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-onednn-pack-m-propagation.cpp
)
target_include_directories(test-sycl-onednn-pack-m-propagation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-onednn-pack-m-propagation PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-onednn-pack-m-propagation PRIVATE "-fsycl")
target_compile_definitions(test-sycl-onednn-pack-m-propagation PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-onednn-pack-m-propagation PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-onednn-pack-m-propagation PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-onednn-pack-m-propagation COMMAND test-sycl-onednn-pack-m-propagation)
# SKIP_RETURN_CODE must land in the same change as the test's exit-77 skip paths
# (llama.cpp-vexg): without it ctest scores 77 as a hard failure, turning a
# legitimate skip on a device-less runner into a red test.
set_tests_properties(test-sycl-onednn-pack-m-propagation PROPERTIES
    LABELS "sycl;onednn;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-weight-key-uniqueness
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-weight-key-uniqueness.cpp
)
target_include_directories(test-sycl-weight-key-uniqueness PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-weight-key-uniqueness PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-weight-key-uniqueness PRIVATE "-fsycl")
target_compile_definitions(test-sycl-weight-key-uniqueness PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-weight-key-uniqueness PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-weight-key-uniqueness PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-weight-key-uniqueness COMMAND test-sycl-weight-key-uniqueness)
set_tests_properties(test-sycl-weight-key-uniqueness PROPERTIES
    LABELS "sycl;moe;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-unified-cache-integrity
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-unified-cache-integrity.cpp
)
target_include_directories(test-unified-cache-integrity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-unified-cache-integrity PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-unified-cache-integrity PRIVATE "-fsycl")
target_compile_definitions(test-unified-cache-integrity PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-unified-cache-integrity PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-unified-cache-integrity PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-unified-cache-integrity COMMAND test-unified-cache-integrity)
set_tests_properties(test-unified-cache-integrity PROPERTIES
    LABELS "sycl;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-fattn-onednn-materialization
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-onednn-materialization.cpp
)
target_include_directories(test-sycl-fattn-onednn-materialization PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fattn-onednn-materialization PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fattn-onednn-materialization PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fattn-onednn-materialization PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-fattn-onednn-materialization PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-fattn-onednn-materialization PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-fattn-onednn-materialization COMMAND test-sycl-fattn-onednn-materialization)
# GGML_SYCL_FA_ONEDNN_MATERIALIZE=1 here is load-bearing, not tuning.  The owner
# flipped the shipped oneDNN FA default to DIRECT on 2026-08-10 (llama.cpp-olpg),
# and everything this test is about -- the descriptor's `required` flag, the dense
# target byte size, and the device K/V repack whose handles must resolve -- exists
# only in the opt-in state: under DIRECT the planner never returns
# MATERIALIZE_REQUIRED, materialize_kv no-ops, and the handles are empty by design.
# So the test is pinned to the state that reaches its subject.
# It deliberately does NOT assert plan polarity in either direction; that contract
# belongs to test-sycl-fattn-onednn-gates, which runs all three states.  See
# llama.cpp-pp72 (cluster C1).
set_tests_properties(test-sycl-fattn-onednn-materialization PROPERTIES
    LABELS "sycl;fattn;onednn;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_FA_ONEDNN_MATERIALIZE=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-fattn-xmx-policy
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-xmx-policy.cpp
)
target_include_directories(test-sycl-fattn-xmx-policy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fattn-xmx-policy PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fattn-xmx-policy PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fattn-xmx-policy PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    LLAMA_CPP_SOURCE_ROOT="${GGML_SYCL_REPO_ROOT}"
)
target_link_libraries(test-sycl-fattn-xmx-policy PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-fattn-xmx-policy PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-fattn-xmx-policy COMMAND test-sycl-fattn-xmx-policy)
set_tests_properties(test-sycl-fattn-xmx-policy PROPERTIES
    LABELS "sycl;fattn;xmx;tdd;0igs-batch1"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
# D=512 tile decode flash-attention numerics guard (llama.cpp-zwsj / plan Task
# P3, llama.cpp-ebxw part 2): builds a real GGML_OP_FLASH_ATTN_EXT op at
# ne01=1 through the public backend API (ggml_backend_sycl_init + graph
# compute), so it needs no private-fixtures layout-override seam -- unlike
# test-q8-0-layout-cache-path-mmvq.cpp, this op is not a cached dense weight,
# so a plain device buffer allocation exercises the real dispatch. Registered
# in the SHAPE of that file's registration per the task brief: ENVIRONMENT
# with LD_LIBRARY_PATH + ONEAPI_DEVICE_SELECTOR=level_zero:1, LABELS, TIMEOUT,
# no PASS_REGULAR_EXPRESSION (the test's own pass/fail line is validated by
# its exit code, not a log-scraped regex).
add_executable(test-sycl-fattn-tile-d512-decode
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-tile-d512-decode.cpp
)
target_include_directories(test-sycl-fattn-tile-d512-decode PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fattn-tile-d512-decode PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fattn-tile-d512-decode PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fattn-tile-d512-decode PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-fattn-tile-d512-decode PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-fattn-tile-d512-decode PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-fattn-tile-d512-decode COMMAND test-sycl-fattn-tile-d512-decode)
set_tests_properties(test-sycl-fattn-tile-d512-decode PROPERTIES
    # No "0igs-batchN" token here, unlike the registrations this one is
    # modelled on (e.g. test-sycl-fattn-xmx-policy, test-sycl-fattn-onednn-*,
    # test-q8-0-layout-cache-path-mmvq): this test was added after that
    # batch closed and is not a member of it. The omission is deliberate,
    # not an oversight -- do not backfill a batch label just to match the
    # sibling registrations' shape.
    LABELS "sycl;fattn;tile;d512;decode;numerics;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
    SKIP_RETURN_CODE 77
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
# Flash-attention guard: a -inf-masked KV cell holding NaN/Inf in K or V must
# not reach the output. Compares every live FA kernel family (selected by
# shape and GGML_SYCL_FA_* environment) against the CPU reference path. GPU
# test: it allocates device buffers and runs kernels, so it is not host-only.
add_executable(test-sycl-fattn-masked-nonfinite
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-masked-nonfinite.cpp
)
target_include_directories(test-sycl-fattn-masked-nonfinite PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fattn-masked-nonfinite PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fattn-masked-nonfinite PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fattn-masked-nonfinite PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-fattn-masked-nonfinite PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-fattn-masked-nonfinite PRIVATE IntelSYCL::SYCL_CXX)
endif()
# One ctest per arm. Each arm pins its GGML_SYCL_FA_* environment and names
# itself in GGML_SYCL_FATTN_TEST_EXPECT, so the test verifies that environment
# and fails any case that does not reach the arm's expected kernel (see the
# ARMS table in the test source). RUN_SERIAL: every arm runs on the same B50,
# so a parallel ctest must not start two of them (or another GPU test) at once.
function(ggml_sycl_add_fattn_masked_arm arm)
    set(name test-sycl-fattn-masked-nonfinite-${arm})
    set(env
        "ONEAPI_DEVICE_SELECTOR=level_zero:1"
        "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        "GGML_SYCL_FATTN_TEST_EXPECT=${arm}"
        ${ARGN})
    add_test(NAME ${name} COMMAND test-sycl-fattn-masked-nonfinite)
    set_tests_properties(${name} PROPERTIES
        LABELS "sycl;fattn;masked;numerics;tdd"
        ENVIRONMENT "${env}"
        TIMEOUT 300
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
    )
endfunction()

ggml_sycl_add_fattn_masked_arm(noonednn GGML_SYCL_FA_ONEDNN=0)
ggml_sycl_add_fattn_masked_arm(v1pp GGML_SYCL_FA_ONEDNN=0 GGML_SYCL_FA_XMX_V1_PP=1)
ggml_sycl_add_fattn_masked_arm(noesimd GGML_SYCL_FA_ESIMD=0)
ggml_sycl_add_fattn_masked_arm(force-v2-decode GGML_SYCL_FA_FORCE_PATH=xmx-v2-decode)
ggml_sycl_add_fattn_masked_arm(force-v2-gqa GGML_SYCL_FA_FORCE_PATH=xmx-v2-gqa)
ggml_sycl_add_fattn_masked_arm(force-v2-gqa-split-packed GGML_SYCL_FA_FORCE_PATH=xmx-v2-gqa-split-packed)
ggml_sycl_add_fattn_masked_arm(force-tile GGML_SYCL_FA_FORCE_PATH=tile)

# The default arm routes D=128 and D=256 prefill to oneDNN SDPA, which still
# adds the -inf mask to the score and multiplies masked V by 0, so its
# poisoned cases fail by design until llama.cpp-t0f4 fixes that path. It is
# registered DISABLED so it shows as "Not Run (Disabled)" rather than green;
# t0f4's acceptance removes the DISABLED property.
ggml_sycl_add_fattn_masked_arm(default)
set_tests_properties(test-sycl-fattn-masked-nonfinite-default PROPERTIES DISABLED TRUE)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
# Q4R K1 (llama.cpp-xtyg): CPU/GPU parity of the Qwen4 attention layer, stage by stage, with no model.
# The SYCL binary opens a device, so it is NOT registered as a ctest: the lead runs it by hand under
# GPU.lock with a pinned selector (docs/design/sycl-kv-commits-with-fill.md, "K1: GPU attention parity").
# The host-only binary is the same source built with K1_NO_SYCL and no -fsycl; it runs the comparator
# self-test and the CPU-only plumbing control and opens no backend device.
add_executable(test-sycl-fattn-cpu-gpu-parity
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-cpu-gpu-parity.cpp
)
target_include_directories(test-sycl-fattn-cpu-gpu-parity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fattn-cpu-gpu-parity PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fattn-cpu-gpu-parity PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fattn-cpu-gpu-parity PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-fattn-cpu-gpu-parity PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-fattn-cpu-gpu-parity PRIVATE IntelSYCL::SYCL_CXX)
endif()

add_executable(test-sycl-fattn-cpu-gpu-parity-hostonly
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-cpu-gpu-parity.cpp
)
target_include_directories(test-sycl-fattn-cpu-gpu-parity-hostonly PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_definitions(test-sycl-fattn-cpu-gpu-parity-hostonly PRIVATE K1_NO_SYCL)
target_link_libraries(test-sycl-fattn-cpu-gpu-parity-hostonly PRIVATE ggml-base ggml ggml-cpu)

foreach(k1_mode self-test cpu-pair)
    add_test(NAME test-sycl-fattn-cpu-gpu-parity-${k1_mode}
        COMMAND test-sycl-fattn-cpu-gpu-parity-hostonly --${k1_mode})
    set_tests_properties(test-sycl-fattn-cpu-gpu-parity-${k1_mode} PROPERTIES
        LABELS "sycl;fattn;numerics;hostonly"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 300
        SKIP_RETURN_CODE 77
    )
endforeach()
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-kernel-selection
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-kernel-selection.cpp
)
target_include_directories(test-sycl-kernel-selection PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-kernel-selection PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-kernel-selection PRIVATE "-fsycl")
target_compile_definitions(test-sycl-kernel-selection PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-kernel-selection PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-kernel-selection PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-kernel-selection COMMAND test-sycl-kernel-selection)
set_tests_properties(test-sycl-kernel-selection PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-cold-start
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-cold-start.cpp
)
target_include_directories(test-cold-start PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-cold-start PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-cold-start PRIVATE "-fsycl")
target_compile_definitions(test-cold-start PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-cold-start PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-cold-start PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-cold-start COMMAND test-cold-start)
set_tests_properties(test-cold-start PROPERTIES
    LABELS "sycl;gpu-arch;tdd;0igs-batch1"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-unified-cache-concurrent
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-unified-cache-concurrent.cpp
)
target_include_directories(test-unified-cache-concurrent PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-unified-cache-concurrent PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-unified-cache-concurrent PRIVATE "-fsycl")
target_compile_definitions(test-unified-cache-concurrent PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-unified-cache-concurrent PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-unified-cache-concurrent PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-unified-cache-concurrent COMMAND test-unified-cache-concurrent)
set_tests_properties(test-unified-cache-concurrent PROPERTIES
    LABELS "sycl;hostonly;concurrency;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-handle-resolution
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-handle-resolution.cpp
)
target_include_directories(test-sycl-moe-handle-resolution PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-handle-resolution PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-handle-resolution PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-handle-resolution PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-handle-resolution PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-handle-resolution PRIVATE IntelSYCL::SYCL_CXX)
endif()
# Owner resolution across the load_end COMMITTING window (llama.cpp-mik6).
# Genuinely host-only: it opens no queue and loads no model, so it carries
# neither "cache"/"mem-handle" (reserved for the GPU-allocating OOM-hazard
# family) nor a device selector -- the seam it reads is pure registry state.
add_executable(test-sycl-lifecycle-commit-window-owner
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-lifecycle-commit-window-owner.cpp
)
target_include_directories(test-sycl-lifecycle-commit-window-owner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-lifecycle-commit-window-owner PRIVATE "-fsycl")
target_link_options(test-sycl-lifecycle-commit-window-owner PRIVATE "-fsycl")
target_compile_definitions(test-sycl-lifecycle-commit-window-owner PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-lifecycle-commit-window-owner PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-lifecycle-commit-window-owner PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-lifecycle-commit-window-owner COMMAND test-sycl-lifecycle-commit-window-owner)
set_tests_properties(sycl-lifecycle-commit-window-owner PROPERTIES
    LABELS "sycl;lifecycle;owner;host;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# CPU-work predicate behind the CPU-activation buft selection (llama.cpp-38af).
# Host-only: it builds synthetic placement plans and asks the pure plan -> verdict
# seam; no queue, no device, no model.
add_executable(test-sycl-plan-cpu-work
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-plan-cpu-work.cpp
)
target_include_directories(test-sycl-plan-cpu-work PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-plan-cpu-work PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-plan-cpu-work PRIVATE "-fsycl")
target_compile_definitions(test-sycl-plan-cpu-work PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-plan-cpu-work PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-plan-cpu-work PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-plan-cpu-work COMMAND test-sycl-plan-cpu-work)
set_tests_properties(sycl-plan-cpu-work PROPERTIES
    LABELS "sycl;plan;host;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# llama.cpp-36j0 Task 7a: the per-layer stream list over a hand-built placement_plan. Host-only; built like the
# residency-summary test above (it links ggml-sycl for placement_plan) inside the same NOT GGML_BACKEND_DL guard.
add_executable(test-moe-stream-plan
    tests/test-moe-stream-plan.cpp
)
target_include_directories(test-moe-stream-plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-stream-plan PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-stream-plan PRIVATE "-fsycl")
target_compile_definitions(test-moe-stream-plan PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-stream-plan PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-stream-plan PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-moe-stream-plan COMMAND test-moe-stream-plan)
set_tests_properties(sycl-moe-stream-plan PROPERTIES
    LABELS "sycl;moe;ring;hostonly"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# llama.cpp-xod7 (plan Task 7b of llama.cpp-36j0): the prompt phase's pure parts (the stage-table key, the ids bitmap,
# the per-micro-batch plan index and its skip rule, fully-staged from the table, the reorderable and direct-copy
# predicates, the rates assembly). Host-only, built exactly like test-moe-stream-plan above; it constructs no SYCL object.
add_executable(test-moe-stream-phase
    tests/test-moe-stream-phase.cpp
)
target_include_directories(test-moe-stream-phase PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-stream-phase PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-stream-phase PRIVATE "-fsycl")
target_compile_definitions(test-moe-stream-phase PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-stream-phase PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-stream-phase PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-moe-stream-phase COMMAND test-moe-stream-phase)
set_tests_properties(sycl-moe-stream-phase PROPERTIES
    LABELS "sycl;moe;ring;hostonly"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# The loader's SYCL_Host buffer as a host WEIGHT zone term, and the host experts it serves in place, over a hand-built
# plan. Host-only (no queue, no device, no allocation), built exactly like test-moe-stream-plan above.
add_executable(test-sycl-loader-in-place-terms
    tests/test-sycl-loader-in-place-terms.cpp
)
target_include_directories(test-sycl-loader-in-place-terms PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-loader-in-place-terms PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-loader-in-place-terms PRIVATE "-fsycl")
target_compile_definitions(test-sycl-loader-in-place-terms PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-loader-in-place-terms PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-loader-in-place-terms PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-loader-in-place-terms COMMAND test-sycl-loader-in-place-terms)
set_tests_properties(sycl-loader-in-place-terms PROPERTIES
    LABELS "sycl;planner;hostonly"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# llama.cpp-36j0 Task 11a: loan selection (the lendable tail of the resident expert set) over a hand-built plan. Host-only,
# built exactly like test-moe-stream-plan above.
add_executable(test-moe-expert-loan-select
    tests/test-moe-expert-loan-select.cpp
)
target_include_directories(test-moe-expert-loan-select PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-expert-loan-select PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-expert-loan-select PRIVATE "-fsycl")
target_compile_definitions(test-moe-expert-loan-select PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-expert-loan-select PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-expert-loan-select PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-moe-expert-loan-select COMMAND test-moe-expert-loan-select)
set_tests_properties(sycl-moe-expert-loan-select PROPERTIES
    LABELS "sycl;moe;ring;hostonly"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# The plan transaction's named moves (an evict list and an admit list of expert triplets) checked against a hand-built
# plan before anything moves. Host-only, built exactly like test-moe-expert-loan-select above.
add_executable(test-moe-expert-move-validate
    tests/test-moe-expert-move-validate.cpp
)
target_include_directories(test-moe-expert-move-validate PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-expert-move-validate PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-expert-move-validate PRIVATE "-fsycl")
target_compile_definitions(test-moe-expert-move-validate PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-expert-move-validate PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-expert-move-validate PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-moe-expert-move-validate COMMAND test-moe-expert-move-validate)
set_tests_properties(sycl-moe-expert-move-validate PROPERTIES
    LABELS "sycl;moe;ring;hostonly"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
)

# The placement plan's per-(layer, role) residency summary agrees with the
# per-expert sweep it replaced (llama.cpp-5tdy). Host-only: synthetic plans, no
# queue, no device, no model.
add_executable(test-sycl-placement-residency-summary
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-placement-residency-summary.cpp
)
target_include_directories(test-sycl-placement-residency-summary PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-placement-residency-summary PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-placement-residency-summary PRIVATE "-fsycl")
target_compile_definitions(test-sycl-placement-residency-summary PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-placement-residency-summary PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-placement-residency-summary PRIVATE IntelSYCL::SYCL_CXX)
endif()
# Built with UndefinedBehaviorSanitizer, fatal on the first report. The
# residency-summary key is computed for layer -1 on every query of a name
# without "blk.", and a signed shift of -1 there is undefined yet invisible to a
# plain build. Host code only: icpx ignores the flag for the SPIR-V device pass
# and warns, hence -Wno-option-ignored. UBSan leaves operator new alone, so the
# test's allocation counter still runs. Without UBSan support the test is still
# registered, and its layer -1 checks then pin the answers only.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-fsanitize=undefined")
set(CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=undefined")
check_cxx_source_compiles("int main(int argc, char **) { return (argc << 1) == 0; }" GGML_SYCL_HAVE_UBSAN)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
if (GGML_SYCL_HAVE_UBSAN)
    target_compile_options(test-sycl-placement-residency-summary PRIVATE
        -fsanitize=undefined -fno-sanitize-recover=undefined -Wno-option-ignored)
    target_link_options(test-sycl-placement-residency-summary PRIVATE -fsanitize=undefined -Wno-option-ignored)
else()
    message(STATUS "ggml-sycl: no UndefinedBehaviorSanitizer support in this compiler; "
                   "test-sycl-placement-residency-summary is built without it")
endif()
add_test(NAME sycl-placement-residency-summary COMMAND test-sycl-placement-residency-summary)
set_tests_properties(sycl-placement-residency-summary PROPERTIES
    LABELS "sycl;plan;host;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Whether a load keeps a device's PP MoE oneDNN ring, from the plan made with it (moe-ring-consumer.hpp): a ring whose
# weights reach only the batched executor's resident claim is dropped when the plan leaves one of their experts on the
# host. Host-only: synthetic plans, no queue, no device, no model. Built like the residency-summary test above, which
# links ggml-sycl for placement_plan, inside the same NOT GGML_BACKEND_DL guard.
add_executable(test-sycl-moe-ring-consumer
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-ring-consumer.cpp
)
target_include_directories(test-sycl-moe-ring-consumer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-ring-consumer PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-ring-consumer PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-ring-consumer PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-ring-consumer PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-ring-consumer PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-moe-ring-consumer COMMAND test-sycl-moe-ring-consumer)
set_tests_properties(sycl-moe-ring-consumer PROPERTIES
    LABELS "sycl;moe;plan;host;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

add_test(NAME test-sycl-moe-handle-resolution COMMAND test-sycl-moe-handle-resolution)
set_tests_properties(test-sycl-moe-handle-resolution PROPERTIES
    LABELS "sycl;moe;hostonly;tdd;0igs-batch1"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# ---------------------------------------------------------------------------
# llama.cpp-0igs restoration batch 2: registrations lost near 4974bf53c,
# restored from known-good blocks at 3c8f296fd and adapted to the current
# ggml-base/ggml/ggml-cpu/ggml-sycl link topology. Confirmed host-only (no
# gpu_selector/malloc_device/queue.submit/parallel_for in the test itself).
# Labels deliberately avoid the bare words "cache"/"mem-handle", which
# collide with CLAUDE.md's throttled-sweep denylist -- batch 1 shipped that
# mistake on 9 of 13 tests (llama.cpp-u2mz/0igs); use *-hostonly or an
# unrelated subsystem word instead.
# ---------------------------------------------------------------------------
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-dmmv-q4-0-coalesced
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-dmmv-q4-0-coalesced.cpp
)
target_include_directories(test-dmmv-q4-0-coalesced PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-dmmv-q4-0-coalesced PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-dmmv-q4-0-coalesced PRIVATE "-fsycl")
target_compile_definitions(test-dmmv-q4-0-coalesced PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_sycl::test_layout_override_guard exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-dmmv-q4-0-coalesced PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-dmmv-q4-0-coalesced COMMAND test-dmmv-q4-0-coalesced)
set_tests_properties(test-dmmv-q4-0-coalesced PROPERTIES
    LABELS "sycl;dequant;dmmv;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-dmmv-q6k-coalesced
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-dmmv-q6k-coalesced.cpp
)
target_include_directories(test-dmmv-q6k-coalesced PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-dmmv-q6k-coalesced PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-dmmv-q6k-coalesced PRIVATE "-fsycl")
target_compile_definitions(test-dmmv-q6k-coalesced PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_sycl::test_layout_override_guard exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-dmmv-q6k-coalesced PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-dmmv-q6k-coalesced COMMAND test-dmmv-q6k-coalesced)
set_tests_properties(test-dmmv-q6k-coalesced PROPERTIES
    LABELS "sycl;dequant;dmmv;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-fattn-thread-local
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-fattn-thread-local.cpp
)
target_include_directories(test-fattn-thread-local PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-fattn-thread-local PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-fattn-thread-local PRIVATE "-fsycl")
target_compile_definitions(test-fattn-thread-local PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-fattn-thread-local PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-fattn-thread-local COMMAND test-fattn-thread-local)
# "cache": it allocates device buffers on a real queue, the GPU-allocating family
# rule 2 describes, so it runs by name or in the serial cache|mem-handle pass.
set_tests_properties(test-fattn-thread-local PROPERTIES
    LABELS "sycl;fattn;cache;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-ggml-sycl-soa
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-ggml-sycl-soa.cpp
)
target_include_directories(test-ggml-sycl-soa PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-ggml-sycl-soa PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-ggml-sycl-soa PRIVATE "-fsycl")
target_compile_definitions(test-ggml-sycl-soa PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-ggml-sycl-soa PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-ggml-sycl-soa COMMAND test-ggml-sycl-soa)
set_tests_properties(test-ggml-sycl-soa PROPERTIES
    LABELS "sycl;layout;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-layout-bytes
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-layout-bytes.cpp
)
target_include_directories(test-layout-bytes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-layout-bytes PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-layout-bytes PRIVATE "-fsycl")
target_compile_definitions(test-layout-bytes PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-layout-bytes PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-layout-bytes PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-layout-bytes COMMAND test-layout-bytes)
set_tests_properties(test-layout-bytes PROPERTIES
    LABELS "sycl;layout;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-mmq-q6k-gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-mmq-q6k-gpu.cpp
)
target_include_directories(test-mmq-q6k-gpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-mmq-q6k-gpu PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-mmq-q6k-gpu PRIVATE "-fsycl")
target_compile_definitions(test-mmq-q6k-gpu PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_sycl::test_get_layout_override exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-mmq-q6k-gpu PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-mmq-q6k-gpu COMMAND test-mmq-q6k-gpu)
set_tests_properties(test-mmq-q6k-gpu PROPERTIES
    LABELS "sycl;mmq;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-moe-mini-graph
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-moe-mini-graph.cpp
)
target_include_directories(test-moe-mini-graph PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-mini-graph PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-mini-graph PRIVATE "-fsycl")
target_compile_definitions(test-moe-mini-graph PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-mini-graph PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-mini-graph PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-moe-mini-graph COMMAND test-moe-mini-graph)
# SKIP_RETURN_CODE must land in the same change as the test's exit-77 skip paths
# (llama.cpp-v9ue): without it ctest scores 77 as a hard failure, turning a
# legitimate skip on a CPU-only runner into a red test.
set_tests_properties(test-moe-mini-graph PROPERTIES
    LABELS "sycl;moe;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-moe-mul-mat-id
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-moe-mul-mat-id.cpp
)
target_include_directories(test-moe-mul-mat-id PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-mul-mat-id PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-mul-mat-id PRIVATE "-fsycl")
target_compile_definitions(test-moe-mul-mat-id PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-mul-mat-id PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-mul-mat-id PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-moe-mul-mat-id COMMAND test-moe-mul-mat-id)
set_tests_properties(test-moe-mul-mat-id PROPERTIES
    LABELS "sycl;moe;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-moe-mul-mat-id-q4q8
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-moe-mul-mat-id-q4q8.cpp
)
target_include_directories(test-moe-mul-mat-id-q4q8 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-mul-mat-id-q4q8 PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-mul-mat-id-q4q8 PRIVATE "-fsycl")
target_compile_definitions(test-moe-mul-mat-id-q4q8 PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-moe-mul-mat-id-q4q8 PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-mul-mat-id-q4q8 PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-moe-mul-mat-id-q4q8 COMMAND test-moe-mul-mat-id-q4q8)
set_tests_properties(test-moe-mul-mat-id-q4q8 PROPERTIES
    LABELS "sycl;moe;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# llama.cpp-348c: the batched oneDNN MoE prompt executor takes every expert type its f16 table admits that the
# fixture can quantize without an importance matrix (18 types, the k_types list in the test) on a planned model,
# matches the CPU backend at NMSE <= 5e-4, logs [PP-MOE] once per type, and refuses nothing. Each case runs in the
# planned weight slot in f16 groups across its two halves: at least three at the slot's own grouping, and exactly
# what the cap gives in two more Q4_0 cases that the test runs as child processes of itself with
# GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX at 1 and 3. NVFP4's cases run its WOQ arm instead, one group, among them
# one expert at 64, 128 and 192 rows and a single active expert. Pinned to the B50; a run with no SYCL GPU exits 77.
# A fifth child process runs one Q4_0 phase of 200 experts, more than one batched dequant launch takes (128), and
# compares every output bit for bit with a reference built from the experts' own bytes. The timeout covers 49
# executor cases, two of them skewed at 1024 and 2048 rows, the dequant parity check, and the single-threaded IQ
# quantizers.
# test-moe-pp-batched-dequant-nvfp4-f16 runs NVFP4's 9 cases again with GGML_SYCL_MOE_PP_WOQ_NVFP4=0, on the f16 arm
# that switch keeps for it. --arm names the arm each registration expects NVFP4 to run, and the test fails before any
# case when its environment gives the other. Both load a planned model onto the card, so both carry the model label,
# which keeps them out of the unattended ctest sweep.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-pp-batched-dequant
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-pp-batched-dequant.cpp
)
target_include_directories(test-moe-pp-batched-dequant PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-pp-batched-dequant PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-pp-batched-dequant PRIVATE "-fsycl")
target_link_libraries(test-moe-pp-batched-dequant PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (GGML_SYCL_DNNL)
    target_compile_definitions(test-moe-pp-batched-dequant PRIVATE GGML_SYCL_DNNL=1)
    target_link_libraries(test-moe-pp-batched-dequant PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-pp-batched-dequant PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-moe-pp-batched-dequant PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-pp-batched-dequant COMMAND test-moe-pp-batched-dequant --arm woq)
set_tests_properties(test-moe-pp-batched-dequant PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)
add_test(NAME test-moe-pp-batched-dequant-nvfp4-f16 COMMAND test-moe-pp-batched-dequant --types nvfp4 --arm f16)
set_tests_properties(test-moe-pp-batched-dequant-nvfp4-f16 PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MOE_PP_WOQ_NVFP4=0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)

# The Q4_K prompt projection kernels on the B70 (llama.cpp-3m0d): the five shapes at row counts of 64 to 512 against
# deterministic oneDNN (in bits at 512 rows and for the elements that none of the kernel's longer runs reduces in the
# same order, else a count of differences), against the kernel's own longer runs in bits, against a host reference in
# tolerance, and two controls that must differ in bits. It allocates device
# buffers through the unified cache and loads a weight the size of a model layer, so it carries the model label, which
# keeps it out of the unattended ctest sweep. Pinned to the B70; a run with no G31 exits 77.
add_executable(test-sycl-q4-prompt-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-q4-prompt-device.cpp
)
target_include_directories(test-sycl-q4-prompt-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-q4-prompt-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-q4-prompt-device PRIVATE "-fsycl")
target_link_libraries(test-sycl-q4-prompt-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (TARGET ggml-sycl-prompt)
    target_link_libraries(test-sycl-q4-prompt-device PRIVATE ggml-sycl-prompt)
endif()
if (GGML_SYCL_DNNL)
    target_compile_definitions(test-sycl-q4-prompt-device PRIVATE GGML_SYCL_DNNL=1)
    target_link_libraries(test-sycl-q4-prompt-device PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-q4-prompt-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-q4-prompt-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-sycl-q4-prompt-device COMMAND test-sycl-q4-prompt-device)
set_tests_properties(test-sycl-q4-prompt-device PROPERTIES
    LABELS "sycl;fusion;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)

# The fused post norm, residual, pre norm and half cast kernel on the B70 (llama.cpp-2anq): its residual and half output
# against the backend's own chain in bits, over small, large and denormal magnitudes and the in-place forms, and
# negative controls that must differ. Allocates device buffers through the unified cache and runs the backend's own
# graph on the card, so it carries the model label, which keeps it out of the unattended ctest sweep. Pinned to the
# B70; a run with no G31 exits 77.
add_executable(test-sycl-norm-prompt-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-norm-prompt-device.cpp
)
target_include_directories(test-sycl-norm-prompt-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-norm-prompt-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-norm-prompt-device PRIVATE "-fsycl")
target_link_libraries(test-sycl-norm-prompt-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (TARGET ggml-sycl-prompt)
    target_link_libraries(test-sycl-norm-prompt-device PRIVATE ggml-sycl-prompt)
endif()
if (GGML_SYCL_DNNL)
    target_compile_definitions(test-sycl-norm-prompt-device PRIVATE GGML_SYCL_DNNL=1)
    target_link_libraries(test-sycl-norm-prompt-device PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-norm-prompt-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-norm-prompt-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-sycl-norm-prompt-device COMMAND test-sycl-norm-prompt-device)
set_tests_properties(test-sycl-norm-prompt-device PROPERTIES
    LABELS "sycl;fusion;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)

# The DFlash-2 grouped convolution in one launch (dflash-conv.cpp, llama.cpp-c0a4) against the ops it stands for, both
# through the graph walk on one card: bytes equal over every shape of the chain, and a changed coefficient that must
# differ. Allocates device buffers and a weight through the unified cache, so it carries the model label, which keeps
# it out of the unattended ctest sweep. Pinned to the B70; a run with no SYCL device exits 77.
add_executable(test-sycl-dflash-conv-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-dflash-conv-device.cpp
)
target_include_directories(test-sycl-dflash-conv-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-dflash-conv-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-dflash-conv-device PRIVATE "-fsycl")
target_link_libraries(test-sycl-dflash-conv-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-dflash-conv-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-dflash-conv-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-sycl-dflash-conv-device COMMAND test-sycl-dflash-conv-device)
# the same cases with the site's mask bit cleared: it must not run, and its totals must not move
add_test(NAME test-sycl-dflash-conv-device-masked COMMAND test-sycl-dflash-conv-device)
set_tests_properties(test-sycl-dflash-conv-device test-sycl-dflash-conv-device-masked PROPERTIES
    LABELS "sycl;fusion;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)
set_property(TEST test-sycl-dflash-conv-device-masked APPEND PROPERTY ENVIRONMENT "GGML_SYCL_FUSION_MASK=0xFFFFF7FF")

# The 8-bit FFN kernels (q4-int8-prompt.cpp, llama.cpp-s9j7) on the B70: the quantiser, the joint gate+up+SwiGLU
# kernel and the down kernel against the host reference of the trial, over random, extreme and zero-block
# activations, with a wrong-scale control that must be caught. Allocates device buffers through the unified cache,
# so it carries the model label, which keeps it out of the unattended ctest sweep. Pinned to the B70; a run with no
# G31 exits 77.
add_executable(test-sycl-q4-int8-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-q4-int8-device.cpp
)
target_include_directories(test-sycl-q4-int8-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-q4-int8-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-q4-int8-device PRIVATE "-fsycl")
target_link_libraries(test-sycl-q4-int8-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (TARGET ggml-sycl-prompt)
    target_link_libraries(test-sycl-q4-int8-device PRIVATE ggml-sycl-prompt)
endif()
if (GGML_SYCL_DNNL)
    target_compile_definitions(test-sycl-q4-int8-device PRIVATE GGML_SYCL_DNNL=1)
    target_link_libraries(test-sycl-q4-int8-device PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-q4-int8-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-q4-int8-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-sycl-q4-int8-device COMMAND test-sycl-q4-int8-device)
set_tests_properties(test-sycl-q4-int8-device PROPERTIES
    LABELS "sycl;fusion;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 900
)
endif() # static SYCL backend fixture

# Task 8g (Inkling 2 Mini): a BF16 MUL_MAT_ID on planned models loaded the way libllama loads one runs on the card
# through ggml_sycl_moe_bf16_direct_route_available and the BF16 direct kernel: Inkling's two expert shapes (8 experts,
# one activation row and one per slot) and two shapes off the 32-multiple (k 100 and k 99), each for decode and a
# 33-token prompt, every output row within NMSE 5e-4 of the CPU backend, each case showing the route's line with the
# kernel form its shape takes. A BF16 tensor the plan does not contain and a strided expert view are declined by
# supports_op. Public entry points only. Pinned to the B70 (level_zero:1 selects the B50 for a second run), as the
# Q1_0/NVFP4 production-route test is, with the backend's op watchdog 10 s below CTest's bound so a hang is
# diagnosed by the backend; a run with no SYCL GPU exits 77.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-bf16-direct-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-bf16-direct-device.cpp
)
target_include_directories(test-sycl-moe-bf16-direct-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-bf16-direct-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-bf16-direct-device PRIVATE "-fsycl")
target_link_libraries(test-sycl-moe-bf16-direct-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-bf16-direct-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-moe-bf16-direct-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-bf16-direct-device COMMAND test-sycl-moe-bf16-direct-device)
set_tests_properties(sycl-moe-bf16-direct-device PROPERTIES
    LABELS "sycl;moe;bf16;production-route;device;B70;B50"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;GGML_SYCL_OP_TIMEOUT_MS=110000;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# Task 24 (Inkling 2 Mini): a BF16 prompt MUL_MAT_ID of at least 64 tokens on a planned model, loaded the way libllama
# loads one with Inkling's two expert shapes (128 experts, 8 used) beside an NVFP4 companion that makes the load plan
# the PP MoE oneDNN ring, runs on the BF16 grouped arm: one batched gather, a oneDNN bf16 GEMM per active expert on the
# expert as loaded, one batched scatter. Eleven cases: all experts, 40 of them, the 64-token minimum, a 512-token node
# whose slot 0 routes every token to one expert (so its GEMMs take two widths), and the down shape, on the arm; 63
# tokens and GGML_SYCL_MOE_BF16_GROUPED=0 (a child process of the test) on the BF16 direct route, with the arm's
# decline line naming the reason; a private failpoint that throws at the arm's GEMM stage after its gather, which must
# fail the compute with the arm's named error; and a second that makes that GEMM decline after the gather, which must
# leave the node to the direct route as a counted `submit` decline. Each failpoint case is followed by the same case on
# the arm again. Every output row a case computes within NMSE 5e-4 of the CPU backend, no refusal, every arm case's
# route line naming its experts and GEMM widths, and every case moves the arm's run and decline counters by exactly
# what it should. The counters and the failpoints exist only in the private backend objects, so it links
# ggml-sycl-private-fixtures (not the ordinary DSO). The gate_up model holds ~2.3 GB on the card with its ring and
# ~4.5 GB of host memory (~6 GB while its experts are quantized), the down model about half that, so the label is
# `model`, which keeps it out of the full sweep (CLAUDE.md, .claude/rules/ctest-registration.md): run it alone. Pinned
# to the B70; a run with no SYCL GPU exits 77.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-bf16-grouped-device
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-bf16-grouped-device.cpp
)
target_include_directories(test-moe-bf16-grouped-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-moe-bf16-grouped-device PRIVATE "-Wno-narrowing")
target_link_libraries(test-moe-bf16-grouped-device PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-bf16-grouped-device PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-bf16-grouped-device COMMAND test-moe-bf16-grouped-device)
set_tests_properties(test-moe-bf16-grouped-device PROPERTIES
    LABELS "sycl;moe;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)
endif() # private SYCL backend fixture

# Task 24 (Inkling 2 Mini): the gather and the scatter of the BF16 grouped prompt arm (moe-bf16-grouped.cpp), on rows
# laid out by the arm's own plan (moe-bf16-grouped-plan.hpp): the gathered bf16 plane bit for bit what
# ggml_sycl_bf16::f32_to_bf16_rne and the CPU backend's ggml_fp32_to_bf16 give, on a table of inputs almost all between
# two bf16 values (ties to even both ways, one ulp either side of a tie, the largest finite, signalling NaN, subnormals;
# beside a few exact ones: 1.0, infinities, a quiet NaN, zeros) and on random bit patterns; a broadcast row and a row
# per slot, padded strides, two GEMM widths in one plane, padding rows and every unrouted dst row left untouched; and
# each refusal enqueuing nothing and leaving the caller's event. The kernel file needs no backend state, so the test
# compiles it directly (JIT spir64, as test-sycl-moe-bf16-direct-kernel does) and links ggml-base alone. The
# registration pins opencl:cpu so it never touches a GPU. NAME and labels carry none of the substrings the throttled
# sweep excludes.
add_executable(test-sycl-moe-bf16-grouped-kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-bf16-grouped-kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/moe-bf16-grouped.cpp
)
target_include_directories(test-sycl-moe-bf16-grouped-kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-moe-bf16-grouped-kernel PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-moe-bf16-grouped-kernel PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-moe-bf16-grouped-kernel PRIVATE ggml-base)
set_target_properties(test-sycl-moe-bf16-grouped-kernel PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-bf16-grouped-kernel COMMAND test-sycl-moe-bf16-grouped-kernel)
set_tests_properties(sycl-moe-bf16-grouped-kernel PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};ONEAPI_DEVICE_SELECTOR=opencl:cpu"
    LABELS "sycl;moe;bf16;kernel;hostonly"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# Task 8g (Inkling 2 Mini): the BF16 MUL_MAT_ID expert kernel (moe-bf16-direct.cpp) against a double-precision
# reference: Inkling's k with a broadcast row and a row per slot, the scalar form (k 99, a broken row stride, an expert
# base off 8 bytes), float4 defeated by a misaligned activation base, padded strides, and the slot semantics (id -1 a
# zero row; an out-of-range id or a null table entry a NaN row). The kernel file needs no backend state, so the test
# compiles it directly (JIT spir64, as test-sycl-bf16-mul-mat does) and links ggml-base alone for the BF16 converters.
# The registration pins opencl:cpu so it never touches a GPU; run the binary under a GPU selector to check the same
# kernel there. NAME and labels carry none of the substrings the throttled sweep excludes.
add_executable(test-sycl-moe-bf16-direct-kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-bf16-direct-kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/moe-bf16-direct.cpp
)
target_include_directories(test-sycl-moe-bf16-direct-kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-sycl-moe-bf16-direct-kernel PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-sycl-moe-bf16-direct-kernel PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_libraries(test-sycl-moe-bf16-direct-kernel PRIVATE ggml-base)
set_target_properties(test-sycl-moe-bf16-direct-kernel PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-bf16-direct-kernel COMMAND test-sycl-moe-bf16-direct-kernel)
set_tests_properties(sycl-moe-bf16-direct-kernel PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH};ONEAPI_DEVICE_SELECTOR=opencl:cpu"
    LABELS "sycl;moe;bf16;kernel;hostonly"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# Decode runs Q8_0 experts in the SOA layout the planner materialized them in: three one-token MUL_MAT_ID cases on a
# planned model loaded the way libllama loads one, each matching the CPU backend at NMSE <= 5e-4 and a largest
# difference <= 1.0, each failing unless its load logged the preload's [MOE-LAYOUT] line with layout=soa for the
# tensor, and each failing on a decode or prompt refusal. Each case also names the dispatcher that launched the SOA
# kernel: the decode cases the batched one, and a four-token prompt case, run in a child process with the batched
# oneDNN prompt executor off, ggml_sycl_mul_mat_id_vec_q. Pinned to the B50; a run with no SYCL GPU, or with
# GGML_SYCL_WEIGHTS_EVICTABLE off, exits 77. It loads a planned model onto the card, so it carries the `model` label,
# which the full sweep excludes.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-decode-q8-0-soa
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-decode-q8-0-soa.cpp
)
target_include_directories(test-moe-decode-q8-0-soa PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-decode-q8-0-soa PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-decode-q8-0-soa PRIVATE "-fsycl")
target_link_libraries(test-moe-decode-q8-0-soa PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-decode-q8-0-soa PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-moe-decode-q8-0-soa PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-decode-q8-0-soa COMMAND test-moe-decode-q8-0-soa)
set_tests_properties(test-moe-decode-q8-0-soa PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)
endif() # static SYCL backend fixture

# The positive control of test-moe-decode-q8-0-soa: the same source linked against the private backend objects, with
# the Q8_0 SOA MUL_MAT_ID kernel's planted fault switched on (every block reads the next block's scale). It passes only
# when the kernel announced the fault and then three cases failed on NMSE, in output order: prompt-vec-q (its child
# process prints first) with the kernel launched from vec_q, decode-base, and decode-ids-table with the kernel on the
# per-expert table. So the test is shown to see a scale read from the wrong block through each dispatcher and each
# table form, and a later break of any of them fails the kill.
# No SKIP_RETURN_CODE: a run that skips prints none of those lines and fails, never reading as a kill.
# It loads the same planned models, so it carries the `model` label too.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-decode-q8-0-soa-mutant-wrong-scale
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-decode-q8-0-soa.cpp
)
target_include_directories(test-moe-decode-q8-0-soa-mutant-wrong-scale PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
# The fault is compiled only into the private backend objects; the ordinary DSO carries none of it.
target_link_libraries(test-moe-decode-q8-0-soa-mutant-wrong-scale PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-decode-q8-0-soa-mutant-wrong-scale PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
string(CONCAT _q8_0_soa_mutant_regex
    "\\[MMVQ-MUTANT\\] q8_0-soa-id wrong-scale-block active.*"
    "CASE name=prompt-vec-q [^\n]* site=vec_q [^\n]*-> FAIL: nmse.*"
    "CASE name=decode-base [^\n]*-> FAIL: nmse.*"
    "CASE name=decode-ids-table [^\n]* table=ids [^\n]*-> FAIL: nmse")
add_test(NAME test-moe-decode-q8-0-soa-mutant-wrong-scale COMMAND test-moe-decode-q8-0-soa-mutant-wrong-scale)
set_tests_properties(test-moe-decode-q8-0-soa-mutant-wrong-scale PROPERTIES
    LABELS "sycl;moe;device;B50;mutant;model"
    RUN_SERIAL TRUE
    ENVIRONMENT "GGML_SYCL_TEST_MUTANT_Q8_0_SOA_ID=wrong-scale-block;ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
    PASS_REGULAR_EXPRESSION "${_q8_0_soa_mutant_regex}"
)
endif() # private SYCL backend fixture

# The Q6_K sibling of test-moe-decode-q8-0-soa: the planner materializes Q6_K experts SOA on every card, so decode
# must run them there. Same fixture, same pass conditions (NMSE <= 5e-4 and max difference <= 1.0 against the CPU, the
# preload's layout=soa line, no refusal line, the dispatcher and pointer table each case names). Pinned to the B50; a
# run with no SYCL GPU, or with GGML_SYCL_WEIGHTS_EVICTABLE off, exits 77. It loads a planned model onto the card, so
# it carries the `model` label, which the full sweep excludes.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-decode-q6-k-soa
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-decode-q6-k-soa.cpp
)
target_include_directories(test-moe-decode-q6-k-soa PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-moe-decode-q6-k-soa PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-moe-decode-q6-k-soa PRIVATE "-fsycl")
target_link_libraries(test-moe-decode-q6-k-soa PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-moe-decode-q6-k-soa PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-moe-decode-q6-k-soa PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-decode-q6-k-soa COMMAND test-moe-decode-q6-k-soa)
set_tests_properties(test-moe-decode-q6-k-soa PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
)
endif() # static SYCL backend fixture

# The positive control of test-moe-decode-q6-k-soa: the same source linked against the private backend objects, with
# the Q6_K SOA MUL_MAT_ID kernel's planted fault switched on (every block reads the next block's scales). It passes
# only when the kernel announced the fault and then prompt-batched (on the per-expert table), decode-base and
# decode-ids-table (on the per-expert table) failed on NMSE, in that output order. No SKIP_RETURN_CODE: a run that
# skips prints none of those lines and fails, never reading as a kill. It loads the same planned models, so it carries
# the `model` label too.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-decode-q6-k-soa-mutant-wrong-scale
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-decode-q6-k-soa.cpp
)
target_include_directories(test-moe-decode-q6-k-soa-mutant-wrong-scale PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
# The fault is compiled only into the private backend objects; the ordinary DSO carries none of it.
target_link_libraries(test-moe-decode-q6-k-soa-mutant-wrong-scale PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-decode-q6-k-soa-mutant-wrong-scale PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
string(CONCAT _q6_k_soa_mutant_regex
    "\\[MMVQ-MUTANT\\] q6_K-soa-id wrong-scale-block active.*"
    "CASE name=prompt-batched [^\n]* table=ids [^\n]*-> FAIL: nmse.*"
    "CASE name=decode-base [^\n]*-> FAIL: nmse.*"
    "CASE name=decode-ids-table [^\n]* table=ids [^\n]*-> FAIL: nmse")
add_test(NAME test-moe-decode-q6-k-soa-mutant-wrong-scale COMMAND test-moe-decode-q6-k-soa-mutant-wrong-scale)
set_tests_properties(test-moe-decode-q6-k-soa-mutant-wrong-scale PROPERTIES
    LABELS "sycl;moe;device;B50;mutant;model"
    RUN_SERIAL TRUE
    ENVIRONMENT "GGML_SYCL_TEST_MUTANT_Q6_K_SOA_ID=wrong-scale-block;ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 600
    PASS_REGULAR_EXPRESSION "${_q6_k_soa_mutant_regex}"
)
endif() # private SYCL backend fixture

# Mixed residency for Q1_0 and NVFP4 experts: on a planned model whose plan the fixture edits to put 7 of 16 experts on
# the host, each MUL_MAT_ID op runs on the MMID direct route, its card experts in the route's device kernel and its host
# experts in the route's host leg (the HOST_CPU recipe), at 1, 7 and 512 tokens, on the gate (ne11 1) and down (ne11 4)
# tensors. Each case must match the CPU backend on the device rows and on the host rows apart; the route must take the
# op once, its card leg counting the occurrences the plan puts on the card and its host leg those it puts on the host;
# and nothing may refuse, decline, or fall through to the retained route core. Those counts are the route-testing
# counters, which exist only in the private backend objects, so it links ggml-sycl-private-fixtures, not the shipped
# DSO. A case whose op picked experts from one side only makes the run exit 77. Pinned to the B50; a run with no SYCL
# GPU, more than one visible card, or GGML_SYCL_WEIGHTS_EVICTABLE off exits 77. It loads a planned model onto the card,
# so it carries the `model` label, which the full sweep excludes.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-mixed-residency-q1-nvfp4
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-mixed-residency-q1-nvfp4.cpp
)
target_include_directories(test-moe-mixed-residency-q1-nvfp4 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-moe-mixed-residency-q1-nvfp4 PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-mixed-residency-q1-nvfp4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-mixed-residency-q1-nvfp4 COMMAND test-moe-mixed-residency-q1-nvfp4)
set_tests_properties(test-moe-mixed-residency-q1-nvfp4 PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
)
# A separate mode of the same private fixture; its one load and named swap do not run in the Q1/NVFP4 cases.
add_test(NAME test-moe-iq4-migration COMMAND test-moe-mixed-residency-q1-nvfp4 --iq4-migration)
set_tests_properties(test-moe-iq4-migration PROPERTIES
    LABELS "sycl;moe;device;B70;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
)
endif() # private SYCL backend fixture

# The Q1_0/NVFP4 batched-dispatch refusal at run time: on the mixed-residency vehicle (NVFP4, one card expert and three
# host experts at one token), a failpoint makes the batched dispatch refuse once, and the op must end
# GGML_STATUS_FAILED with the WARN that names reason=test-failpoint; the same op run again in the same process must then
# succeed and match the CPU backend on both sides. The failpoint exists only in the private backend objects, so it
# links ggml-sycl-private-fixtures (not the ordinary DSO). It closes the MMID direct route, which every build runs, so
# the op falls through to the retained route core, where the batched dispatch is; the direct block's
# [MOE-DIRECT-DECLINE] line on the way is a decline, not a refusal, and the test does not count it. It loads a
# planned model onto the card, so it carries the `model` label, which the full sweep excludes. Pinned to the B50; a run
# with no SYCL GPU, more than one visible card, GGML_SYCL_WEIGHTS_EVICTABLE off, or a published plan that leaves the
# op's experts on one side only exits 77.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-q1-nvfp4-dispatch-refusal
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-q1-nvfp4-dispatch-refusal.cpp
)
target_include_directories(test-moe-q1-nvfp4-dispatch-refusal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-moe-q1-nvfp4-dispatch-refusal PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-q1-nvfp4-dispatch-refusal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-q1-nvfp4-dispatch-refusal COMMAND test-moe-q1-nvfp4-dispatch-refusal)
set_tests_properties(test-moe-q1-nvfp4-dispatch-refusal PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
)
endif() # private SYCL backend fixture

# The MoE prompt staging refusal at run time: on an unplanned Q4_0 MoE model at 128 tokens, which takes the per-expert
# prompt route, one failpoint per staging site (the row maps, the output, the F32 activation) makes that allocation act
# as not granted once, and the op must end GGML_STATUS_FAILED with the [MOE-PP-STAGING] WARN that names the tensor, the
# buffer, the rows and bytes and the device; the same op run again in the same process must then succeed and match the
# CPU backend. The failpoints exist only in the private backend objects, so it links ggml-sycl-private-fixtures (not
# the ordinary DSO) and closes the MMID route those objects compile in. It loads a model onto the card, so it carries
# the `model` label, which the full sweep excludes. Pinned to the B50; a run with no SYCL GPU or more than one visible
# card exits 77.
# test-moe-pp-staging-refusal-direct-reentry runs the same binary with --direct-reentry, in a process of its own
# because the WARN it checks fires once per process: on a planned NVFP4 model, the row-map failpoint armed on a prompt
# node the direct MMID route stepped aside for sends that node back to the direct route, which must match the CPU
# backend with one WARN naming the cause, while the graph's next node still takes the batched executor. The MMID route
# stays open in that mode. Same labels, selector and skip code; it also exits 77 when the weights are not evictable.
if (NOT GGML_BACKEND_DL)
add_executable(test-moe-pp-staging-refusal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-pp-staging-refusal.cpp)
target_include_directories(test-moe-pp-staging-refusal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-moe-pp-staging-refusal PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-moe-pp-staging-refusal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME test-moe-pp-staging-refusal COMMAND test-moe-pp-staging-refusal)
set_tests_properties(test-moe-pp-staging-refusal PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
)
add_test(NAME test-moe-pp-staging-refusal-direct-reentry COMMAND test-moe-pp-staging-refusal --direct-reentry)
set_tests_properties(test-moe-pp-staging-refusal-direct-reentry PROPERTIES
    LABELS "sycl;moe;device;B50;model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
)
endif() # private SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-mul-mat-host-streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-mul-mat-host-streaming.cpp
)
target_include_directories(test-mul-mat-host-streaming PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-mul-mat-host-streaming PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-mul-mat-host-streaming PRIVATE "-fsycl")
target_compile_definitions(test-mul-mat-host-streaming PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-mul-mat-host-streaming PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-mul-mat-host-streaming PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-mul-mat-host-streaming COMMAND test-mul-mat-host-streaming)
set_tests_properties(test-mul-mat-host-streaming PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# test-onednn-fallback was DELETED by llama.cpp-u2mz: ~90 assertions over a class
# no shipped path can reach. ggml/src/ggml-sycl/onednn-fallback.hpp is included
# by nothing outside that test; its execute_cached() has every real parameter
# commented out and never calls oneDNN, and its init() takes an `int *` as the
# "queue". The header is now unreferenced -- deleting it belongs to whoever owns
# ggml/src/ggml-sycl/*.hpp, and is logged in docs/backend/sycl-test-inventory.md.

if (NOT GGML_BACKEND_DL)
add_executable(test-onednn-woq
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-onednn-woq.cpp
)
target_include_directories(test-onednn-woq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-onednn-woq PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-onednn-woq PRIVATE "-fsycl")
target_compile_definitions(test-onednn-woq PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-onednn-woq PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (GGML_SYCL_DNNL)
    target_link_libraries(test-onednn-woq PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-onednn-woq PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-onednn-woq COMMAND test-onednn-woq)
set_tests_properties(test-onednn-woq PROPERTIES
    LABELS "sycl;onednn;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-q6k-dispatch
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-q6k-dispatch.cpp
)
target_include_directories(test-q6k-dispatch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-q6k-dispatch PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-q6k-dispatch PRIVATE "-fsycl")
target_compile_definitions(test-q6k-dispatch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-q6k-dispatch PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-q6k-dispatch COMMAND test-q6k-dispatch)
set_tests_properties(test-q6k-dispatch PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-q8-0-layout-cache-path
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-q8-0-layout-cache-path.cpp
)
target_include_directories(test-q8-0-layout-cache-path PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-q8-0-layout-cache-path PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-q8-0-layout-cache-path PRIVATE "-fsycl")
target_compile_definitions(test-q8-0-layout-cache-path PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_sycl::test_layout_override_guard exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-q8-0-layout-cache-path PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-q8-0-layout-cache-path COMMAND test-q8-0-layout-cache-path)
set_tests_properties(test-q8-0-layout-cache-path PROPERTIES
    LABELS "sycl;layout;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-q8-0-layout-cache-path-mmvq
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-q8-0-layout-cache-path-mmvq.cpp
)
target_include_directories(test-q8-0-layout-cache-path-mmvq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-q8-0-layout-cache-path-mmvq PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-q8-0-layout-cache-path-mmvq PRIVATE "-fsycl")
target_compile_definitions(test-q8-0-layout-cache-path-mmvq PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# ggml_sycl::test_layout_override_guard exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-q8-0-layout-cache-path-mmvq PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-q8-0-layout-cache-path-mmvq COMMAND test-q8-0-layout-cache-path-mmvq)
set_tests_properties(test-q8-0-layout-cache-path-mmvq PROPERTIES
    LABELS "sycl;layout;mmvq;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-mxfp4-stored-gemm-soa-small-m
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mxfp4-stored-gemm-soa-small-m.cpp
)
target_include_directories(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE "-fsycl")
target_compile_definitions(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-mxfp4-stored-gemm-soa-small-m PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-mxfp4-stored-gemm-soa-small-m COMMAND test-sycl-mxfp4-stored-gemm-soa-small-m)
# SKIP_RETURN_CODE must land in the same change as the test's exit-77 skip
# path (llama.cpp-vexg precedent): without it ctest scores 77 as a hard
# failure, turning a legitimate no-device skip into a red test.
set_tests_properties(test-sycl-mxfp4-stored-gemm-soa-small-m PROPERTIES
    LABELS "sycl;mxfp4;stored_gemm;tdd;vtfs"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# llama.cpp-g7v8: a pass of 2 to R rows on the decode route has each row's bits of the one-row decode (the fused
# gate+up+GLU and cached-Q8 down dispatchers on random MXFP4 experts). No model; runs GPU kernels.
add_executable(test-sycl-moe-rows-decode-device
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-rows-decode-device.cpp
)
target_include_directories(test-sycl-moe-rows-decode-device PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-rows-decode-device PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-rows-decode-device PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-rows-decode-device PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-rows-decode-device PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-rows-decode-device PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-moe-rows-decode-device COMMAND test-sycl-moe-rows-decode-device)
set_tests_properties(test-sycl-moe-rows-decode-device PROPERTIES
    LABELS "sycl;mxfp4;moe;g7v8"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-cpu-dispatch
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-cpu-dispatch.cpp
)
target_include_directories(test-sycl-cpu-dispatch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-cpu-dispatch PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-cpu-dispatch PRIVATE "-fsycl")
target_compile_definitions(test-sycl-cpu-dispatch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-cpu-dispatch PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-cpu-dispatch PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-cpu-dispatch COMMAND test-sycl-cpu-dispatch)
set_tests_properties(test-sycl-cpu-dispatch PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch2"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
# The same binary's host-expert trace tests (llama.cpp-y9i6). The trace flag is
# read once per process, so they run in a process of their own with it set,
# and the registration above covers the production path untraced.
add_test(NAME test-sycl-cpu-dispatch-trace COMMAND test-sycl-cpu-dispatch --trace-tests)
set_tests_properties(test-sycl-cpu-dispatch-trace PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch2"
    ENVIRONMENT "GGML_SYCL_MOE_IDS_COPY_TRACE=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)

# Host-only CPU expert matvec bandwidth bench (llama.cpp-cego). Not part of
# `all`, not a test: it opens no SYCL queue, like test-sycl-cpu-dispatch above,
# but it is a measurement, not a gate. Build on demand with
#   ./scripts/sycl-build.sh bench-cpu-expert-matvec
add_executable(bench-cpu-expert-matvec EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tools/cpu-expert-bench/bench-cpu-expert-matvec.cpp
)
target_include_directories(bench-cpu-expert-matvec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
# Same host ISA as cpu-dispatch.cpp (AVX2 + FMA + AVX-VNNI + AVX-VNNI-INT8) plus
# F16C for the prototype kernels' scale conversion.
target_compile_options(bench-cpu-expert-matvec PRIVATE "-fsycl" "-Wno-narrowing"
    "-mavx2" "-mfma" "-mf16c" "-mavxvnni" "-mavxvnniint8")
target_link_options(bench-cpu-expert-matvec PRIVATE "-fsycl")
target_compile_definitions(bench-cpu-expert-matvec PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(bench-cpu-expert-matvec PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(bench-cpu-expert-matvec PRIVATE IntelSYCL::SYCL_CXX)
endif()
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-expert-parallelism
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-expert-parallelism.cpp
)
target_include_directories(test-sycl-moe-expert-parallelism PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-expert-parallelism PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-expert-parallelism PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-expert-parallelism PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-expert-parallelism PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-expert-parallelism PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-moe-expert-parallelism COMMAND test-sycl-moe-expert-parallelism)
set_tests_properties(test-sycl-moe-expert-parallelism PROPERTIES
    LABELS "sycl;moe;tdd;0igs-batch2"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-identity-hash
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-identity-hash.cpp
)
target_include_directories(test-sycl-moe-identity-hash PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-identity-hash PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-identity-hash PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-identity-hash PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-moe-identity-hash PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-moe-identity-hash PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-moe-identity-hash COMMAND test-sycl-moe-identity-hash)
set_tests_properties(test-sycl-moe-identity-hash PROPERTIES
    LABELS "sycl;moe;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # Exits 77 when the binary was built without GGML_USE_SYCL; without this the
    # skip would be reported as a failure instead of a skip.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# Regression test (llama.cpp-s83n) pinning the multi-model weight-identity
# lookup order fixed by llama.cpp-n3pw (commit 6f38363f1): the owner is
# resolved from the tensor's own extra->model_id BEFORE the published-plan
# fallback. Host-side: drives the lifecycle load-transaction + weight-identity
# registries directly and never opens a device or allocates GPU memory.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-weight-identity-multi-model
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-weight-identity-multi-model.cpp
)
target_include_directories(test-sycl-weight-identity-multi-model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-weight-identity-multi-model PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-weight-identity-multi-model PRIVATE "-fsycl")
target_compile_definitions(test-sycl-weight-identity-multi-model PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-weight-identity-multi-model PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-weight-identity-multi-model PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-weight-identity-multi-model COMMAND test-sycl-weight-identity-multi-model)
set_tests_properties(test-sycl-weight-identity-multi-model PROPERTIES
    LABELS "sycl;weight-identity;hostonly;s83n"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # Exits 77 when the binary was built without GGML_USE_SYCL; without this
    # the skip would be reported as a failure instead of a skip.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# A device test. Route validation and retention build canonical WEIGHT
# snapshots over stack storage, but the owned-slice and scoped production-route
# cases open a queue on the first device and allocate through unified_alloc, so
# the unified cache reserves its VRAM arena there (~29.9 GB on the B70), and the
# route cases run the admitted Q1_0/NVFP4 kernel. Labelled cache;device, run
# serially and pinned to the B70, like the other device registrations.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-moe-resolved-batch
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-moe-resolved-batch.cpp
)
target_include_directories(test-sycl-moe-resolved-batch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-moe-resolved-batch PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-moe-resolved-batch PRIVATE "-fsycl")
target_compile_definitions(test-sycl-moe-resolved-batch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_RETENTION_IDENTITY_TESTING=1
    GGML_SYCL_PRIVATE_TESTING=1
)
# mem_handle::set_canonical_identity_for_test, which this fixture's friend
# lease builder calls under GGML_SYCL_RETENTION_IDENTITY_TESTING, is declared
# and defined only in the private object backend.
target_link_libraries(test-sycl-moe-resolved-batch PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-moe-resolved-batch COMMAND test-sycl-moe-resolved-batch)
set_tests_properties(test-sycl-moe-resolved-batch PROPERTIES
    LABELS "sycl;moe;cache;device;retained-route"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    RUN_SERIAL TRUE
    TIMEOUT 180
)
endif()

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-orchestrator
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-orchestrator.cpp
)
target_include_directories(test-sycl-orchestrator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-orchestrator PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-orchestrator PRIVATE "-fsycl")
target_compile_definitions(test-sycl-orchestrator PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-orchestrator PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-sycl-orchestrator COMMAND test-sycl-orchestrator)
set_tests_properties(test-sycl-orchestrator PROPERTIES
    LABELS "sycl;orchestrator;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# The backend's fatal exit: a child process must end without running an exit handler or a static destructor. The
# helper, control and classify modes touch no device.
if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-fatal-exit
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-sycl-fatal-exit.cpp
)
target_include_directories(test-sycl-fatal-exit PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-fatal-exit PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-fatal-exit PRIVATE "-fsycl")
target_compile_definitions(test-sycl-fatal-exit PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-sycl-fatal-exit PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-sycl-fatal-exit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# TIMEOUT covers the capture mode's four children, each bounded at 35 s by the parent.
foreach(_fatal_mode IN ITEMS helper control classify capture settle settle-off settle-cap abort-settle abort-settle-chain)
    add_test(NAME test-sycl-fatal-exit-${_fatal_mode} COMMAND test-sycl-fatal-exit ${_fatal_mode})
    set_tests_properties(test-sycl-fatal-exit-${_fatal_mode} PROPERTIES
        LABELS "sycl;fatal-exit"
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        TIMEOUT 150
    )
endforeach()
# The device modes inject the loss a lost device throws, at MUL_MAT_ID, at any op, at the synchronize wait and at the
# graph boundary. Each child sets its own GGML_SYCL_TEST_INJECT_DEVICE_LOST (see device_injection() in the test), so a
# mode runs by hand with no environment beyond the device selector.
# Before the fatal exit waited, a fast exit on a healthy card often left "Fault response" lines and copy or compute
# engine resets in the kernel log, scoped to the dying process's own context. Once, when the modes ran one second
# apart under ctest, the fourth process hung on its first copy and the kernel reset the whole GT about 35 s later.
# The fatal exit now waits for the driver's submission rings before it ends the process, 200 ms by default
# (GGML_SYCL_FATAL_EXIT_SETTLE_MS). In a device check on 2026-11-16 (Arc Pro B50, compute-runtime 26.44), 20 fast
# exits with that wait (the four modes, five rounds, 12 s apart) left no fault, engine reset or CAT error line in the
# kernel log, and none hung. Without the wait, on the same card and driver the same day, 16 of 22 fast exits left such
# lines. Twenty clean runs cannot rule out a rare hang.
# The label fatal-exit-device still keeps the four device modes out of the documented full sweep: a test that ctest
# kills at its TIMEOUT ends without the wait, and may still leave copy-engine work on the card, which no run has
# checked. For the same reason each mode's parent still waits 12 s after its child before it returns, the spacing the
# device check used. Run them by their label, one at a time:
# ctest -L '^fatal-exit-device$' -j 1. scripts/check-ctest-safety-net.sh knows the label and fails if the sweep
# selects a test carrying it.
set(_fatal_device_env "ONEAPI_DEVICE_SELECTOR=level_zero:1"
                      "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
foreach(_fatal_site IN ITEMS mmid op sync graph)
    add_test(NAME test-sycl-fatal-exit-${_fatal_site} COMMAND test-sycl-fatal-exit ${_fatal_site})
    set_tests_properties(test-sycl-fatal-exit-${_fatal_site} PROPERTIES
        LABELS "sycl;fatal-exit;device;B50;fatal-exit-device"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "${_fatal_device_env}"
        TIMEOUT 120
    )
endforeach()
endif() # static SYCL backend fixture

# ---------------------------------------------------------------------------
# Task 16 accepted restoration set: previously inactive registrations.
#
# These fixtures use the static backend topology. A GGML_BACKEND_DL build makes
# ggml-sycl a MODULE library, which cannot be linked into an executable; the DL
# lifecycle fixtures above exercise that topology through the public registry.
# Each target stays explicit so its source and link contract can be audited
# independently by the remaining Task 17 stages.
# ---------------------------------------------------------------------------

if (NOT GGML_BACKEND_DL)
    add_executable(test-cpu-gpu-soa-interaction
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-cpu-gpu-soa-interaction.cpp
    )
    target_include_directories(test-cpu-gpu-soa-interaction PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-cpu-gpu-soa-interaction PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-cpu-gpu-soa-interaction PRIVATE "-fsycl")
    target_compile_definitions(test-cpu-gpu-soa-interaction PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-cpu-gpu-soa-interaction PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-cpu-gpu-soa-interaction PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-cpu-gpu-soa-interaction COMMAND test-cpu-gpu-soa-interaction)
    set_tests_properties(test-cpu-gpu-soa-interaction PROPERTIES
        LABELS "sycl;sycl-restored;gpu;soa;interaction;restored"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_VRAM_ARENA=0;GGML_SYCL_ASYNC_MEM=1"
        RUN_SERIAL TRUE
    )
endif()

# Source-only contract: valid for both static and dynamic backend topologies.
add_test(NAME test-sycl-soa-reorder-source-contract
    COMMAND ${CMAKE_COMMAND}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/ggml-sycl.cpp
        -DCACHE_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/unified-cache.cpp
        -DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-cpu-gpu-soa-interaction.cpp
        -P ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-soa-reorder-source-contract.cmake
)
set_tests_properties(test-sycl-soa-reorder-source-contract PROPERTIES
    LABELS "sycl;source-contract;soa;restored"
)

if (NOT GGML_BACKEND_DL)
    add_executable(test-mmvq-q8-0-streaming-bench
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-mmvq-q8-0-streaming-bench.cpp
    )
    target_include_directories(test-mmvq-q8-0-streaming-bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-mmvq-q8-0-streaming-bench PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-mmvq-q8-0-streaming-bench PRIVATE "-fsycl")
    target_compile_definitions(test-mmvq-q8-0-streaming-bench PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        GGML_SYCL_PRIVATE_TESTING=1
    )
    target_link_libraries(test-mmvq-q8-0-streaming-bench PRIVATE ggml-sycl-private-fixtures)
    # llama.cpp-u2mz removed a bare `add_test(NAME test-mmvq-q8-0-streaming-bench
    # COMMAND test-mmvq-q8-0-streaming-bench)` here. It carried no ENVIRONMENT, so
    # it always printed "SKIP: set GGML_SYCL_MMVQ_BENCH=1 to run" and exited 77 --
    # a registration that could never do work. The three names below drive the
    # same binary with the env it needs, and are the live ones.
    add_test(NAME test-mmvq-q8-0-streaming-smoke COMMAND test-mmvq-q8-0-streaming-bench)
    set_tests_properties(test-mmvq-q8-0-streaming-smoke PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MMVQ_BENCH=1;GGML_SYCL_MMVQ_BENCH_MODE=cache;GGML_SYCL_MMVQ_BENCH_NROWS=256;GGML_SYCL_MMVQ_BENCH_NCOLS=512;GGML_SYCL_MMVQ_BENCH_ITERS=1;GGML_SYCL_MMVQ_BENCH_WARMUP=0;GGML_SYCL_MMVQ_BENCH_SLICE_MB=1;GGML_SYCL_MMVQ_BENCH_BUFFERS=1"
    )
    add_test(NAME test-mmq-q8-0-streaming-smoke COMMAND test-mmvq-q8-0-streaming-bench)
    set_tests_properties(test-mmq-q8-0-streaming-smoke PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MMVQ_BENCH=1;GGML_SYCL_MMVQ_BENCH_MODE=mmq;GGML_SYCL_MMVQ_BENCH_MMQ_NROWS=512;GGML_SYCL_MMVQ_BENCH_MMQ_NCOLS=2048;GGML_SYCL_MMVQ_BENCH_MMQ_NTOKENS=4;GGML_SYCL_MMVQ_BENCH_MMQ_ITERS=1;GGML_SYCL_MMVQ_BENCH_MMQ_WARMUP=0;GGML_SYCL_MMVQ_BENCH_MMQ_BUDGET_MB=64"
    )
    add_test(NAME test-mmq-q8-0-streaming-forced COMMAND test-mmvq-q8-0-streaming-bench)
    set_tests_properties(test-mmq-q8-0-streaming-forced PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MMVQ_BENCH=1;GGML_SYCL_MMVQ_BENCH_MODE=mmq;GGML_SYCL_MMVQ_BENCH_MMQ_NROWS=512;GGML_SYCL_MMVQ_BENCH_MMQ_NCOLS=2048;GGML_SYCL_MMVQ_BENCH_MMQ_NTOKENS=4;GGML_SYCL_MMVQ_BENCH_MMQ_ITERS=1;GGML_SYCL_MMVQ_BENCH_MMQ_WARMUP=0;GGML_SYCL_MMVQ_BENCH_MMQ_BUDGET_MB=1"
    )
    set_tests_properties(
        test-mmvq-q8-0-streaming-smoke
        test-mmq-q8-0-streaming-smoke
        test-mmq-q8-0-streaming-forced
        PROPERTIES
        LABELS "sycl;sycl-restored;gpu;benchmark;manual;streaming;restored"
    )
    set_tests_properties(
        test-mmq-q8-0-streaming-smoke
        test-mmq-q8-0-streaming-forced
        PROPERTIES
        SKIP_RETURN_CODE 77
    )
endif()

if (NOT GGML_BACKEND_DL)
    add_executable(test-mxfp4-xmx-tiled
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-mxfp4-xmx-tiled.cpp
    )
    target_include_directories(test-mxfp4-xmx-tiled PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-mxfp4-xmx-tiled PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-mxfp4-xmx-tiled PRIVATE "-fsycl")
    target_compile_definitions(test-mxfp4-xmx-tiled PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-mxfp4-xmx-tiled PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-mxfp4-xmx-tiled PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-mxfp4-xmx-tiled COMMAND test-mxfp4-xmx-tiled)
    set_tests_properties(test-mxfp4-xmx-tiled PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;sycl-restored;gpu;xmx;tiled;restored"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
endif()

# llama.cpp-lis9 (plan Task G2): numerics gate for the opt-in CU-scaled
# K-split of the MXFP4 gate/up decode DPAS kernel
# (GGML_SYCL_MXFP4_GATEUP_KSPLIT). Forks+execv's itself per S value (see the
# source file's own header comment), so it needs its OWN process image, not
# just a plain in-process call. This needs no special ENVIRONMENT handling
# for that: execv() (unlike execve() with an explicit envp) leaves the
# calling process's entire environment untouched, so LD_LIBRARY_PATH and
# ONEAPI_DEVICE_SELECTOR from ctest's ENVIRONMENT property below reach every
# re-exec'd child automatically, the same way they reach the top-level
# process ctest launches.
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-mxfp4-gateup-ksplit-numerics
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mxfp4-gateup-ksplit-numerics.cpp
    )
    target_include_directories(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE "-fsycl")
    target_compile_definitions(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-mxfp4-gateup-ksplit-numerics PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-sycl-mxfp4-gateup-ksplit-numerics COMMAND test-sycl-mxfp4-gateup-ksplit-numerics)
    set_tests_properties(test-sycl-mxfp4-gateup-ksplit-numerics PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;mxfp4;gateup;ksplit;tdd;lis9"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 180
    )
endif()

if (NOT GGML_BACKEND_DL)
    add_executable(test-q6k-reorder-dispatch
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-q6k-reorder-dispatch.cpp
    )
    target_include_directories(test-q6k-reorder-dispatch PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-q6k-reorder-dispatch PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-q6k-reorder-dispatch PRIVATE "-fsycl")
    target_compile_definitions(test-q6k-reorder-dispatch PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
        GGML_SYCL_PRIVATE_TESTING=1
    )
    target_link_libraries(test-q6k-reorder-dispatch PRIVATE ggml-sycl-private-fixtures)
    add_test(NAME test-q6k-reorder-dispatch COMMAND test-q6k-reorder-dispatch)
    set_tests_properties(test-q6k-reorder-dispatch PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;sycl-restored;gpu;q6k;reorder;dispatch;restored"
        RUN_SERIAL TRUE
    )
endif()

if (NOT GGML_BACKEND_DL AND GGML_SYCL_DNNL)
    add_executable(test-sycl-fattn-onednn-descriptors
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-fattn-onednn-descriptors.cpp
    )
    target_include_directories(test-sycl-fattn-onednn-descriptors PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-fattn-onednn-descriptors PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-fattn-onednn-descriptors PRIVATE "-fsycl")
    target_compile_definitions(test-sycl-fattn-onednn-descriptors PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-fattn-onednn-descriptors PRIVATE ggml-base ggml ggml-cpu ggml-sycl DNNL::dnnl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-fattn-onednn-descriptors PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-sycl-fattn-onednn-descriptors COMMAND test-sycl-fattn-onednn-descriptors)
    set_tests_properties(test-sycl-fattn-onednn-descriptors PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;sycl-restored;gpu;onednn;fattn;descriptors;restored"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
    # llama.cpp-jwjz: the same cases with the DIRECT Graph-scratch cap at 1 MiB, so the dispatcher splits
    # the production-scale ops into query-row chunks; plus two cases whose last chunk is shorter. The mode
    # asserts the dispatcher's budget (half the cap) is the one the planner check uses, and that the
    # Graph-scratch high water stays within two budgets, which an unsplit execute would exceed.
    add_test(NAME test-sycl-fattn-onednn-descriptors-chunked COMMAND test-sycl-fattn-onednn-descriptors --chunked)
    set_tests_properties(test-sycl-fattn-onednn-descriptors-chunked PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;gpu;onednn;fattn;descriptors"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
endif()

if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-set-rows-owner-routing
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-set-rows-owner-routing.cpp
    )
    target_include_directories(test-sycl-set-rows-owner-routing PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-set-rows-owner-routing PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-set-rows-owner-routing PRIVATE "-fsycl")
    target_compile_definitions(test-sycl-set-rows-owner-routing PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-set-rows-owner-routing PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-set-rows-owner-routing PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-sycl-set-rows-owner-routing COMMAND test-sycl-set-rows-owner-routing)
    set_tests_properties(test-sycl-set-rows-owner-routing PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;sycl-restored;gpu;set-rows;owner-routing;restored"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
endif()

# Bounds gate for the SET_ROWS index contract (llama.cpp-nhip). Unlike the
# owner-routing test above this one runs kernels on a device, so ENVIRONMENT pins
# the selector: an unpinned run enumerates the iGPU, whose reported "VRAM" is
# system RAM (see CLAUDE.md, llama.cpp-403s).
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-set-rows-bounds
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-set-rows-bounds.cpp
    )
    target_include_directories(test-sycl-set-rows-bounds PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-set-rows-bounds PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-set-rows-bounds PRIVATE "-fsycl")
    target_compile_definitions(test-sycl-set-rows-bounds PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-set-rows-bounds PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-set-rows-bounds PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-sycl-set-rows-bounds COMMAND test-sycl-set-rows-bounds)
    set_tests_properties(test-sycl-set-rows-bounds PROPERTIES
        LABELS "sycl;gpu;set-rows;bounds"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
endif()

if (NOT GGML_BACKEND_DL)
    add_executable(test-unified-dispatch-integration
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-unified-dispatch-integration.cpp
    )
    target_include_directories(test-unified-dispatch-integration PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-unified-dispatch-integration PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-unified-dispatch-integration PRIVATE "-fsycl")
    target_compile_definitions(test-unified-dispatch-integration PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-unified-dispatch-integration PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-unified-dispatch-integration PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    add_test(NAME test-unified-dispatch-integration COMMAND test-unified-dispatch-integration)
    set_tests_properties(test-unified-dispatch-integration PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;sycl-restored;gpu;unified;dispatch;integration;restored"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )
endif()

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-unified-cache
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-unified-cache.cpp
)
target_include_directories(test-sycl-unified-cache PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-unified-cache PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-unified-cache PRIVATE "-fsycl")
target_compile_definitions(test-sycl-unified-cache PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-unified-cache PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-unified-cache PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-unified-cache COMMAND test-sycl-unified-cache)
set_tests_properties(test-sycl-unified-cache PROPERTIES
    LABELS "sycl;hostonly;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-unified-memory-e2e
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-unified-memory-e2e.cpp
)
target_include_directories(test-sycl-unified-memory-e2e PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-unified-memory-e2e PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-unified-memory-e2e PRIVATE "-fsycl")
target_compile_definitions(test-sycl-unified-memory-e2e PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-unified-memory-e2e PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-unified-memory-e2e PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-unified-memory-e2e COMMAND test-sycl-unified-memory-e2e)
set_tests_properties(test-sycl-unified-memory-e2e PROPERTIES
    # Not "hostonly": this fixture allocates GBs of device memory through the
    # unified cache on device 0 (llama.cpp-mequ).
    LABELS "sycl;tdd;0igs-batch2"
    # ONEAPI_DEVICE_SELECTOR pins ONE device (level_zero:0, the B70).  It fixes
    # the meaning of the in-process index 0 this test passes to
    # get_unified_cache_for_device(), and keeps the iGPU out of the run -- its
    # "VRAM" is 231.7 GB of system RAM, and a fixture that reserves an arena
    # against that figure drives host Shmem to ~128 GB (llama.cpp-403s).
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # Exits 77 when a capability or configuration it needs is absent: no SYCL
    # device, no unified cache, or a cache that already existed and so could not
    # take the pinned budget every subcase sizes itself from.  Without
    # SKIP_RETURN_CODE ctest renders that as FAILED rather than Skipped
    # (llama.cpp-ivin).
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-xmx-unified-correctness
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-xmx-unified-correctness.cpp
)
target_include_directories(test-sycl-xmx-unified-correctness PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-xmx-unified-correctness PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-xmx-unified-correctness PRIVATE "-fsycl")
target_compile_definitions(test-sycl-xmx-unified-correctness PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-xmx-unified-correctness PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-xmx-unified-correctness PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-xmx-unified-correctness COMMAND test-sycl-xmx-unified-correctness)
set_tests_properties(test-sycl-xmx-unified-correctness PROPERTIES
    LABELS "sycl;xmx;tdd;0igs-batch2"
    # ONEAPI_DEVICE_SELECTOR pins ONE device (level_zero:0, the B70 -- the
    # XMX-relevant card).  Unpinned, ggml_sycl_routable_device_count() > 1 makes
    # graph_compute() log "Multi-device SYCL execution active: disabling full
    # graph replay", which the test reports as informational graph state; pinning
    # keeps that noise out.  It also fixes the meaning of the in-process device
    # index the test passes to ggml_backend_sycl_init() (SYCL_DEVICE_INDEX = 0),
    # and keeps the iGPU out of the run -- unpinned, the iGPU's 231.7 GB of
    # "VRAM" is system RAM and drives host Shmem to ~128 GB (llama.cpp-403s).
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # Exits 77 when a capability or configuration it needs is absent: no SYCL
    # device, no CPU backend, or SYCL CPU offload enabled (which makes GPU
    # execution unprovable).  Without SKIP_RETURN_CODE ctest renders that as
    # FAILED rather than Skipped (llama.cpp-ivin).
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-tiered-dispatch
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-tiered-dispatch.cpp
)
target_include_directories(test-tiered-dispatch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-tiered-dispatch PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-tiered-dispatch PRIVATE "-fsycl")
target_compile_definitions(test-tiered-dispatch PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-tiered-dispatch PRIVATE ggml-base ggml ggml-cpu ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-tiered-dispatch PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-tiered-dispatch COMMAND test-tiered-dispatch)
set_tests_properties(test-tiered-dispatch PROPERTIES
    LABELS "sycl;dispatch;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_VRAM_ARENA=1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-xmx-host-streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-xmx-host-streaming.cpp
)
target_include_directories(test-xmx-host-streaming PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-xmx-host-streaming PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-xmx-host-streaming PRIVATE "-fsycl")
target_compile_definitions(test-xmx-host-streaming PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
# llama.cpp-u2mz: test-xmx-host-streaming.cpp gates its whole body on
# GGML_SYCL_XMX_GEMM && GGML_SYCL_MMQ_XMX, but both are set on the LIBRARY as
# `target_compile_definitions(ggml-sycl PRIVATE ...)` (lines 89 and 570), so
# they never reached this target and no -D a user could pass would execute one
# line of the test. Mirror the library's own conditions here, so that turning
# the options on turns the test on too.
if (GGML_SYCL_MMQ_XMX)
    target_compile_definitions(test-xmx-host-streaming PRIVATE GGML_SYCL_MMQ_XMX)
endif()
if (GGML_SYCL_XMX_GEMM)
    target_compile_definitions(test-xmx-host-streaming PRIVATE GGML_SYCL_XMX_GEMM)
endif()
# ggml_sycl::test_layout_override_guard exists only in the private object
# backend; the ordinary DSO carries no layout-override seam.
target_link_libraries(test-xmx-host-streaming PRIVATE ggml-sycl-private-fixtures)
add_test(NAME test-xmx-host-streaming COMMAND test-xmx-host-streaming)
# "cache": with XMX on it builds backend buffers and computes on the device, the
# GPU-allocating family rule 2 describes, so it runs by name or in the serial
# cache|mem-handle pass.
set_tests_properties(test-xmx-host-streaming PROPERTIES
    LABELS "sycl;xmx;cache;tdd;0igs-batch2"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # 77 = XMX off at build time, no SYCL backend, or a device without XMX
    # INT8/Q4_0. With both options OFF (the default) this test SKIPS -- which is
    # the honest report; it used to exit 0 and read as a pass.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

# test-xmx-kernel-config was DELETED by llama.cpp-u2mz. Every check in it was a
# static_assert and every subtest ended `return true;`, so main had exactly one
# reachable exit -- and worse, a wrong constant failed the BUILD while ctest then
# ran the previous binary and printed "All tests PASSED!". Two of its eight
# subtests static_asserted arithmetic on literals (8*32 == 256).
#
# It was not repaired into a runtime test because the header it gates is dead:
# xmx-kernel-config.hpp is included only by xmx-unified-q4-kernel.hpp, which is
# included only by tests. Giving it runtime checks would have produced a
# real-looking test over code no shipped path reaches.

# test-xmx-quant-loaders was DELETED by llama.cpp-u2mz: xmx-quant-loaders.hpp is
# included only by xmx-unified-q4-kernel.hpp, whose only includer was a test, so
# the include chain terminates and no production TU pulls any of it in.

# test-xmx-unified-kernel was DELETED by llama.cpp-u2mz. Titled "matches outputs
# of all 7 original kernel variants", it compared compute_reference_q4_0_q8_1
# -- a host loop whose own comment says it "computes the same result regardless
# of Config", the template parameter being unused -- against a line-for-line
# duplicate of itself in the same file. No SYCL kernel, no joint_matrix, and no
# UnifiedXMXKernel::operator() was ever invoked.

if (NOT GGML_BACKEND_DL)
# Test: reset_model_weight_entries() must preserve entries still leased by a
# live model at a model-load boundary instead of aborting (llama.cpp-ljb9,
# commit acdb192d4), and must keep id_to_key_ pointed at a surviving layout
# sibling rather than dangling.
#
# It also carries the model-OWNERSHIP tests for llama.cpp-0qlw / 9f3a2e0f0: a
# live model's IDLE weights (in_use_count == 0 between graphs) must survive
# another model's load boundary, and the two reclaim modes must keep their
# opposite treatment of unattributed entries. Each preserve assertion is paired
# with a mutation control that forces live_model_mask_ to 0 and requires the
# same entry to be reclaimed -- without which "preserved N of N" is equally
# what a no-op prints. This file is the affordable instrument for that claim:
# test-thread-safety needs 156-180 GB of Shmem and currently SEGFAULTs for two
# unrelated reasons, while this test measured peak RSS 317 MB (see below).
#
# Registered outside the GGML_SYCL_BUILD_XMX_TESTS
# guard (which defaults OFF) so it always runs -- mirrors the _residency_test
# loop above: no device kernel code of its own, so it only needs -fsycl to
# link against the prebuilt ggml-sycl library, not the full XMX AOT target list.
set(RESET_MODEL_WEIGHT_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
endif() # static SYCL backend fixture

if (NOT GGML_BACKEND_DL)
add_executable(test-sycl-reset-model-weight-lease-preserve
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-reset-model-weight-lease-preserve.cpp
)
target_include_directories(test-sycl-reset-model-weight-lease-preserve PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-reset-model-weight-lease-preserve PRIVATE ${RESET_MODEL_WEIGHT_TEST_SYCL_OPTIONS})
target_link_options(test-sycl-reset-model-weight-lease-preserve PRIVATE ${RESET_MODEL_WEIGHT_TEST_SYCL_OPTIONS})
target_compile_definitions(test-sycl-reset-model-weight-lease-preserve PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
target_link_libraries(test-sycl-reset-model-weight-lease-preserve PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-reset-model-weight-lease-preserve PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME sycl-reset-model-weight-lease-preserve COMMAND test-sycl-reset-model-weight-lease-preserve)
# ENVIRONMENT pins the B50 (the validation card) rather than the B70, and it is
# load-bearing: the test's own source falls back to level_zero:0 -- the B70, i.e.
# the benchmark card -- when nothing is set, so a bare `ctest -R` or the throttled
# full sweep would otherwise land it there and perturb a run in progress.  Matches
# test-sycl-zone-reset-live-refusal / unpin-event / env-report in tests/CMakeLists.txt.
# The surrounding tests in THIS file predate that convention and pin nothing; do not
# take their silence as the local rule.
#
# LABELS deliberately omit a task id.  Neither "sycl" nor "lease" nor "bugfix" is in
# CLAUDE.md's `-LE 'residency|mem-handle|cache'` denylist, so the throttled sweep runs
# this test -- which is the point.  Measured before dropping the hazard labels:
# free -g flat at 210 GB, peak RSS 317 MB, against a family that reaches ~227 GB.
set_tests_properties(sycl-reset-model-weight-lease-preserve PROPERTIES
    LABELS "sycl;lease;bugfix"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # The test exits 77 when no GPU is present, and when built without the SYCL
    # backend at all. Without this, ctest renders 77 as FAILED rather than the
    # intended Skipped. Matches mmq-xmx-dispatch (0f48c5352, llama.cpp-k208).
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif() # static SYCL backend fixture

add_executable(test-sycl-e2e-profile
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-e2e-profile.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/e2e-profile.cpp
)
target_include_directories(test-sycl-e2e-profile PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_definitions(test-sycl-e2e-profile PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
add_test(NAME test-sycl-e2e-profile COMMAND test-sycl-e2e-profile)
set_tests_properties(test-sycl-e2e-profile PROPERTIES
    LABELS "sycl;profile;tdd"
    TIMEOUT 120
)

add_executable(test-sycl-timeline
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-timeline.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/sycl-timeline.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/sycl-itt.cpp
)
target_include_directories(test-sycl-timeline PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_definitions(test-sycl-timeline PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
add_test(NAME test-sycl-timeline COMMAND test-sycl-timeline)
set_tests_properties(test-sycl-timeline PROPERTIES
    LABELS "sycl;profile;timeline;tdd"
    TIMEOUT 120
)

add_executable(test-sycl-esimd-float-atomic-compile
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-esimd-float-atomic-compile.cpp
)
target_compile_options(test-sycl-esimd-float-atomic-compile PRIVATE -fsycl -Wno-narrowing)
target_link_options(test-sycl-esimd-float-atomic-compile PRIVATE -fsycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-esimd-float-atomic-compile PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-esimd-float-atomic-compile COMMAND test-sycl-esimd-float-atomic-compile)
set_tests_properties(test-sycl-esimd-float-atomic-compile PROPERTIES
    LABELS "sycl;esimd;compile;tdd"
    # 77 = no device / no ESIMD runtime. Until llama.cpp-u2mz every path in this
    # test returned 0, including all four catch blocks, so an absent device and
    # a working fadd atomic were indistinguishable.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# LEVEL_ZERO_LOADER was located above for the packed-K native-event fixture.
add_executable(test-sycl-level-zero-vmem-feasibility
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-level-zero-vmem-feasibility.cpp
)
target_link_libraries(test-sycl-level-zero-vmem-feasibility PRIVATE ${LEVEL_ZERO_LOADER})
add_test(NAME test-sycl-level-zero-vmem-feasibility COMMAND test-sycl-level-zero-vmem-feasibility)
set_tests_properties(test-sycl-level-zero-vmem-feasibility PROPERTIES
    LABELS "sycl;level-zero;vmem;tdd"
    # 77 = genuine absence (no Level Zero, no driver, no device). The test used
    # to route EVERY early exit through one skip helper returning 0, including
    # "zeVirtualMemReserve failed" and "zeVirtualMemFree failed" -- which fire
    # only when Level Zero IS present and a call that should have worked did
    # not. That is precisely the result this test exists to find, and it was
    # reported green. Those now exit 1; only real absences exit 77.
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

set(ONEDNN_MXFP4_FEASIBILITY_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
add_executable(test-sycl-onednn-mxfp4-feasibility
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-onednn-mxfp4-feasibility.cpp
)
target_include_directories(test-sycl-onednn-mxfp4-feasibility PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-sycl-onednn-mxfp4-feasibility PRIVATE ${ONEDNN_MXFP4_FEASIBILITY_SYCL_OPTIONS})
target_link_options(test-sycl-onednn-mxfp4-feasibility PRIVATE ${ONEDNN_MXFP4_FEASIBILITY_SYCL_OPTIONS})
target_compile_definitions(test-sycl-onednn-mxfp4-feasibility PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
)
if (GGML_SYCL_DNNL)
    target_link_libraries(test-sycl-onednn-mxfp4-feasibility PRIVATE DNNL::dnnl)
endif()
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-onednn-mxfp4-feasibility PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME test-sycl-onednn-mxfp4-feasibility COMMAND test-sycl-onednn-mxfp4-feasibility)
set_tests_properties(test-sycl-onednn-mxfp4-feasibility PROPERTIES
    LABELS "sycl;onednn;mxfp4;tdd"
    ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    # 77 = could not probe (no oneDNN build, or engine creation failed). This is
    # a capability probe, not a gate: no support matrix it reports is "wrong",
    # so the only failure it can express is "the probe did not happen".
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

# Standalone oneDNN vs SYCL kernel microbenchmark
if (GGML_SYCL_DNNL)
    add_executable(bench-dnnl-ops
        tests/bench-dnnl-ops.cpp
    )
    target_include_directories(bench-dnnl-ops PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    target_compile_options(bench-dnnl-ops PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(bench-dnnl-ops PRIVATE "-fsycl")
    target_compile_definitions(bench-dnnl-ops PRIVATE
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(bench-dnnl-ops PRIVATE DNNL::dnnl)
    if (IntelSYCL_FOUND)
        target_link_libraries(bench-dnnl-ops PRIVATE IntelSYCL::SYCL_CXX)
    endif()
endif()

# Test: architecture-derived GPU family detection (B70/G31 regression).
# Host-only — family_from_architecture / family_from_name are pure functions,
# so no GPU and no AOT target are needed. Registered outside the
# GGML_SYCL_BUILD_XMX_TESTS guard (which defaults OFF) so it always runs, and
# compiled against gpu-arch.cpp directly so it does not pull in libggml-sycl.
# cold-start.cpp joins it for the same reason: derive_initial_config is a pure
# function whose tile choice depends on the family helper, and compiling the
# one TU is far cheaper than linking the backend.
set(GPU_ARCH_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
add_executable(test-gpu-arch
    tests/test-gpu-arch.cpp
    gpu-arch.cpp
    cold-start.cpp
)
target_include_directories(test-gpu-arch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-gpu-arch PRIVATE ${GPU_ARCH_TEST_SYCL_OPTIONS})
target_link_options(test-gpu-arch PRIVATE ${GPU_ARCH_TEST_SYCL_OPTIONS})
# gpu-arch.cpp logs its name-heuristic fallback through GGML_SYCL_DEBUG, whose
# g_ggml_sycl_debug globals are defined in a libggml-sycl TU. This test does not
# link that library (deliberately — it stays host-only and builds in seconds),
# so the macro is stubbed out here, mirroring unified-kernel.cpp's
# XMX_TEST_STANDALONE pattern. Production builds get the real logging.
target_compile_definitions(test-gpu-arch PRIVATE GGML_SYCL_GPU_ARCH_STANDALONE=1)
if (IntelSYCL_FOUND)
    target_link_libraries(test-gpu-arch PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME gpu-arch COMMAND test-gpu-arch)
set_tests_properties(gpu-arch PROPERTIES
    LABELS "sycl;arch;capability;tdd"
    TIMEOUT 60
)

# Test: structural path-scoped arena zone maxima.
# Host-only — zone_scoped_maxima and its predicates are pure functions over a
# vector of descriptors, so no GPU, no AOT target, and no libggml-sycl link.
# Mirrors the test-gpu-arch pattern above for the same reason: the production
# consumer (populate_host_zone_sizing) is static inside a ~94k-line SYCL TU.
# Unlike test-gpu-arch this target deliberately takes NO -fsycl: zone-sizing.cpp
# includes no SYCL header, and staying SYCL-free is what makes it build in
# seconds. (The same file is also globbed into libggml-sycl at :42, where it is
# compiled with -fsycl like every other backend TU; that is the production
# build, this target is the host-only one.)
add_executable(test-zone-sizing
    tests/test-zone-sizing.cpp
    zone-sizing.cpp
)
target_include_directories(test-zone-sizing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
# zone-sizing.cpp reports predicate under-estimates and classifier collapse
# through GGML_LOG_WARN, which lives in ggml-impl.h and resolves to a symbol in
# ggml-base. This test deliberately links neither (that is what keeps it
# host-only and building in seconds), so the log macro is stubbed out here --
# the same arrangement test-gpu-arch uses for GGML_SYCL_DEBUG above. Production
# builds get the real logging.
target_compile_definitions(test-zone-sizing PRIVATE ZONE_SIZING_STANDALONE=1)
# Case 32 (the compute-allocation scope is per thread) starts a std::thread.
find_package(Threads REQUIRED)
target_link_libraries(test-zone-sizing PRIVATE Threads::Threads)
add_test(NAME zone-sizing COMMAND test-zone-sizing)
set_tests_properties(zone-sizing PROPERTIES
    LABELS "sycl;memory;planner;tdd"
    TIMEOUT 60
)

# Test: element width of the recording-time copy kernel (llama.cpp-qhfp).
# Host-only, same arrangement as test-zone-sizing above: graph-safe-memcpy-width.hpp is pure C++ with no SYCL
# header, so no -fsycl, no device and no libggml-sycl link.
add_executable(test-graph-safe-memcpy-width
    tests/test-graph-safe-memcpy-width.cpp
)
target_include_directories(test-graph-safe-memcpy-width PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME graph-safe-memcpy-width COMMAND test-graph-safe-memcpy-width)
set_tests_properties(graph-safe-memcpy-width PROPERTIES
    LABELS "sycl;graph;host;tdd"
    TIMEOUT 60
)

# Test: the CpuExpertPool's row-worker set (llama.cpp-w4e9). cpu-row-workers.hpp names only the standard
# library, so this compiles the same cpu-row-workers.cpp libggml-sycl gets from this directory's file(GLOB),
# with no -fsycl, no device and no libggml-sycl link.
add_executable(test-cpu-row-workers
    tests/test-cpu-row-workers.cpp
    cpu-row-workers.cpp
)
target_include_directories(test-cpu-row-workers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(test-cpu-row-workers PRIVATE Threads::Threads)
add_test(NAME cpu-row-workers COMMAND test-cpu-row-workers)
set_tests_properties(cpu-row-workers PROPERTIES
    LABELS "sycl;moe;hostonly;tdd"
    TIMEOUT 120
)

# Test: the decisions of a mapped window's read on a file-mapping read pool (file-mapping-read-plan.hpp): the
# window's spans, the rows' pieces, the refusal lines and the copy queue's flush bookkeeping. Header-only and
# SYCL-free, so it needs neither SYCL_LINK_ONLY_TEST_OPTIONS nor ggml-base. The source contract
# tests/test-sycl-file-mapping-window-source.py pins that the window entry point and the recycle point use it.
add_executable(test-file-mapping-read-plan
    tests/test-file-mapping-read-plan.cpp
)
target_include_directories(test-file-mapping-read-plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME file-mapping-read-plan COMMAND test-file-mapping-read-plan)
set_tests_properties(file-mapping-read-plan PROPERTIES
    LABELS "sycl;hostonly"
    TIMEOUT 60
)

# Test: the file-mapping read pool (file-mapping-read-pool.hpp), the threads that read a mapped window into its stage.
# The header names only the standard library, so this compiles the same file-mapping-read-pool.cpp and
# cpu-row-workers.cpp libggml-sycl gets from this directory's file(GLOB), with no -fsycl, no device and no
# libggml-sycl link.
add_executable(test-file-mapping-read-pool
    tests/test-file-mapping-read-pool.cpp
    file-mapping-read-pool.cpp
    cpu-row-workers.cpp
)
target_include_directories(test-file-mapping-read-pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test-file-mapping-read-pool PRIVATE Threads::Threads)
add_test(NAME file-mapping-read-pool COMMAND test-file-mapping-read-pool)
set_tests_properties(file-mapping-read-pool PROPERTIES
    LABELS "sycl;hostonly"
    TIMEOUT 120
)

# Test: per-context memo of declined graph signatures (llama.cpp-qhfp). Host-only, same arrangement as
# test-graph-safe-memcpy-width above: graph-prestage-decline-memo.hpp is pure C++.
add_executable(test-graph-prestage-decline-memo
    tests/test-graph-prestage-decline-memo.cpp
)
target_include_directories(test-graph-prestage-decline-memo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME graph-prestage-decline-memo COMMAND test-graph-prestage-decline-memo)
set_tests_properties(graph-prestage-decline-memo PROPERTIES
    LABELS "sycl;graph;host;tdd"
    TIMEOUT 60
)

# Test: the per-context decode prologue memo (signature, slot key, prestage effect list) of a graph llama reuses.
# Host-only, same arrangement: graph-prologue-memo.hpp and graph-segment-cache.hpp include no SYCL header.
add_executable(test-graph-prologue-memo
    tests/test-graph-prologue-memo.cpp
)
target_include_directories(test-graph-prologue-memo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME graph-prologue-memo COMMAND test-graph-prologue-memo)
set_tests_properties(graph-prologue-memo PROPERTIES
    LABELS "sycl;graph;host;tdd"
    TIMEOUT 60
)

# Test: SYCL GET_ROWS Q4_K element decode against ggml's reference, plus the support predicate
# (llama.cpp-qhfp). Host-only: get-rows-kquant.hpp and get-rows-support.hpp include no SYCL header, so the
# device kernel's decode function runs here unchanged. ggml-base supplies the reference quantiser.
add_executable(test-get-rows-q4-k
    tests/test-get-rows-q4-k.cpp
)
target_include_directories(test-get-rows-q4-k PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-get-rows-q4-k PRIVATE ggml-base)
add_test(NAME get-rows-q4-k COMMAND test-get-rows-q4-k)
set_tests_properties(get-rows-q4-k PROPERTIES
    LABELS "sycl;graph;host;tdd"
    TIMEOUT 60
)

# Test: GGML_SYCL_HOST_RESERVE_MB parse robustness (llama.cpp-16el).
# Host-only, same arrangement as test-zone-sizing above and for the same
# reason: host-reserve-env.cpp includes no SYCL header, so the parser is
# compiled directly into this target with no -fsycl, no ggml-base, no device,
# and it builds in seconds. The same file is globbed into libggml-sycl
# (file(GLOB) at :83) for the production call site, the host-arena
# constructor in unified-cache.cpp. Staying SYCL-header-free is therefore a
# live constraint on that TU, not incidental.
add_executable(test-host-reserve-env
    tests/test-host-reserve-env.cpp
    host-reserve-env.cpp
)
target_include_directories(test-host-reserve-env PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME sycl-host-reserve-env COMMAND test-host-reserve-env)
set_tests_properties(sycl-host-reserve-env PROPERTIES
    # Deliberately NOT labelled "cache"/"mem-handle": allocates nothing, opens
    # no device -- must not be excluded from the throttled sweep's denylist.
    LABELS "sycl;host-arena;hostonly;tdd"
    TIMEOUT 60
)

# Test: host-weight registry name-collision classifier (llama.cpp-ttws).
# Host-only, same arrangement as the two above: host-weight-alias.hpp is a
# header-only pure function of ggml_tensor metadata (no SYCL header), so the
# test compiles it directly with no -fsycl and no device. It links ggml-base
# only because the classifier calls ggml_nbytes() and the fixture builds its
# tensors with ggml_init()/ggml_new_tensor_*() in no_alloc contexts.
add_executable(test-host-weight-alias
    tests/test-host-weight-alias.cpp
)
target_include_directories(test-host-weight-alias PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-host-weight-alias PRIVATE ggml-base)
set_target_properties(test-host-weight-alias PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-host-weight-alias COMMAND test-host-weight-alias)
set_tests_properties(sycl-host-weight-alias PROPERTIES
    # Not labelled "cache"/"mem-handle" for the same reason as above.
    LABELS "sycl;registry;hostonly;tdd"
    TIMEOUT 60
)

# Test: a Battlemage device is never gated onto the legacy mul_mat path.
# Guards the gate dispatch.hpp reads (family -> supports_esimd_dpas), which is
# what silently demoted the B70, and calls is_unified_kernel_enabled_for_device
# itself so the disable diagnostic is covered by a run rather than by reading.
# Registered outside the GGML_SYCL_BUILD_XMX_TESTS guard (which defaults OFF)
# and compiled against gpu-arch.cpp directly instead of linking libggml-sycl:
# the backend library would bring in dpct::dev_mgr, whose first use enumerates
# every SYCL device on the machine. The test supplies its own definitions of
# the two backend symbols dispatch.hpp's gate needs, and of the two symbols
# dpct::device_ext's create_queue_impl overloads reference (the async-failure
# handler and the queue-profiling resolver; see the link-seam comment in the
# test), so it stays host-only and needs no GPU.
#
# ggml-base is linked for one reason: dpct::dev_mgr's constructor references
# ggml_abort. That code is never executed here — the negative-device-id path
# returns before any dev_mgr use — but it is emitted, and at -O0 nothing folds
# it away. Linking ggml-base makes the test build at any optimization level
# instead of depending on the optimizer to delete an unreachable branch.
set(ESIMD_DPAS_GATE_TEST_SYCL_OPTIONS
    "-fsycl"
    "-Wno-narrowing"
)
add_executable(test-esimd-dpas-gate
    tests/test-esimd-dpas-gate.cpp
    gpu-arch.cpp
)
target_include_directories(test-esimd-dpas-gate PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_compile_options(test-esimd-dpas-gate PRIVATE ${ESIMD_DPAS_GATE_TEST_SYCL_OPTIONS})
target_link_options(test-esimd-dpas-gate PRIVATE ${ESIMD_DPAS_GATE_TEST_SYCL_OPTIONS})
# gpu-arch.cpp's GGML_SYCL_DEBUG fallback logging resolves to globals defined in
# a libggml-sycl TU, which this test deliberately does not link. Same stub as
# test-gpu-arch uses.
target_compile_definitions(test-esimd-dpas-gate PRIVATE GGML_SYCL_GPU_ARCH_STANDALONE=1)
target_link_libraries(test-esimd-dpas-gate PRIVATE ggml-base)
if (IntelSYCL_FOUND)
    target_link_libraries(test-esimd-dpas-gate PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME esimd-dpas-gate COMMAND test-esimd-dpas-gate)
set_tests_properties(esimd-dpas-gate PROPERTIES
    LABELS "sycl;arch;dispatch;tdd"
    TIMEOUT 60
)

# test-rms-norm-mul-add-broadcast: discriminator for bit1's broadcast-vs-full-residual
# axis (llama.cpp-81gx, source committed c725c4a75, registration supplied by impl-w2).
# Submits real device work, so ONEAPI_DEVICE_SELECTOR is pinned to the validation card
# (level_zero:1) rather than left to whatever a bare ctest run picks up.
if (NOT GGML_BACKEND_DL)
add_executable(test-rms-norm-mul-add-broadcast
    tests/test-rms-norm-mul-add-broadcast.cpp
)
target_include_directories(test-rms-norm-mul-add-broadcast PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include ${SYCL_INCLUDE_DIR})
target_compile_definitions(test-rms-norm-mul-add-broadcast PRIVATE
    GGML_SYCL_WARP_SIZE=32 GGML_SYCL_DNNL=${GGML_SYCL_DNNL})
target_link_libraries(test-rms-norm-mul-add-broadcast PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-rms-norm-mul-add-broadcast PRIVATE IntelSYCL::SYCL_CXX)
endif()
add_test(NAME rms-norm-mul-add-broadcast COMMAND test-rms-norm-mul-add-broadcast)
set_tests_properties(rms-norm-mul-add-broadcast PROPERTIES
    LABELS "sycl;fusion;rms-norm;tdd"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 120)

# test-sycl-select-unselected-branch: the backend does not execute a node without GGML_TENSOR_FLAG_COMPUTE (an
# unselected branch of ggml_build_forward_select, whose inputs the scheduler never uploads). Two F32 scales on one
# device, a sentinel in each output, no scheduler, no model and a few KB of device memory, so it carries no
# model/cache/mem-handle label and the sweep runs it. It submits device work, so the registration pins the
# validation card (level_zero:1); run the binary under level_zero:0 for the B70. Exits 77 when no device is visible.
add_executable(test-sycl-select-unselected-branch
    tests/test-select-unselected-branch.cpp
)
target_include_directories(test-sycl-select-unselected-branch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(test-sycl-select-unselected-branch PRIVATE ggml-base ggml ggml-sycl)
set_target_properties(test-sycl-select-unselected-branch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-select-unselected-branch COMMAND test-sycl-select-unselected-branch)
set_tests_properties(sycl-select-unselected-branch PROPERTIES
    LABELS "sycl;graph;device"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 120)

# test-sycl-weight-readback-layout: ggml_backend_tensor_get returns the bytes ggml_backend_tensor_set (or
# ggml_backend_tensor_set_async) was given, also for a weight the backend stores reordered (SOA), and again after one
# MUL_MAT that uses the weight; an upload through ggml_backend_tensor_set_async is recorded as ggml order.
# Set, get and one small MUL_MAT graph per case: no scheduler, no model, at most 34 MB of device memory per case, so
# it carries no model/cache/mem-handle label and the sweep runs it. It links the shipped ggml-sycl and reads the
# layout records through the read-only seam ggml_sycl::test_get_tensor_layout_records (ggml-sycl-test.hpp, which
# needs the SYCL headers, hence -fsycl). It submits device work, so the registration pins the validation card
# (level_zero:1); run the binary under level_zero:0 for the B70. Exits 77 when no device is visible.
add_executable(test-sycl-weight-readback-layout
    tests/test-weight-readback-layout.cpp
)
target_include_directories(test-sycl-weight-readback-layout PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include ${SYCL_INCLUDE_DIR})
target_compile_options(test-sycl-weight-readback-layout PRIVATE "-fsycl" "-Wno-narrowing")
target_link_options(test-sycl-weight-readback-layout PRIVATE "-fsycl")
target_compile_definitions(test-sycl-weight-readback-layout PRIVATE
    GGML_SYCL_WARP_SIZE=32 GGML_SYCL_DNNL=${GGML_SYCL_DNNL})
target_link_libraries(test-sycl-weight-readback-layout PRIVATE ggml-base ggml ggml-sycl)
if (IntelSYCL_FOUND)
    target_link_libraries(test-sycl-weight-readback-layout PRIVATE IntelSYCL::SYCL_CXX)
endif()
set_target_properties(test-sycl-weight-readback-layout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-weight-readback-layout COMMAND test-sycl-weight-readback-layout)
set_tests_properties(sycl-weight-readback-layout PROPERTIES
    LABELS "sycl;graph;device"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 300)

# Persistent-worker graph-boundary reset proof. Pure host C++: it creates two
# std::threads but no SYCL queue, links no backend library, and takes no -fsycl
# options. A repeated handoff/reset cycle stress-tests the fixture and TLS reuse.
endif() # static SYCL backend fixture

add_executable(test-moe-layer-ids-worker-reset
    tests/test-moe-layer-ids-worker-reset.cpp
)
target_include_directories(test-moe-layer-ids-worker-reset PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(test-moe-layer-ids-worker-reset PRIVATE Threads::Threads)
add_test(NAME sycl-moe-worker-reset COMMAND test-moe-layer-ids-worker-reset)
set_tests_properties(sycl-moe-worker-reset PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;moe;host-only;tls"
    TIMEOUT 30
)
# Owner-keyed MoE discovery state (llama.cpp-nn6z). Pure host C++: it drives the
# registry against a recording stand-in, so it links no backend library, takes no
# -fsycl options and never enumerates or submits to a device.
add_executable(test-moe-discovery-owner-state
    tests/test-moe-discovery-owner-state.cpp
)
target_include_directories(test-moe-discovery-owner-state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
find_package(Threads REQUIRED)
target_link_libraries(test-moe-discovery-owner-state PRIVATE Threads::Threads)
set_target_properties(test-moe-discovery-owner-state PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-discovery-owner-state COMMAND test-moe-discovery-owner-state)
set_tests_properties(sycl-moe-discovery-owner-state PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;moe;lifecycle;host-only;tsan-capable"
    TIMEOUT 30
)

# Owner-keyed MoE expert-bias and fused-activation state (llama.cpp-nlww). Pure
# host C++ for the same reason as the discovery test above: it drives the real
# state type through the real registry against a stand-in live state, so it
# links no backend library, takes no -fsycl options and never touches a device.
add_executable(test-moe-bias-owner-state
    tests/test-moe-bias-owner-state.cpp
)
target_include_directories(test-moe-bias-owner-state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
find_package(Threads REQUIRED)
target_link_libraries(test-moe-bias-owner-state PRIVATE Threads::Threads)
set_target_properties(test-moe-bias-owner-state PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-bias-owner-state COMMAND test-moe-bias-owner-state)
set_tests_properties(sycl-moe-bias-owner-state PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;moe;lifecycle;host-only;tsan-capable"
    TIMEOUT 30
)

# Exact MoE pointer-table descriptor planning, CONTROL sizing and the strict
# reservation ledger (llama.cpp-dimc). moe-control-plan.cpp is dependency-free
# by design -- it includes no SYCL header and links no backend library -- so
# this target compiles the production source directly and takes no -fsycl.
# That is the same arrangement as test-zone-sizing above, and for the same
# reason: the arithmetic is the whole point and it must be testable without a
# GPU. The capacity snapshots the reservation cases use are built by the test,
# so no arena is created or queried.
add_executable(test-moe-control-plan
    tests/test-moe-control-plan.cpp
    moe-control-plan.cpp
)
target_include_directories(test-moe-control-plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
find_package(Threads REQUIRED)
target_link_libraries(test-moe-control-plan PRIVATE Threads::Threads)
set_target_properties(test-moe-control-plan PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-control-plan COMMAND test-moe-control-plan)
set_tests_properties(sycl-moe-control-plan PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# MoE prefill expert streaming ring sizing (llama.cpp-36j0): the ring's byte
# budget and slot count. Host-only: moe-stream-ring.cpp is compiled with
# GGML_SYCL_MOE_STREAM_RING_SIZING_ONLY, which leaves only the pure functions
# (moe_stream_ring_size and moe_stream_ring_weight_zone_line), so this target
# takes no -fsycl and does not link ggml-sycl (the same TU is also
# globbed into libggml-sycl, where the ring class is compiled too).
add_executable(test-moe-stream-ring-sizing
    tests/test-moe-stream-ring-sizing.cpp
    moe-stream-ring.cpp
)
target_include_directories(test-moe-stream-ring-sizing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(test-moe-stream-ring-sizing PRIVATE GGML_SYCL_MOE_STREAM_RING_SIZING_ONLY=1)
set_target_properties(test-moe-stream-ring-sizing PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-stream-ring-sizing COMMAND test-moe-stream-ring-sizing)
set_tests_properties(sycl-moe-stream-ring-sizing PROPERTIES
    LABELS "sycl;moe;ring;hostonly"
    TIMEOUT 60
)
# Positive control for the short reserve's WEIGHT zone census: the same test with the tag ranking inverted, smallest
# first. It passes only when the test prints the ranking case's FAIL line, which the unmutated ranking never prints.
add_executable(test-moe-stream-ring-sizing-mutant-smallest-first
    tests/test-moe-stream-ring-sizing.cpp
    moe-stream-ring.cpp
)
target_include_directories(test-moe-stream-ring-sizing-mutant-smallest-first PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(test-moe-stream-ring-sizing-mutant-smallest-first PRIVATE
    GGML_SYCL_MOE_STREAM_RING_SIZING_ONLY=1
    GGML_SYCL_ZONE_TAG_CENSUS_MUTANT_SMALLEST_FIRST=1
)
set_target_properties(test-moe-stream-ring-sizing-mutant-smallest-first PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-stream-ring-sizing-mutant-smallest-first
    COMMAND test-moe-stream-ring-sizing-mutant-smallest-first)
set_tests_properties(sycl-moe-stream-ring-sizing-mutant-smallest-first PROPERTIES
    LABELS "sycl;moe;ring;hostonly;mutant"
    TIMEOUT 60
    PASS_REGULAR_EXPRESSION "FAIL: census ranks largest bytes first, then more allocations, then the tag:"
)

add_executable(test-moe-mmid-workspace-plan
    tests/test-moe-mmid-workspace-plan.cpp
    moe-mmid-workspace.cpp
)
target_include_directories(test-moe-mmid-workspace-plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(test-moe-mmid-workspace-plan PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
target_link_libraries(test-moe-mmid-workspace-plan PRIVATE Threads::Threads)
set_target_properties(test-moe-mmid-workspace-plan PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-mmid-workspace-plan COMMAND test-moe-mmid-workspace-plan)
set_tests_properties(sycl-moe-mmid-workspace-plan PROPERTIES
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# Planner-owned PP MoE oneDNN scratch admission (llama.cpp-ijla).
# moe-scratch-admission.cpp is dependency-free by design -- it includes no SYCL
# header and links no backend library -- so this target compiles the production
# source directly and takes no -fsycl, exactly like test-moe-control-plan above.
# The policy is the whole point and it must be provable without a GPU.
add_executable(test-moe-scratch-admission
    tests/test-moe-scratch-admission.cpp
    moe-scratch-admission.cpp
)
target_include_directories(test-moe-scratch-admission PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-moe-scratch-admission PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-scratch-admission COMMAND test-moe-scratch-admission)
set_tests_properties(sycl-moe-scratch-admission PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# The packed layout of the batched MoE prompt executor's scratch. moe-pp-pack.hpp is header-only and includes no SYCL
# header, so this target takes no -fsycl and links no backend library.
add_executable(test-moe-pp-pack
    tests/test-moe-pp-pack.cpp
)
target_include_directories(test-moe-pp-pack PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-moe-pp-pack PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-pp-pack COMMAND test-moe-pp-pack)
set_tests_properties(sycl-moe-pp-pack PROPERTIES
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# The layout of the BF16 grouped prompt arm of MUL_MAT_ID (Inkling 2 Mini plan Task 24): which experts a node routes
# rows to, each routed row's packed row, and the GEMM widths the oneDNN primitive cache is keyed on.
# moe-bf16-grouped-plan.hpp is header-only and includes no SYCL header; moe-scratch-admission.cpp supplies the ring's
# planned rows the test checks the layout against. No -fsycl, no backend library.
add_executable(test-moe-bf16-grouped-plan
    tests/test-moe-bf16-grouped-plan.cpp
    moe-scratch-admission.cpp
)
target_include_directories(test-moe-bf16-grouped-plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-moe-bf16-grouped-plan PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-moe-bf16-grouped-plan COMMAND test-moe-bf16-grouped-plan)
set_tests_properties(sycl-moe-bf16-grouped-plan PROPERTIES
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# Runtime admission of the PP MoE oneDNN scratch ring (llama.cpp-u1bb): which
# slots go to the RUNTIME zone and which to the KV zone's post-KV headroom.
# Same dependency-free unit and registration as test-moe-scratch-admission.
add_executable(test-pp-moe-ring-admission
    tests/test-pp-moe-ring-admission.cpp
    moe-scratch-admission.cpp
)
target_include_directories(test-pp-moe-ring-admission PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-pp-moe-ring-admission PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-pp-moe-ring-admission COMMAND test-pp-moe-ring-admission)
set_tests_properties(sycl-pp-moe-ring-admission PROPERTIES
    LABELS "sycl;moe;host-only;tsan-capable"
    TIMEOUT 30
)

# What a context refusal says when a scheduler compute buffer fits no tier of the card (llama.cpp-mmi1): the request,
# the room per tier, the largest -ub and the GGML_SYCL_VRAM_BUDGET_PCT that frees enough. Header-only, no SYCL.
add_executable(test-compute-refusal-advice
    tests/test-compute-refusal-advice.cpp
)
target_include_directories(test-compute-refusal-advice PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-compute-refusal-advice PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-compute-refusal-advice COMMAND test-compute-refusal-advice)
set_tests_properties(sycl-compute-refusal-advice PROPERTIES
    LABELS "sycl;memory;host-only;tsan-capable"
    TIMEOUT 30
)

# The planned load terms by owner (llama.cpp-ihk6, canonical contract 12.4): each model's compute and state term per
# device keyed by (slot, generation), the merge a device reads, and drops that remove only the owner's own. Header-only,
# no SYCL: the header takes GGML_SYCL_MAX_DEVICES from ggml-sycl.h, hence the public include directory. Deliberately no
# ONEAPI_DEVICE_SELECTOR: it never enumerates or submits to a device.
add_executable(test-planned-load-terms
    tests/test-planned-load-terms.cpp
)
target_include_directories(test-planned-load-terms PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
set_target_properties(test-planned-load-terms PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-planned-load-terms COMMAND test-planned-load-terms)
set_tests_properties(sycl-planned-load-terms PROPERTIES
    LABELS "sycl;memory;host-only;tsan-capable"
    TIMEOUT 30
)

# Ordered address-range index behind the runtime allocation registry's containment lookup (llama.cpp-ii25): innermost
# containing range, bounds, nesting, erase/rekey, a brute-force oracle over random ranges, and a 100k-row microbench
# against the linear scan it replaces. Header-only, no SYCL.
add_executable(test-address-range-index
    tests/test-address-range-index.cpp
)
target_include_directories(test-address-range-index PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-address-range-index PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-address-range-index COMMAND test-address-range-index)
set_tests_properties(sycl-address-range-index PROPERTIES
    LABELS "sycl;memory;host-only;tsan-capable"
    TIMEOUT 120
)

# Dense two-card split decode policies (llama.cpp-m1or): which simple-consumer
# sources the route must stage, and which gate stopped the block executor. Both
# headers are dependency-free, so this target takes no -fsycl and links nothing.
add_executable(test-sycl-split-exec-policy
    tests/test-sycl-split-exec-policy.cpp
)
target_include_directories(test-sycl-split-exec-policy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-sycl-split-exec-policy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-split-exec-policy COMMAND test-sycl-split-exec-policy)
set_tests_properties(sycl-split-exec-policy PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never touches a device.
    LABELS "sycl;host-only;tsan-capable"
    TIMEOUT 30
)

# Dense-split layer-block executor planning (llama.cpp-tf8m): node devices,
# ranges, boundary copies and arena layout. The header is dependency-free, so
# this target takes no -fsycl and links nothing; kv-runtime-demotion.cpp is
# SYCL-free too and supplies the block KV owner the precheck gates on.
add_executable(test-sycl-dense-block-exec
    tests/test-sycl-dense-block-exec.cpp
    kv-runtime-demotion.cpp
)
target_include_directories(test-sycl-dense-block-exec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-sycl-dense-block-exec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-dense-block-exec COMMAND test-sycl-dense-block-exec)
set_tests_properties(sycl-dense-block-exec PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never touches a device.
    LABELS "sycl;host-only;tsan-capable"
    TIMEOUT 30
)

# Legacy device-pool release rule (VRAM arena off): a block freed while a
# command graph is recording is parked with the graph, never put back on the
# free list. The header is dependency-free, so this target takes no -fsycl and
# links nothing.
add_executable(test-sycl-pool-legacy-release
    tests/test-sycl-pool-legacy-release.cpp
)
target_include_directories(test-sycl-pool-legacy-release PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-sycl-pool-legacy-release PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-pool-legacy-release COMMAND test-sycl-pool-legacy-release)
set_tests_properties(sycl-pool-legacy-release PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never touches a device.
    LABELS "sycl;host-only;tsan-capable"
    TIMEOUT 30
)

# Command-graph recorder scope (llama.cpp-5udh): the order in which recording
# state is turned on and put back. The header is dependency-free, so this
# target takes no -fsycl and links nothing.
add_executable(test-sycl-graph-recorder-scope
    tests/test-sycl-graph-recorder-scope.cpp
)
target_include_directories(test-sycl-graph-recorder-scope PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-sycl-graph-recorder-scope PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-graph-recorder-scope COMMAND test-sycl-graph-recorder-scope)
set_tests_properties(sycl-graph-recorder-scope PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never touches a device.
    LABELS "sycl;host-only;tsan-capable"
    TIMEOUT 30
)

# What a graph prestage does with one source tensor: the class rule, and the view-root walk that decides whether a
# host-resident tensor is an op output (a CPU-produced activation the prestage stages as an INPUT). The header reads
# only ggml.h's types and fields, so this target takes no -fsycl and links nothing.
add_executable(test-sycl-prestage-class
    tests/test-sycl-prestage-class.cpp
)
target_include_directories(test-sycl-prestage-class PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
set_target_properties(test-sycl-prestage-class PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-prestage-class COMMAND test-sycl-prestage-class)
set_tests_properties(sycl-prestage-class PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never touches a device.
    LABELS "sycl;host-only;tsan-capable"
    TIMEOUT 30
)

# test-sycl-pp-moe-scratch-lifecycle was DELETED by llama.cpp-u2mz. It was
# described as "the only executable proof of the claim/release protocol", but it
# included ZERO project headers and its target had one source plus
# Threads::Threads -- slot_backing, local_slot_state and model were all defined
# in an anonymous namespace inside the test. Nothing it could observe was a
# property of ggml/src/ggml-sycl/; test_arena_reset_destroy_generation_bump()
# was literally `uint64_t g = 7; const uint64_t stale = g; g++;
# require(stale != g, ...)`, i.e. an assertion that ++ increments.
#
# The real claim/release protocol is still gated, by the SOURCE-CONTRACT test
# sycl-pp-moe-scratch-source registered above, whose checks read
# unified-cache.hpp/.cpp and ggml-sycl.cpp directly. The six checks in that
# script that only asserted this deleted file contained certain case names were
# removed with it.

# Keep the allocation-free admitted-adapter regression separate from the
# production-route test below. It links the ordinary, seam-free backend.
if (BUILD_TESTING AND NOT GGML_BACKEND_DL)
    add_executable(test-sycl-q1-nvfp4-adapter-device
        tests/test-q1-nvfp4-adapter-device.cpp)
    target_include_directories(test-sycl-q1-nvfp4-adapter-device PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_compile_options(test-sycl-q1-nvfp4-adapter-device PRIVATE "-fsycl" "-Wno-narrowing")
    target_link_options(test-sycl-q1-nvfp4-adapter-device PRIVATE "-fsycl")
    target_link_libraries(test-sycl-q1-nvfp4-adapter-device PRIVATE ggml-base ggml-sycl ggml-cpu)
    if (TARGET IntelSYCL::SYCL_CXX)
        target_link_libraries(test-sycl-q1-nvfp4-adapter-device PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-sycl-q1-nvfp4-adapter-device PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-q1-nvfp4-adapter-device COMMAND test-sycl-q1-nvfp4-adapter-device)
    set_tests_properties(sycl-q1-nvfp4-adapter-device PROPERTIES
        LABELS "sycl;moe;mmvq;adapter;device;B70;B50"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        # Cold-JIT run measured 171s under ambient load 2026-08-14; internal
        # watchdog unchanged.  At the old 120 this reported Timeout on a run
        # that goes on to PASS, which reads as a converter defect.
        TIMEOUT 360)
endif()

# MMVQ sub-group-per-row launch geometry (llama.cpp-99ke).
# mmvq-launch-geometry.hpp is dependency-free by design -- it includes no SYCL
# header and links no backend library -- so this target compiles the production
# header directly and takes no -fsycl, exactly like test-moe-scratch-admission
# above. The eleven launch sites used to require nrows % 16 == 0 and threw
# "Non-uniform work-groups are not supported by the target device" on any row
# slice that was not, so the padding has to be provable without a GPU: the
# shapes that reproduce it (nrows=1) are the ones no device would accept.
add_executable(test-mmvq-launch-geometry
    tests/test-mmvq-launch-geometry.cpp
)
target_include_directories(test-mmvq-launch-geometry PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(test-mmvq-launch-geometry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-mmvq-launch-geometry COMMAND test-mmvq-launch-geometry)
set_tests_properties(sycl-mmvq-launch-geometry PROPERTIES
    # Deliberately no ONEAPI_DEVICE_SELECTOR: this fixture never enumerates or
    # submits to a device. Labels also avoid the throttled sweep's cache denylist.
    LABELS "sycl;mmvq;host-only;tsan-capable"
    TIMEOUT 30
)

# Q4_0 coalesced DMMV addressing + oracle contract (llama.cpp-szv8).
# Also host-only -- no -fsycl, no device -- but unlike the geometry fixture above
# it links ggml-base, because the properties it pins are numerical and have to be
# scored against ggml's own quantizers and fp16 conversion rather than a
# transcription of them. It still enumerates no device and loads no model.
add_executable(test-dmmv-coalesced-q4-0-oracle
    tests/test-dmmv-coalesced-q4-0-oracle.cpp
)
target_include_directories(test-dmmv-coalesced-q4-0-oracle PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)
target_link_libraries(test-dmmv-coalesced-q4-0-oracle PRIVATE ggml-base)
set_target_properties(test-dmmv-coalesced-q4-0-oracle PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-dmmv-coalesced-q4-0-oracle COMMAND test-dmmv-coalesced-q4-0-oracle)
set_tests_properties(sycl-dmmv-coalesced-q4-0-oracle PROPERTIES
    LABELS "sycl;dmmv;host-only;tsan-capable"
    TIMEOUT 60
)

# AST/control-flow contract plus executable mutation matrix. tree-sitter parses
# active C++ nodes, so comments and literals cannot spoof reset/TLS/order checks.
# Python is test-only: its absence must not break a clean SYCL configuration.
find_package(Python3 QUIET COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    add_test(NAME sycl-moe-reset-source-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-moe-layer-ids-source-contract.py
            --source ${CMAKE_CURRENT_SOURCE_DIR}/ggml-sycl.cpp
            --header ${CMAKE_CURRENT_SOURCE_DIR}/moe-layer-ids-cache.hpp
            --mutation-matrix
    )
    set_tests_properties(sycl-moe-reset-source-contract PROPERTIES
        LABELS "sycl;moe;host-only;ast;mutation;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )

    # Structural half of llama.cpp-x3ou, covering what the behavioural gate
    # above cannot observe: the per-owner teardown erase, its unconditional
    # placement, the fail-closed empty-key branch, and the expert-split
    # removal. Checks walk identifier nodes, so the fix's own tombstone
    # comments cannot trip the checks that forbid those names -- a positive
    # mutation asserts exactly that.
    add_test(NAME canonical-checksum-source-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-canonical-checksum-source-contract.py
            --source ${CMAKE_CURRENT_SOURCE_DIR}/ggml-sycl.cpp
            --header ${CMAKE_CURRENT_SOURCE_DIR}/../../include/ggml-sycl.h
            --mutation-matrix
    )
    set_tests_properties(canonical-checksum-source-contract PROPERTIES
        LABELS "sycl;diagnostic;host-only;ast;mutation;python"
        SKIP_RETURN_CODE 77
        TIMEOUT 120
    )
else()
    message(STATUS "ggml-sycl: Python3 not found; AST reset contract test is not registered")
endif()

# Cross-model survival gate for layer_stream_manager (llama.cpp-vbeb, k7b0
# child). Drives the real manager and the real lifecycle Registry through two
# sequential load transactions and asserts the second model inherits nothing
# from the first. Loads no model, creates no queue, performs no GPU work -- the
# one seam is test_install_loaded_buffers(), which installs the bookkeeping a
# successful allocate_buffers() would leave behind.
#
# NAME: "sycl-layer-stream-owner-lifecycle" is checked against the exclusions in
# force, because ctest -R/-E take UNANCHORED regexes. CLAUDE.md's throttled
# sweep excludes labels matching residency|mem-handle|cache and the name
# test-backend-ops; .github/workflows/* exclude "test-llama-archs", "tokenizer"
# and "test-backend-ops". This name and these labels hit none of them.
if (NOT GGML_BACKEND_DL)
add_executable(test-layer-stream-owner-lifecycle
    tests/test-layer-stream-owner-lifecycle.cpp
)
target_include_directories(test-layer-stream-owner-lifecycle PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${SYCL_INCLUDE_DIR}
)
target_compile_options(test-layer-stream-owner-lifecycle PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_link_options(test-layer-stream-owner-lifecycle PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
target_compile_definitions(test-layer-stream-owner-lifecycle PRIVATE
    GGML_SYCL_WARP_SIZE=32
    GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    GGML_SYCL_PRIVATE_TESTING=1
)
target_link_libraries(test-layer-stream-owner-lifecycle PRIVATE ggml-sycl-private-fixtures)
set_target_properties(test-layer-stream-owner-lifecycle PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-layer-stream-owner-lifecycle COMMAND test-layer-stream-owner-lifecycle)
# The two gates the ticket pre-registered, addressable on their own so a
# mutation can be scored against the case it is supposed to fire.
add_test(NAME sycl-layer-stream-nonstreaming-successor
    COMMAND test-layer-stream-owner-lifecycle --case 1)
add_test(NAME sycl-layer-stream-reshaped-successor
    COMMAND test-layer-stream-owner-lifecycle --case 2)
# The teardown path (llama.cpp-y36c's call site): retiring a model that has
# already been displaced must release nothing.
add_test(NAME sycl-layer-stream-teardown-owner
    COMMAND test-layer-stream-owner-lifecycle --case 7)
set_tests_properties(
    sycl-layer-stream-owner-lifecycle
    sycl-layer-stream-nonstreaming-successor
    sycl-layer-stream-reshaped-successor
    sycl-layer-stream-teardown-owner
    PROPERTIES
    LABELS "sycl;lifecycle;cross-model;host-only"
    # The selector is pinned even though this test never reaches a device: the
    # binary links libggml-sycl, and an unpinned process that enumerates the
    # iGPU is the documented path to a 127 GB Shmem spike (llama.cpp-403s).
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
endif()

# Structural half of the layer-stream ownership gate (llama.cpp-vbeb). The
# executable above proves the behaviour; this proves the shape the k7b0 house
# standard requires -- one owner function rather than N scattered clears -- and
# covers the part of the release that needs a device (the mem_handle drop and
# the drain that must precede it), which a host-only binary cannot reach.
# --self-test is not optional: four of these checks are absence-based and pass
# vacuously on any tree written after the fix, so without a poisoned control
# their green is not evidence.
if (Python3_Interpreter_FOUND)
    add_test(NAME sycl-layer-stream-owner-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-layer-stream-owner-contract.py
            --self-test)
    set_tests_properties(sycl-layer-stream-owner-contract PROPERTIES
        LABELS "sycl;lifecycle;cross-model;host-only;source-contract;python"
        TIMEOUT 120
    )
else()
    message(STATUS "ggml-sycl: Python3 not found; layer-stream ownership contract test is not registered")
endif()

# MoE MMID workspace deferral contract (llama.cpp-7lvk). The behavioural arms
# need a GPU and a loaded MoE model; the properties it pins do not, and they are
# the ones a future edit is most likely to undo silently. --self-test poisons
# each assertion and requires it to go red, so the gate cannot pass vacuously on
# a tree that already carries the fix.
if (Python3_Interpreter_FOUND)
    add_test(NAME sycl-mmid-deferral-contract
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-mmid-deferral-contract.py
            --self-test)
    set_tests_properties(sycl-mmid-deferral-contract PROPERTIES
        LABELS "sycl;moe;lifecycle;host-only;source-contract;python"
        TIMEOUT 120
    )
else()
    message(STATUS "ggml-sycl: Python3 not found; MMID deferral contract test is not registered")
endif()

# The closed production-route seam is never compiled into ordinary ggml-sycl,
# including BUILD_TESTING=ON builds. Clone its finalized private build settings
# onto an object-library backend, then expose that implementation and its exact
# usage requirements through one reusable carrier. Consumers must not link the
# ordinary ggml-sycl target (including transitively through ggml) beside it.
if (BUILD_TESTING AND NOT GGML_BACKEND_DL)
    get_target_property(_q1_backend_sources ggml-sycl SOURCES)
    add_library(ggml-sycl-q1-route-test-objects OBJECT ${_q1_backend_sources})
    foreach(_property IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_OPTIONS LINK_LIBRARIES)
        get_target_property(_value ggml-sycl ${_property})
        if (_value AND NOT _value STREQUAL "_value-NOTFOUND")
            set_property(TARGET ggml-sycl-q1-route-test-objects PROPERTY ${_property} "${_value}")
        endif()
    endforeach()
    target_compile_definitions(ggml-sycl-q1-route-test-objects PRIVATE
        GGML_SYCL_Q1_NVFP4_ROUTE_TESTING=1
        GGML_SYCL_PRIVATE_TESTING=1
        GGML_SYCL_RETAINED_PUBLICATION_TESTING=1)

    add_library(ggml-sycl-private-fixtures INTERFACE)
    target_link_libraries(ggml-sycl-private-fixtures INTERFACE
        $<TARGET_OBJECTS:ggml-sycl-q1-route-test-objects>
        # This private registry is a static ggml-base/CPU closure.  Linking the
        # ordinary libggml artifact here would follow its DT_NEEDED edge to the
        # ordinary libggml-sycl and duplicate every backend global at teardown.
        ggml-private-test-registry)
    foreach(_property IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_OPTIONS LINK_LIBRARIES)
        get_target_property(_value ggml-sycl-q1-route-test-objects ${_property})
        if (_value AND NOT _value STREQUAL "_value-NOTFOUND")
            if (_property STREQUAL "INCLUDE_DIRECTORIES")
                target_include_directories(ggml-sycl-private-fixtures INTERFACE ${_value})
            elseif (_property STREQUAL "COMPILE_DEFINITIONS")
                target_compile_definitions(ggml-sycl-private-fixtures INTERFACE ${_value})
            elseif (_property STREQUAL "COMPILE_OPTIONS")
                target_compile_options(ggml-sycl-private-fixtures INTERFACE ${_value})
            elseif (_property STREQUAL "LINK_OPTIONS")
                target_link_options(ggml-sycl-private-fixtures INTERFACE ${_value})
            elseif (_property STREQUAL "LINK_LIBRARIES")
                target_link_libraries(ggml-sycl-private-fixtures INTERFACE ${_value})
            endif()
        endif()
    endforeach()
    target_include_directories(ggml-sycl-private-fixtures INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR})
    target_compile_definitions(ggml-sycl-private-fixtures INTERFACE
        GGML_SYCL_Q1_NVFP4_ROUTE_TESTING=1
        GGML_SYCL_PRIVATE_TESTING=1)

    add_executable(test-sycl-q1-nvfp4-admitted-device
        tests/test-q1-nvfp4-admitted-device.cpp)
    target_include_directories(test-sycl-q1-nvfp4-admitted-device PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-q1-nvfp4-admitted-device PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-q1-nvfp4-admitted-device PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-q1-nvfp4-admitted-device COMMAND test-sycl-q1-nvfp4-admitted-device)
    set_tests_properties(sycl-q1-nvfp4-admitted-device PROPERTIES
        LABELS "sycl;moe;mmvq;production-route;device;B70;B50"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        # Cold B70 AOT/submit can exceed the backend's 30 s default watchdog.
        # Keep the inner watchdog 10 s below CTest's hard bound so a real hang
        # is still diagnosed by the backend before CTest terminates the process.
        # Pinned to the B70 (level_zero:1 selects the B50 for a second run): the
        # route covers primary residency only, and an unpinned run also
        # enumerates the iGPU. A two-card run of the binary must SKIP (77) with
        # the reason or pass, never abort (llama.cpp-n8da).
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;GGML_SYCL_OP_TIMEOUT_MS=110000"
        TIMEOUT 120)

    # A marked check batch of 1 to 4 tokens through the decode routes: experts split between the card and the host by
    # the device expert group cap (hybrid route), or all on the card (direct route). Each loads a planned model onto
    # the card, so it carries "cache" and runs by name or in the serial cache pass. --plant-wrong-row-order is the
    # negative control of both, run by hand.
    add_executable(test-moe-check-batch-device
        tests/test-moe-check-batch-device.cpp)
    target_include_directories(test-moe-check-batch-device PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-moe-check-batch-device PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-moe-check-batch-device PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-moe-check-batch-device COMMAND test-moe-check-batch-device)
    add_test(NAME sycl-moe-check-batch-device-all-on-card COMMAND test-moe-check-batch-device --all-on-card)
    set_tests_properties(sycl-moe-check-batch-device PROPERTIES
        LABELS "sycl;moe;device;cache;production-route"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;GGML_SYCL_OP_TIMEOUT_MS=110000"
        TIMEOUT 180)
    set_tests_properties(sycl-moe-check-batch-device-all-on-card PROPERTIES
        LABELS "sycl;moe;device;cache;production-route"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;GGML_SYCL_OP_TIMEOUT_MS=110000"
        TIMEOUT 180)

    # llama.cpp-moua L4 step 3c: a context's held host-tier reservation and the claim scope, through the public
    # entry points on a real backend.  Megabyte-scale allocations only.
    add_executable(test-sycl-host-tenant-claim
        tests/test-host-tenant-claim.cpp)
    target_include_directories(test-sycl-host-tenant-claim PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    target_link_libraries(test-sycl-host-tenant-claim PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-host-tenant-claim PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-host-tenant-claim COMMAND test-sycl-host-tenant-claim)
    set_tests_properties(sycl-host-tenant-claim PROPERTIES
        LABELS "sycl;tenant;device;B70;B50"
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 120
        # Pinned to the B70 (level_zero:1 selects the B50 for a second run); see the lifecycle wrapper's note.
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")

    add_executable(test-sycl-intrusive-allocation-owner
        tests/test-intrusive-allocation-owner.cpp)
    target_link_libraries(test-sycl-intrusive-allocation-owner PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-intrusive-allocation-owner PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-intrusive-allocation-owner COMMAND test-sycl-intrusive-allocation-owner)
    set_tests_properties(sycl-intrusive-allocation-owner PROPERTIES
        LABELS "sycl;allocator;owner;host;tsan-capable"
        TIMEOUT 30)

    # The FILE_MAPPED tier through the real front door (llama.cpp-5efe C2). A file mapping needs no device, but the
    # test constructs the unified cache and allocates through it, so its labels are the intrusive-owner test's plus
    # cache and gpu-serial, and it is registered like every test that constructs the cache: serial, selector pinned.
    # POSIX-only (it reads /proc/self/maps and counts fds), so Linux-only; its name is its binary's (C2 review m2).
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-sycl-file-mapped-tier
            tests/test-file-mapped-tier.cpp)
        target_link_libraries(test-sycl-file-mapped-tier PRIVATE
            ggml-sycl-private-fixtures Threads::Threads)
        set_target_properties(test-sycl-file-mapped-tier PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME test-sycl-file-mapped-tier COMMAND test-sycl-file-mapped-tier)
        set_tests_properties(test-sycl-file-mapped-tier PROPERTIES
            # cache and gpu-serial: it constructs the unified cache, so the full sweep's label filter leaves it out
            # and it runs alone, on the discrete cards
            LABELS "sycl;allocator;owner;host;cache;gpu-serial"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT 30)

        # The HOST_CPU tier through the same front door (llama.cpp-th32 T1b): a locked anonymous mapping, one registry
        # record, one munmap. Needs no device and is registered like the file-mapped tier; SKIP_RETURN_CODE 77 is
        # also its refusal to pass when RLIMIT_MEMLOCK is below the request.
        add_executable(test-sycl-host-cpu-tier
            tests/test-host-cpu-tier.cpp)
        target_link_libraries(test-sycl-host-cpu-tier PRIVATE
            ggml-sycl-private-fixtures Threads::Threads)
        set_target_properties(test-sycl-host-cpu-tier PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME test-sycl-host-cpu-tier COMMAND test-sycl-host-cpu-tier)
        set_tests_properties(test-sycl-host-cpu-tier PROPERTIES
            # cache and gpu-serial: it constructs the unified cache, so the full sweep's label filter leaves it out
            # and it runs alone, on the discrete cards
            LABELS "sycl;allocator;owner;host;cache;gpu-serial"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT 30)
        # The same binary's SYCL_KV_Host arms alone (Inkling Task 31a): the backend's own intent and request, served
        # by the owner entry on the HOST_CPU tier. They read the registry and the ledger, never the shutdown census,
        # so no device is opened (strace: no /dev/dri open) and the run is hostonly. The selector is pinned anyway, so
        # an arm that ever reached a device would stay off the iGPU.
        add_test(NAME test-sycl-host-cpu-tier-kv-host-buft COMMAND test-sycl-host-cpu-tier --kv-host-buft)
        set_tests_properties(test-sycl-host-cpu-tier-kv-host-buft PROPERTIES
            LABELS "sycl;allocator;owner;host;hostonly"
            ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            SKIP_RETURN_CODE 77
            TIMEOUT 30)
    endif()

    # Raw USM handed back to the driver leaves the allocation registry with it (llama.cpp-otcb). The real free
    # functions run on opencl:cpu, so no GPU, model or unified cache is touched; pinned there so an unpinned ctest
    # never enumerates the iGPU. SKIP_RETURN_CODE 77 is a host without that device.
    add_executable(test-sycl-raw-free-unregisters
        tests/test-raw-free-unregisters.cpp)
    target_link_libraries(test-sycl-raw-free-unregisters PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-raw-free-unregisters PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-raw-free-unregisters COMMAND test-sycl-raw-free-unregisters)
    set_tests_properties(test-sycl-raw-free-unregisters PROPERTIES
        LABELS "sycl;allocator;owner;host;hostonly"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:cpu;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        SKIP_RETURN_CODE 77
        TIMEOUT 60)

    # The host WEIGHT zone is exact bytes plus named terms. Arm 1 sizes a synthetic Q2_K-shaped inventory through the
    # real planner under a mocked device table; arm 2, the census, constructs the unified cache and allocates through
    # it, so the binary is registered like the tier tests above: cache and gpu-serial, serial, selector pinned, and a
    # host without a device skips (77) after arm 1 has run.
    add_executable(test-sycl-host-weight-zone-terms
        tests/test-sycl-host-weight-zone-terms.cpp)
    target_link_libraries(test-sycl-host-weight-zone-terms PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-host-weight-zone-terms PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-host-weight-zone-terms COMMAND test-sycl-host-weight-zone-terms)
    set_tests_properties(test-sycl-host-weight-zone-terms PROPERTIES
        LABELS "sycl;allocator;owner;host;cache;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 60)

    # Host-resident weights are one published fact (design 5efe section 4.4): the real planner over the Qwen-shaped
    # inventory under the fact true, false and locked, single- and two-device, under a mocked device table. It touches
    # no device, but it links the backend's private fixtures and runs the planner on a model-sized inventory, so the
    # rule for that registers it with the cache tests: gpu-serial, serial, selector pinned, 77 as the skip code.
    # Lead-run.
    add_executable(test-sycl-host-backing-plan
        tests/test-sycl-host-backing-plan.cpp)
    target_link_libraries(test-sycl-host-backing-plan PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-host-backing-plan PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-host-backing-plan COMMAND test-sycl-host-backing-plan)
    set_tests_properties(test-sycl-host-backing-plan PROPERTIES
        LABELS "sycl;host;gpu-serial;cache;mem-handle"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 600)

    # The runtime allocation registry's containment lookup follows its range index (llama.cpp-ii25): bounds, nested
    # chunk/suballocation precedence, every registry mutation, and a brute-force oracle. Rows are published through the
    # host-only test seams; nothing is allocated and no device is touched.
    add_executable(test-sycl-runtime-registry-containment
        tests/test-runtime-registry-containment.cpp)
    target_link_libraries(test-sycl-runtime-registry-containment PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-runtime-registry-containment PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-runtime-registry-containment COMMAND test-sycl-runtime-registry-containment)
    set_tests_properties(sycl-runtime-registry-containment PROPERTIES
        LABELS "sycl;allocator;registry;host;tsan-capable"
        TIMEOUT 60)

    # Forced-failure coverage for the transactional staging-replacement region
    # (4f01993c9).  Most scenarios need no device; the last two repeat the
    # rollback against a live queue, so the binary returns 77 when there is none.
    #
    # LABELS deliberately carry none of "residency"/"mem-handle"/"cache": rule 2
    # above reserves those for the GPU-allocating OOM-hazard family, and this
    # fixture allocates nothing on device -- its escrow owners are synthetic
    # controls with an injected release backend.  Carrying "cache" here would
    # filter it out of the only sweep that would run it.
    add_executable(test-sycl-staging-replacement-failpoints
        tests/test-staging-replacement-failpoints.cpp)
    target_link_libraries(test-sycl-staging-replacement-failpoints PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-staging-replacement-failpoints PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-staging-replacement-failpoints
        COMMAND test-sycl-staging-replacement-failpoints)
    set_tests_properties(sycl-staging-replacement-failpoints PROPERTIES
        LABELS "sycl;staging;failpoint;owner;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        TIMEOUT 120
        # Exits 77 when no SYCL device is available; without SKIP_RETURN_CODE
        # ctest renders that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77)

    # BUILD_TESTING must not alter the ordinary backend DSO.  Both directions are
    # checked in one place on purpose: the negative alone would pass forever if
    # the seams were renamed away from "failpoint", so the same pattern must also
    # be shown to match in the fixture that does compile them.
    if (CMAKE_NM AND Python3_Interpreter_FOUND)
        add_test(NAME sycl-staging-failpoint-no-export
            COMMAND ${Python3_EXECUTABLE} -c [=[
import subprocess
import sys
nm, dso, fixture = sys.argv[1], sys.argv[2], sys.argv[3]
exported = subprocess.check_output([nm, "-D", "--defined-only", dso], text=True)
leaked = [l for l in exported.splitlines() if "failpoint" in l.lower()]
if leaked:
    raise SystemExit("staging failpoint seams escaped into the ordinary ggml-sycl DSO:\n" + "\n".join(leaked))
# Positive control: the pattern must be capable of matching something, or the
# check above is a probe that can only ever return clean.
compiled = subprocess.check_output([nm, "--defined-only", fixture], text=True)
if not [l for l in compiled.splitlines() if "failpoint" in l.lower()]:
    raise SystemExit("no failpoint symbol found in the private fixture: the export probe is vacuous")
]=] ${CMAKE_NM} $<TARGET_FILE:ggml-sycl> $<TARGET_FILE:test-sycl-staging-replacement-failpoints>)
        set_tests_properties(sycl-staging-failpoint-no-export PROPERTIES
            LABELS "sycl;host;source-contract;exports;python")
    endif()

    # Adversarial cache-backing provenance (llama.cpp-fhqe).  CACHE_BACKING is
    # the ownership class shutdown exempts from destructive-teardown refusal, so
    # every route to it that is not one of the two private mints is a forgery.
    #
    # LABELS deliberately carry NO "cache"/"mem-handle"/"residency", same as the
    # failpoint fixture above and for the same reason: rule 2 reserves those for
    # the GPU-allocating OOM-hazard family, whose defining property is loading a
    # model onto a device.  This fixture loads none -- two of its cases are pure
    # host seams, and the device pair take 4 KiB of host-pinned USM plus one
    # bounded pinned chunk.  Carrying "cache" would filter it out of the only
    # sweep that would ever run it, and a permanent regression gate nothing runs
    # is decoration.  RUN_SERIAL still holds because the last case drives
    # shutdown_unified_cache(), which is process-global.
    add_executable(test-sycl-cache-backing-provenance
        tests/test-cache-backing-provenance.cpp)
    target_link_libraries(test-sycl-cache-backing-provenance PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-cache-backing-provenance PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-cache-backing-provenance
        COMMAND test-sycl-cache-backing-provenance)
    set_tests_properties(sycl-cache-backing-provenance PROPERTIES
        LABELS "sycl;provenance;owner;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        TIMEOUT 120
        # The two host-only cases run first and unconditionally; 77 reports that
        # the two device cases did not.  Without SKIP_RETURN_CODE ctest renders
        # that as FAILED rather than Skipped (llama.cpp-ivin).
        SKIP_RETURN_CODE 77)

    # llama.cpp-kpjw: the hold-fit ledger (unified_cache_hold_free_before and the state around it) against real
    # registry rows.  Host-only seam: the rows are test rows (allocation_registry_test_publish_raw), no device
    # allocation and no model.  Same labels as the provenance fixture for the same reason: none of the OOM-family
    # ones, because it loads nothing.  RUN_SERIAL: the registry and the hold state are process-global.
    add_executable(test-sycl-hold-ledger
        tests/test-hold-ledger.cpp)
    target_link_libraries(test-sycl-hold-ledger PRIVATE
        ggml-sycl-private-fixtures)
    set_target_properties(test-sycl-hold-ledger PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-hold-ledger
        COMMAND test-sycl-hold-ledger)
    set_tests_properties(sycl-hold-ledger PROPERTIES
        LABELS "sycl;memory;planner;tdd"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        TIMEOUT 60)

    # The process-global host ledger (th32 §11 T2), arms (a)-(i): the lock-free charge protocol, the yield and its
    # unregister handshake, the credit and the saturating budget function, plus the plan's commit terms, the zone
    # commit check and the re-record of the terms by the KV refresh and the runtime MMID re-plan, on hand-built plans.
    # Host-only: the arms call the ledger functions, a fake yielder, the budget function, those two pure functions and
    # the two re-plans (the MMID re-plan under a mocked device table), and none constructs a cache or a pool or touches
    # a device, so it carries none of the OOM-family labels. RUN_SERIAL: the ledger is process-global.
    add_executable(test-sycl-host-ledger
        tests/test-sycl-host-ledger.cpp)
    target_link_libraries(test-sycl-host-ledger PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-host-ledger PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-host-ledger COMMAND test-sycl-host-ledger)
    set_tests_properties(test-sycl-host-ledger PROPERTIES
        LABELS "sycl;host"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        TIMEOUT 60)

    # The host ledger's lead-run arms (th32 §11 T2), (j)-(o), with the over-budget and plan-against-committed fixtures:
    # the budget's store order across planner passes and load transactions, the charge and credit at every exit of
    # unified_allocate_owner, the must_host_cpu request rules, the yield's load exclusion and the tier backstop. It
    # initialises the SYCL backends, constructs caches, configures their host zones, and runs the planner and a staged
    # load, so it carries the OOM-family labels, runs alone on the discrete cards, and exits 77 without a SYCL GPU.
    add_executable(test-sycl-host-ledger-device
        tests/test-sycl-host-ledger-device.cpp)
    target_link_libraries(test-sycl-host-ledger-device PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-host-ledger-device PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-host-ledger-device COMMAND test-sycl-host-ledger-device)
    set_tests_properties(test-sycl-host-ledger-device PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 120)

    # The SCRATCH return's three device REDs (docs/design/sycl-mmap-host-tier.md §7 C4): test-sycl-scratch-trial-return,
    # test-sycl-configure-refusal and test-sycl-scratch-owner-end. Each is one executable linked against the private
    # fixtures, never libllama (§M82 case (2)). Their planted faults are runtime seams (scratch-test-mutant.hpp), so one
    # build scores every fault: the base ctest runs every case unmutated, and each `<test>-mutant-<names>` ctest runs
    # `--mutant <names> --cases <cases>` and passes only when its expected failure text appears. They construct caches
    # and pinned pools on a real queue, so they carry the OOM-family labels, run alone on the B50 with 64 MiB chunks
    # (§M88 (2)), load no model, and exit 77 without a SYCL GPU. Lead-run. A mutant registration has no
    # SKIP_RETURN_CODE: a VOID or skipped case exits 77 and prints no failure text, so the registration fails instead
    # of passing as a skip. A mutant is scored killed only by its line.
    #   MUTANTS is a flat list of triples: the mutant names (comma-separated), the cases (comma-separated) and the
    #   expected text. ENV adds variables to the registration's environment. An expected text carries no `;`:
    #   ${ARGN} splits it there and shifts every later triple, so a printed `;` is matched by `.`.
    function(ggml_sycl_scratch_return_test stem)
        cmake_parse_arguments(SRT "" "TIMEOUT" "ENV;MUTANTS" ${ARGN})
        add_executable(${stem} tests/${stem}.cpp)
        target_link_libraries(${stem} PRIVATE ggml-sycl-private-fixtures Threads::Threads)
        set_target_properties(${stem} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        set(_env "ONEAPI_DEVICE_SELECTOR=level_zero:1" "GGML_SYCL_PINNED_CHUNK_MB=64" ${SRT_ENV}
                 "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
        add_test(NAME ${stem} COMMAND ${stem})
        set_tests_properties(${stem} PROPERTIES
            LABELS "sycl;cache;mem-handle;gpu-serial"
            ENVIRONMENT "${_env}"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT ${SRT_TIMEOUT})
        list(LENGTH SRT_MUTANTS _n)
        if (_n GREATER 0)
            math(EXPR _last "${_n} - 1")
            foreach (_i RANGE 0 ${_last} 3)
                math(EXPR _j "${_i} + 1")
                math(EXPR _k "${_i} + 2")
                list(GET SRT_MUTANTS ${_i} _mutants)
                list(GET SRT_MUTANTS ${_j} _cases)
                list(GET SRT_MUTANTS ${_k} _regex)
                string(REPLACE "," "-" _suffix "${_mutants}")
                add_test(NAME ${stem}-mutant-${_suffix} COMMAND ${stem} --mutant ${_mutants} --cases ${_cases})
                set_tests_properties(${stem}-mutant-${_suffix} PROPERTIES
                    LABELS "sycl;cache;mem-handle;gpu-serial;mutant"
                    ENVIRONMENT "${_env}"
                    RUN_SERIAL TRUE
                    TIMEOUT ${SRT_TIMEOUT}
                    PASS_REGULAR_EXPRESSION "${_regex}")
            endforeach()
        endif()
    endfunction()

    ggml_sycl_scratch_return_test(test-sycl-scratch-trial-return TIMEOUT 900 MUTANTS
        return-noop ladder,second-context
            "after the ladder, expected [0-9.]+ MiB \\(winner's need\\)[\r\n]+  the capacity quotes the loser"
        return-releases-live ladder
            "RETURN printed a SCRATCH return refused line for live chunk [0-9]+"
        return-no-withdraw window,ladder
            "capacity [0-9.]+ MiB after RETURN, expected 64\\.0 MiB[\r\n]+  the capacity quotes the loser"
        return-no-file window
            "chunk_count [0-9]+ after the ladder, expected [0-9]+. no SCRATCH released line for chunk [0-9]+"
        double-decrement ladder
            "SCRATCH capacity [0-9.]+ MiB exceeds the pool's allocated\\(\\) [0-9.]+ MiB"
        return-no-immediate empty-return
            "chunk_count [0-9]+ right after RETURN, expected [0-9]+: empty returned chunk [0-9]+ not released"
        footprint-before-free empty-return
            "MiB at the free point, expected [0-9.]+ MiB: footprint decremented before the free"
        release-no-erase empty-return,window
            "marked set holds [0-9]+ entry\\(ies\\) after the release of chunk [0-9]+, expected 0"
        begin-names-any-owner throw-kept
            "the second context's begin printed a SCRATCH return refused line for chunk [0-9]+, another owner"
        rtm-left-in-txn retry-return,retry-keep,trial-retry-return,trial-retry-keep
            "transaction holds [0-9]+ chunk\\(s\\) after RETURN_TO_MARK, expected 0"
        rtm-left-in-txn,withdraw-transition-blind retry-return
            "SCRATCH capacity [0-9.]+ MiB exceeds the pool's allocated\\(\\) [0-9.]+ MiB"
        keep-walks-set retry-keep,trial-retry-keep
            "chunk [0-9]+ not withdrawn after KEEP: KEEP reaches only the transaction's chunks"
        carrier-dtor-noop dropped-carrier
            "after a dropped released_chunk, expected [0-9.]+ MiB: footprint leaked by a dropped carrier"
        moved-from-releases dropped-carrier
            "after release_chunk_backing, expected [0-9.]+ MiB: footprint subtracted twice"
        no-prune strand
            "after the retry completed, expected [0-9.]+ MiB: stranded footprint never reconciled"
        prune-without-query strand
            "at the first reconcile while the allocation is still registered"
        subtract-at-refusal strand
            "after a refused free, expected [0-9.]+ MiB: footprint left while the allocation is still registered"
        dtor-no-report teardown
            "no teardown line for the stranded entry"
        registered-exact-ptr-only registered-exact
            "registered_exact answered true for ptr [^ ]+ with id [0-9]+, the row holds id [0-9]+"
        stranded-reserve-8 nine-strand
            "stranded_ capacity [0-9]+ exhausted at [0-9]+ entries"
        lease-checked-first status-order
            "reason=lease for chunk [0-9]+, which holds a live allocation")

    # The driver forks and execs three children with their own envp (strict, plain, outstanding-carrier); it touches
    # no device itself. GGML_SYCL_HOST_RESERVE_MB bounds the pinned budget, so the plain child's shortfall control,
    # which grows the pool to its budget before the refusal, commits 1 GiB and not the host's memory.
    ggml_sycl_scratch_return_test(test-sycl-configure-refusal TIMEOUT 300 ENV "GGML_SYCL_HOST_RESERVE_MB=1024" MUTANTS
        configure-rebuilds plain
            "rebuilt over withdrawn chunk [0-9]+: capacity [0-9.]+ after, [0-9.]+ before, marked set holds [0-9]+"
        configure-direct-release plain
            "marked set holds [0-9]+ entry\\(ies\\) after the release of chunk [0-9]+, expected 0"
        strict-abort-dropped strict
            "strict child exited [0-9]+, expected SIGABRT"
        abort-non-strict plain
            "plain child died by signal [0-9]+, expected exit 0"
        carrier-assert-removed carrier
            "outstanding-carrier child exited [0-9]+, expected SIGABRT")

    ggml_sycl_scratch_return_test(test-sycl-scratch-owner-end TIMEOUT 600 MUTANTS
        owner-end-removed orphaned
            "FAIL \\[orphaned\\] chunk [0-9]+ not orphaned by the owner's end"
        orphan-free-ignored orphaned
            "FAIL \\[orphaned\\] chunk_count [0-9]+ after the stand-in's free, expected [0-9]+"
        owner-end-no-empty empty-at-free
            "after the context is freed, expected [0-9]+: withdrawn chunk [0-9]+ idle until pool destruction"
        release-no-erase orphaned
            "FAIL \\[orphaned\\] marked set holds [0-9]+ entry\\(ies\\) after the release of chunk [0-9]+, expected 0"
        owner-end-first-only two-empty
            "owner-end freed one of two chunks"
        lease-drop-no-index lease-a
            "after the lease dropped, expected [0-9]+: withdrawn chunk [0-9]+ waits for a begin")

    # The file-mapped tier's device REDs (docs/design/sycl-mmap-host-tier.md §5.3, §7 C4), registered through the
    # same helper: one executable each against the private fixtures, the B50 alone, no model. The meminfo control
    # runs first: it writes its outcome and the boot id beside the binaries, and each of the other five reads it in its
    # driver and exits 77 with one VOID line when the control has not run in this boot or failed
    # (tests/file-mapped-test-common.hpp). DEPENDS orders a sweep that selects them all; it does not make a run of one
    # of them pull the control in.
    # The lead runs this one first, by name. It writes ${CMAKE_BINARY_DIR}/bin/sycl-pinned-meminfo-control.outcome.
    ggml_sycl_scratch_return_test(test-sycl-pinned-meminfo-control TIMEOUT 300)
    ggml_sycl_scratch_return_test(test-sycl-file-mapped-stream-refusal TIMEOUT 120 MUTANTS
        refusal-after-copy-fn with-copy-fn
            "FAIL \\[with-copy-fn\\] stream_dma over a FILE_MAPPED view with a copy_fn was not refused")
    # The file-mapping copy's two exits no other case reaches: the owner hold made a plain struct parks nothing when the
    # publication throws, and a refused stage left unreported reads as a copy.
    ggml_sycl_scratch_return_test(test-sycl-file-mapped-bounce TIMEOUT 120 MUTANTS
        hold-parks-nothing publication-throws
            "FAIL \\[publication-throws\\] the parked-handle count rose by 0 after the publication threw, expected 3"
        refusal-unreported refused
            "FAIL \\[refused\\] mem_copy_from_file_mapping_async did not set \\*refused when its stage was refused")
    ggml_sycl_scratch_return_test(test-sycl-file-mapped-expert-owner TIMEOUT 120)
    ggml_sycl_scratch_return_test(test-sycl-file-mapped-resolve-abort TIMEOUT 120)
    # register_host_expert and register_host_weight refuse a pointer no registry knows (§4.8, §7 C6). It reads no
    # pinned-memory figure, so it does not wait for the meminfo control. The mutant takes the refusal out of all three
    # sites that apply it: register_host_expert, register_host_weight and the direct stage's host fallback.
    set(_unreg_expert "FAIL \\[expert\\] register_host_expert accepted a malloc'ed UNREGISTERED pointer")
    set(_unreg_weight "FAIL \\[weight\\] register_host_weight accepted a malloc'ed UNREGISTERED pointer")
    # With the refusal removed the direct stage's in-place refusal still refuses an UNREGISTERED source, counted as an
    # in-place refusal, so nothing is published in place; the mutant is killed by the unregistered-host refusal that is
    # not counted.
    string(CONCAT _unreg_direct "FAIL \\[direct\\] direct_stage_expert counted 0 unregistered-host "
        "refusal\\(s\\) for the malloc'ed source")
    ggml_sycl_scratch_return_test(test-sycl-unregistered-host-refusal TIMEOUT 120 MUTANTS
        unregistered-host-allowed expert,weight,direct "${_unreg_expert}.*${_unreg_weight}.*${_unreg_direct}")
    # A refusal inside the segmented MoE record (§4.4): five cases on the non-keyed record function. The immediate
    # return must fail both of its cases.
    set(_seg_no_line "no \"recoverable runtime fallback failed\" line after a FAILED return")
    # Every arm's text starts at its case's FAIL prefix, so only that case's c.fail line can match it.
    set(_seg_lease_line "FAIL \\[active-valid\\] lease vectors [0-9]+\\+[0-9]+ non-empty after a FAILED return")
    set(_seg_destroyed "FAIL \\[moe-after\\] executables destroyed")
    ggml_sycl_scratch_return_test(test-sycl-seg-refusal-cleanup TIMEOUT 900 MUTANTS
        seg-immediate-return direct,recording
            "FAIL \\[direct\\] ${_seg_no_line}.*FAIL \\[recording\\] ${_seg_no_line}"
        seg-cleanup-step-removed active-valid
            "${_seg_lease_line}. active_exec_graph live"
        seg-local-unwind moe-after
            "${_seg_destroyed} in the unwind: moe_segments 0 at catch entry, [0-9]+ recorded at the throw"
        seg-destroy-before-waits moe-after
            "${_seg_destroyed} before the waits: moe_segments [0-9]+ at catch entry, 0 at the cleanup step"
        seg-record-guard-removed stale-vectors
            "FAIL \\[stale-vectors\\] no \"record refused\" line while the context holds [0-9]+ segment\\(s\\)")
    set_tests_properties(test-sycl-file-mapped-stream-refusal test-sycl-file-mapped-bounce
        test-sycl-file-mapped-expert-owner test-sycl-file-mapped-resolve-abort test-sycl-seg-refusal-cleanup
        PROPERTIES DEPENDS test-sycl-pinned-meminfo-control)

    # The host-only plan dry run's lead-run arms (th32 §4.2, §11 T11): a caller built against another struct layout is
    # refused, expected_host is the stage's host_planned_bytes (the dry run handed the stage's own MemAvailable sample),
    # every term is printed by name from the plan, a dry run stores no budget, the --mem-available option is the
    # sample's MemAvailable, a load whose plan needs a larger arena zone while an allocation holds the arena is refused,
    # not aborted, a load refused in its early pass keeps the PP MoE ring a context left in the KV zone, a load releases
    # a ring that alone holds the arena and its stage rebuilds the arena once for the zones it was refused, a load whose
    # oneDNN Graph floor alone outgrows an arena one allocation holds keeps the zones and its uncommitted end leaves
    # no zone plan of its own stored (and the reverse order takes the sufficient path), a load that ends refused with no
    # model live leaves nothing sized for it and the next load's start reserves the first load's arena, a load's start
    # runs the release a failed load's end deferred (while an allocation holds the arena it keeps it, with a WARN that
    # names the holders; once nothing holds it, it empties it once and reserves the first arena again), and a late pass
    # refused on its decide step configures no host zone. The planner initialises SYCL and arms (a), (c), (e), (f),
    # (h), (i), (j), (k) and (g) stage loads through real backends that construct caches, (h), (j) and (k) rebuild
    # device 0's arena, (i) grows its ONEDNN zone by about 1 GiB, and (g)'s second load configures a host zone set of a
    # few hundred MiB on each card, so it carries the OOM-family labels, runs alone on the discrete cards, and exits 77
    # without a SYCL GPU.
    add_executable(test-sycl-plan-dry-run
        tests/test-sycl-plan-dry-run.cpp)
    target_link_libraries(test-sycl-plan-dry-run PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-plan-dry-run PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-plan-dry-run COMMAND test-sycl-plan-dry-run)
    set_tests_properties(test-sycl-plan-dry-run PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)

    # The lazy tables' residency (th32 §4.3 step 4, §11 T3): the DeepSeek-shaped tables both STORAGE and one HOST at
    # thresholds derived from the plan's own zone terms, the Qwen PLE flip, the tables kept out of every zone maximum,
    # and the null-pin and cold-class refusals. One binary, two registrations: --devices 1 plans through
    # compute_placement_plan and the one-budget delegation on the B70 alone, --devices 2 through
    # compute_multi_device_plan on both cards and exits 77 below two GPUs. The planner initialises SYCL and reads each
    # device's cache, so both carry the OOM-family labels and run alone. Lead-run.
    #
    # The two-card registrations here and in the lazy-plan-interface block set GGML_SYCL_MOE_MULTI_GPU=1: these arms
    # only plan and stage across both cards, which for a fixture with experts is the opt-in path. The one-card
    # registrations see one GPU, where the multi-device plan is off whatever the variable says, so they leave it unset.
    string(CONCAT _lazy_two_card_env
        "GGML_SYCL_MOE_MULTI_GPU=1;"
        "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;"
        "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    add_executable(test-sycl-lazy-residency-plan
        tests/test-sycl-lazy-residency-plan.cpp)
    target_link_libraries(test-sycl-lazy-residency-plan PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-residency-plan PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-residency-plan-1dev COMMAND test-sycl-lazy-residency-plan --devices 1)
    set_tests_properties(test-sycl-lazy-residency-plan-1dev PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)
    add_test(NAME test-sycl-lazy-residency-plan-2dev COMMAND test-sycl-lazy-residency-plan --devices 2)
    set_tests_properties(test-sycl-lazy-residency-plan-2dev PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_two_card_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)

    # The lazy tables' backend interface (th32 §11 T3): a table enters through the inventory, rides the early and the
    # late stage into the published plan and leaves with the model, all read through the model token; a direct entry
    # with a pin on the thread's plan slot plans a table STORAGE that only a pinned plan can hold; and a plan that
    # refuses its table refuses the load at the stage, with one WARN. --devices 1
    # runs on the B70 alone, where the planner caller takes its single-device path; --devices 2 runs on both cards,
    # where it takes the multi-device path, and exits 77 below two GPUs. The stage builds every device's cache, so both
    # carry the OOM-family labels and run alone. Lead-run.
    add_executable(test-sycl-lazy-plan-interface
        tests/test-sycl-lazy-plan-interface.cpp)
    target_link_libraries(test-sycl-lazy-plan-interface PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-plan-interface PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # Arm (h) writes its table's file here: a STORAGE table reads through O_DIRECT, which tmpfs (/tmp) refuses.
    target_compile_definitions(test-sycl-lazy-plan-interface PRIVATE
        LAZY_STORAGE_FIXTURE_DIR="${CMAKE_BINARY_DIR}")
    add_test(NAME test-sycl-lazy-plan-interface-1dev COMMAND test-sycl-lazy-plan-interface --devices 1)
    set_tests_properties(test-sycl-lazy-plan-interface-1dev PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)
    add_test(NAME test-sycl-lazy-plan-interface-2dev COMMAND test-sycl-lazy-plan-interface --devices 2)
    set_tests_properties(test-sycl-lazy-plan-interface-2dev PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_two_card_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)

    # The coverage wrapper (th32 §3.3, §11 T3): lazy_coverage_scope runs its entry FULL reap before its take and its
    # closing FULL reap after its drop, scored by the registry's take-time snapshots with the guard's reap held in the
    # hook. The registry lives in the backend's objects, so the binary links the private fixtures; it initialises no
    # device, but it is registered gpu-serial and serial with the selector pinned like the other lazy-table tests.
    # Lead-run.
    add_executable(test-sycl-lazy-coverage-wrapper
        tests/test-sycl-lazy-coverage-wrapper.cpp)
    target_link_libraries(test-sycl-lazy-coverage-wrapper PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-coverage-wrapper PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-coverage-wrapper COMMAND test-sycl-lazy-coverage-wrapper)
    set_tests_properties(test-sycl-lazy-coverage-wrapper PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:0;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 120)

    # The block ring's plan, leases and stage adoption (th32 §3.3, §4.2, §10, §11 T5): one ensure allocates the plan's
    # need and a covered plan charges 0; a table wider than the live ring prints the decline line, once per load, and
    # plans HOST where it fits, else refuses as too narrow; the staged candidate's lease carries the pool across the
    # early and the late pass and across another model's unload; the stage's lease holds it across a read's drop inside
    # the planner; an inventory with no lazy table takes nothing; the stage, its failure and the dry run leave no pool;
    # the owner check is silent for a live or parked pool's ring rows; and under strict leases a STORAGE materialization
    # aborts on each ring refusal that is a plan bug: too narrow, a mismatch and a concurrent ensure, each in its own
    # child. The stage builds both cards' caches on the multi-device path, so it runs on level_zero:0,1, exits 77 on the
    # single-device path, carries the OOM-family labels and runs alone. Lead-run.
    #
    # Each MUTANTS pair is a positive control: a runtime mutant of the PRIVATE_TESTING selector, passed as --mutant,
    # and the FAIL line of the arm that kills it, which runs alone. Each registers test-sycl-lazy-ring-mutant-<name> on
    # the one executable, which passes only when that line appears. The mutant registrations carry no SKIP_RETURN_CODE:
    # ctest honours a skip code before the regex, so a mutant run that VOIDs with exit 77 would read as skipped with its
    # kill line never checked. A mutant run has no legitimate skip, so without the code that run fails.
    #
    # The environment sets GGML_SYCL_MOE_MULTI_GPU=1 for this binary and the reap-points one, mutants included: these
    # arms only plan and stage across both cards, which for a fixture with experts is the opt-in path.
    string(CONCAT _lazy_ring_env
        "GGML_SYCL_MOE_MULTI_GPU=1;"
        "ONEAPI_DEVICE_SELECTOR=level_zero:0,1;"
        "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    string(CONCAT _lr_re_no_span_check
        "FAIL the ring plan: one ensure allocates the need, a covered plan charges 0, a wider one declines: "
        "the ensure one block per slot short returned ok with 1 allocation\\(s\\), "
        "want lazy-table-ring-too-narrow and none")
    string(CONCAT _lr_re_ignore_live_ring
        "FAIL a wider table that fits nowhere refuses as lazy-table-ring-too-narrow: "
        "the wider table planned with refusal 'none', want lazy-table-ring-too-narrow")
    string(CONCAT _lr_re_ignore_live_ring_p3
        "FAIL a wider table whose HOST fit holds but P3 does not refuses and plans no HOST: "
        "the wider table planned with refusal 'lazy-table-cache-below-floor' and 0 table\\(s\\), "
        "want lazy-table-ring-too-narrow and none")
    string(CONCAT _lr_re_no_candidate_lease
        "FAIL a model planned as covered across an unload finds the ring through a read's lease: "
        "model A's ensure returned lazy-table-ring-unpinned, want ok")
    string(CONCAT _lr_re_lease_at_stage
        "FAIL the stage's lease holds the pool across a read's drop inside the planner pass: "
        "model B's ensure returned lazy-table-ring-mismatch, want ok")
    string(CONCAT _lr_re_lease_presence_as_coverage
        "FAIL the early and the late pass charge the ring once, on the same STORAGE set: "
        "the late pass's ring= is 0, want [0-9]+")
    string(CONCAT _lr_re_take_without_candidate
        "FAIL an inventory with no lazy table creates no pool, alone and after a lazy model: "
        "the dense stage moved the registry generation from [0-9]+ to [0-9]+")
    string(CONCAT _lr_re_lease_before_guard
        "FAIL an all-HOST inventory takes the provisional lease and leaves nothing after the call: "
        "after the early stage: 0 live pools, 0 leases, 1 parked, want 0, 0, 0")
    string(CONCAT _lr_re_replace_keeps_displaced
        "FAIL two devices, early then late then unload, give back the pool and the ring's bytes: "
        "after the unload and the reap: 1 live pools, [0-9]+ leases, 0 parked, want 0, 0, 0")
    string(CONCAT _lr_re_rollback_keeps_clone
        "FAIL a stage failed after the first device leaves no lease and no parked pool: "
        "after the failed early stage: 1 live pools, [0-9]+ leases, 0 parked, want 0, 0, 0")
    string(CONCAT _lr_re_count_without_pin
        "FAIL the public entries read no coverage, and a null pin refuses as lazy-table-ring-unpinned: "
        "the public entries counted [0-9]+ coverage reads, want 0")
    string(CONCAT _lr_re_no_entry_reap
        "FAIL the dry run reaps before its take and after its drop and charges the ring as a stage: "
        "the dry run's take snapshot [0-9]+ reaps run, want [0-9]+")
    string(CONCAT _lr_re_no_closing_reap
        "FAIL the dry run reaps before its take and after its drop and charges the ring as a stage: "
        "after the dry run: 0 live pools, 0 leases, 1 parked, want 0, 0, 0")
    string(CONCAT _lr_re_generation_live_ignores_parked
        "FAIL the block ring's POOL rows are silent while their generation is live or parked: "
        "the parked generation [0-9]+ reports 1 ring row\\(s\\), want 0")
    string(CONCAT _lr_re_strict_abort_dropped
        "FAIL under strict leases the STORAGE materialization aborts on a ring refusal after its WARN: "
        "the strict child did not abort: .*STRICT-CHILD returned status=lazy-table-ring-too-narrow")
    string(CONCAT _lr_re_strict_abort_dropped_mismatch
        "FAIL under strict leases the STORAGE materialization aborts on a ring mismatch after its WARN: "
        "the strict child did not abort: .*STRICT-CHILD returned status=lazy-table-ring-mismatch")
    string(CONCAT _lr_re_strict_abort_dropped_concurrent
        "FAIL under strict leases the STORAGE materialization aborts on a concurrent ensure after its WARN: "
        "the strict child did not abort: .*STRICT-CHILD returned status=lazy-table-ring-concurrent-ensure")
    string(CONCAT _lr_re_decline_every_plan
        "FAIL a load prints each declined table once across its plans, and again after its abort: "
        "the second plan of load [0-9]+ printed 2 lines '.*' in all, want 1")
    set(_lazy_ring_mutants
        no-span-check                   "${_lr_re_no_span_check}"
        ignore-live-ring                "${_lr_re_ignore_live_ring}"
        ignore-live-ring-p3             "${_lr_re_ignore_live_ring_p3}"
        no-candidate-lease              "${_lr_re_no_candidate_lease}"
        lease-at-stage                  "${_lr_re_lease_at_stage}"
        lease-presence-as-coverage      "${_lr_re_lease_presence_as_coverage}"
        take-without-candidate          "${_lr_re_take_without_candidate}"
        lease-before-guard              "${_lr_re_lease_before_guard}"
        replace-keeps-displaced         "${_lr_re_replace_keeps_displaced}"
        rollback-keeps-clone            "${_lr_re_rollback_keeps_clone}"
        count-without-pin               "${_lr_re_count_without_pin}"
        no-entry-reap                   "${_lr_re_no_entry_reap}"
        no-closing-reap                 "${_lr_re_no_closing_reap}"
        generation-live-ignores-parked  "${_lr_re_generation_live_ignores_parked}"
        strict-abort-dropped            "${_lr_re_strict_abort_dropped}"
        strict-abort-dropped-mismatch   "${_lr_re_strict_abort_dropped_mismatch}"
        strict-abort-dropped-concurrent "${_lr_re_strict_abort_dropped_concurrent}"
        decline-every-plan              "${_lr_re_decline_every_plan}")
    add_executable(test-sycl-lazy-ring
        tests/test-sycl-lazy-ring.cpp)
    target_link_libraries(test-sycl-lazy-ring PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-ring PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-ring COMMAND test-sycl-lazy-ring)
    set_tests_properties(test-sycl-lazy-ring PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_ring_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)
    list(LENGTH _lazy_ring_mutants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 2)
        math(EXPR _j "${_i} + 1")
        list(GET _lazy_ring_mutants ${_i} _mutant)
        list(GET _lazy_ring_mutants ${_j} _regex)
        add_test(NAME test-sycl-lazy-ring-mutant-${_mutant}
            COMMAND test-sycl-lazy-ring --mutant ${_mutant})
        set_tests_properties(test-sycl-lazy-ring-mutant-${_mutant} PROPERTIES
            LABELS "sycl;host;cache;mem-handle;gpu-serial;mutant"
            ENVIRONMENT "${_lazy_ring_env}"
            RUN_SERIAL TRUE
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "${_regex}")
    endforeach()
    # The no-entry-reap kill line reads the dry run's take-time snapshot, which is its own only when it took a lease.
    # A run that prints the arm's no-lease line fails whatever else it prints, so a mutant that skips the take cannot
    # read as a kill of the entry reap.
    set_tests_properties(test-sycl-lazy-ring-mutant-no-entry-reap PROPERTIES
        FAIL_REGULAR_EXPRESSION "it took no lease")

    # The five witnessed locks (th32 §3.3, §11 T5; canonical §12.5): a FULL reap called under each of the IO pool
    # registry's leaf mutex, g_tensor_inventory_mutex, g_lifecycle_plan_mutex and the IO engine's queue lock refuses
    # naming it, and the control reports a table's strand lock not wired; host_ledger_sample, a yield round and
    # host_ledger_room abort through GGML_SYCL_WITNESS under each of the four and return with none held. Every case
    # runs in a child of the binary; the queue lock's children initialise backend 0 and ensure a block ring so an IO
    # engine exists, so the binary runs on the B50, carries the OOM-family labels and runs alone. Lead-run.
    string(CONCAT _lazy_lock_witness_env
        "ONEAPI_DEVICE_SELECTOR=level_zero:1;"
        "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    add_executable(test-sycl-lazy-lock-witness
        tests/test-sycl-lazy-lock-witness.cpp)
    target_link_libraries(test-sycl-lazy-lock-witness PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-lock-witness PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-lock-witness COMMAND test-sycl-lazy-lock-witness)
    set_tests_properties(test-sycl-lazy-lock-witness PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_lock_witness_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 600)

    # The IO pool's reap points (th32 §3.3, §11 T5): the entry reap of a planner caller, the reap after a failed load's
    # end, the teardown reap at a model swap, the teardown reap whose first step throws, the shutdown drain with a read
    # in flight, with the last table and read freed and with a published record never erased, that last also under
    # GGML_SYCL_STRICT_LEASES=1, where the drain aborts (§10), and both orders of a read's last drop against a stage's
    # take. The stage builds both cards' caches on the multi-device path, so it runs on level_zero:0,1, exits 77 on the
    # single-device path, carries the OOM-family labels and runs alone. The teardown throw and the four shutdown
    # fixtures run in children started before the parent initialises SYCL; only the strict one sets the variable.
    # Lead-run.
    #
    # Each MUTANTS pair is a positive control: a runtime mutant of the PRIVATE_TESTING selector, passed as --mutant,
    # and the FAIL line of the arm that kills it, which runs alone (a child arm's mutant is planted in that child). No
    # mutant registration carries SKIP_RETURN_CODE, for the reason the lazy-ring block gives. The strict drain's mutant
    # is registered on its child's shutdown returning after 1 leaked-lease line, which only a child whose drain logged
    # the leaked lease and whose shutdown then returned prints, never on the missing abort line, which a child that
    # died between its load and the drain for any other reason prints too.
    string(CONCAT _lrp_re_no_entry_reap
        "FAIL a stage's entry reap frees a ring another thread parked before the stage takes its lease: "
        "B's first take ran with 1 parked node\\(s\\) after its entry reap, want 0: "
        "the entry reap left the ring parked")
    string(CONCAT _lrp_re_snapshot_carries_lease
        "FAIL a model swap gives A's ring back at A's teardown with no witnessed lock held: "
        "with A loaded and its ring made: 1 live pools, 2 leases, 0 parked, want 1, 1, 0")
    string(CONCAT _lrp_re_take_ignores_dying
        "FAIL a read's last drop between the stage's entry reap and its take parks, and the take builds anew: "
        "model B's early plan charged ring=0, want [0-9]+: the take joined the parked pool")
    string(CONCAT _lrp_re_reap_inside_try
        "FAIL a teardown reap whose first step throws logs it and leaves the unload finalized once: "
        "the teardown printed 'TEARDOWN-CHILD unloaded rc=16 ")
    string(CONCAT _lrp_re_skip_lease_drain
        "FAIL shutdown drains a never-erased record's lease with one leaked-lease line: "
        "after the records were cleared: 'LEAKED-CHILD cleared drops_after_shut_down=1', "
        "want drops_after_shut_down=0")
    string(CONCAT _lrp_re_drain_strict_abort_dropped
        "FAIL under strict leases the drain aborts at a never-erased record's leaked lease: "
        "the strict child's shutdown returned after 1 leaked-lease line\\(s\\): 'LEAKED-STRICT-CHILD returned threw=")
    set(_lazy_reap_points_mutants
        no-entry-reap              "${_lrp_re_no_entry_reap}"
        snapshot-carries-lease     "${_lrp_re_snapshot_carries_lease}"
        take-ignores-dying         "${_lrp_re_take_ignores_dying}"
        reap-inside-try            "${_lrp_re_reap_inside_try}"
        skip-lease-drain           "${_lrp_re_skip_lease_drain}"
        drain-strict-abort-dropped "${_lrp_re_drain_strict_abort_dropped}")
    add_executable(test-sycl-lazy-reap-points
        tests/test-sycl-lazy-reap-points.cpp)
    target_link_libraries(test-sycl-lazy-reap-points PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-reap-points PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-reap-points COMMAND test-sycl-lazy-reap-points)
    set_tests_properties(test-sycl-lazy-reap-points PROPERTIES
        LABELS "sycl;host;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_ring_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 900)
    list(LENGTH _lazy_reap_points_mutants _n)
    math(EXPR _last "${_n} - 1")
    foreach (_i RANGE 0 ${_last} 2)
        math(EXPR _j "${_i} + 1")
        list(GET _lazy_reap_points_mutants ${_i} _mutant)
        list(GET _lazy_reap_points_mutants ${_j} _regex)
        add_test(NAME test-sycl-lazy-reap-points-mutant-${_mutant}
            COMMAND test-sycl-lazy-reap-points --mutant ${_mutant})
        set_tests_properties(test-sycl-lazy-reap-points-mutant-${_mutant} PROPERTIES
            LABELS "sycl;host;cache;mem-handle;gpu-serial;mutant"
            ENVIRONMENT "${_lazy_ring_env}"
            RUN_SERIAL TRUE
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "${_regex}")
    endforeach()

    # The lazy table object (th32 §3.2, §3.3, §10, §11 T4): the HOST body's eager O_DIRECT read into locked HOST_CPU
    # memory, the STORAGE descriptor, the last reference's release, the activation check (one extra chunk refuses,
    # naming both numbers, and aborts under strict leases), both descriptor buffer types, the descriptor guard at
    # ggml_sycl_get_data_ptr_slow's entry (its own process: one line, exit 134), and is_device_vram_buffer's
    # descriptor test over every buffer type the backend exposes. Backend-level: no libllama, a table built
    # from a fixture-written file in the working directory. Its tables come from the unified cache's owner-first entry
    # and its guard child initialises SYCL, so it carries the OOM-family labels, runs alone, on the B50. Lead-run.
    #
    # The -mutant-predicate-too-broad registration is the buffer-type table's positive control: with
    # ggml_backend_sycl_buffer_is_lazy also claiming the SYCL device type, the table must FAIL naming that type's
    # changed answer. It is a runtime seam in ggml-sycl.cpp (PRIVATE_TESTING) rather than a compile variant, which
    # would build ggml-sycl.cpp and the backend's device link a second time.
    #
    # The -mutant-read-whole-window registration is arm (2)'s end-of-file positive control: the table that ends its
    # file at an unaligned end (Qwen's geometry), built by a read that asks for the whole O_DIRECT window instead of
    # stopping at the table's last byte, must refuse naming that geometry. Also a runtime seam: a PRIVATE_TESTING
    # constructor in lazy-table.cpp.
    #
    # The -mutant-shortfall-unreported registration is arm (15)'s positive control (th32 §6.4, the row cache's step-4
    # shortfall): with the shortfall refused through the plain [LAZY-TABLE] WARN instead of its [HOST-PLAN-BUG] line,
    # the arm must FAIL counting no such line. A runtime seam too: the PRIVATE_TESTING STORAGE constructor's flag.
    string(CONCAT _lazy_table_env
        "ONEAPI_DEVICE_SELECTOR=level_zero:1;"
        "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}")
    add_executable(test-sycl-lazy-table
        tests/test-sycl-lazy-table.cpp)
    target_link_libraries(test-sycl-lazy-table PRIVATE
        ggml-sycl-private-fixtures Threads::Threads)
    set_target_properties(test-sycl-lazy-table PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME test-sycl-lazy-table COMMAND test-sycl-lazy-table)
    set_tests_properties(test-sycl-lazy-table PROPERTIES
        LABELS "sycl;cache;mem-handle;gpu-serial"
        ENVIRONMENT "${_lazy_table_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300)
    string(CONCAT _lazy_table_mutant_regex
        "FAIL \\(13\\) no other buffer type's is_device_vram_buffer answer changes: "
        "SYCL0 \\(ggml_backend_sycl_buffer_type\\): is_device_vram_buffer answered 0, today's read 1, want 1")
    add_test(NAME test-sycl-lazy-table-mutant-predicate-too-broad
        COMMAND test-sycl-lazy-table --mutant predicate-too-broad)
    set_tests_properties(test-sycl-lazy-table-mutant-predicate-too-broad PROPERTIES
        LABELS "sycl;cache;mem-handle;gpu-serial;mutant"
        ENVIRONMENT "${_lazy_table_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "${_lazy_table_mutant_regex}")
    string(CONCAT _lazy_table_eof_mutant_regex
        "FAIL \\(2\\) a HOST table reads its rows eagerly into one locked HOST_CPU record: "
        "the table that ends its file at an unaligned end \\(offset 192, 4195600 B, the window 2608 B past the end "
        "of the file\\) refused: lazy-table-read-failed: read 4195792 of 4198400 B")
    add_test(NAME test-sycl-lazy-table-mutant-read-whole-window
        COMMAND test-sycl-lazy-table --mutant read-whole-window)
    set_tests_properties(test-sycl-lazy-table-mutant-read-whole-window PROPERTIES
        LABELS "sycl;cache;mem-handle;gpu-serial;mutant"
        ENVIRONMENT "${_lazy_table_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "${_lazy_table_eof_mutant_regex}")
    string(CONCAT _lazy_table_shortfall_mutant_regex
        "FAIL \\(15\\) a row-cache shortfall refuses with one \\[HOST-PLAN-BUG\\] line naming planned and charged: "
        "the shortfall printed 0 \\[HOST-PLAN-BUG\\] lines, want 1")
    add_test(NAME test-sycl-lazy-table-mutant-shortfall-unreported
        COMMAND test-sycl-lazy-table --mutant shortfall-unreported)
    set_tests_properties(test-sycl-lazy-table-mutant-shortfall-unreported PROPERTIES
        LABELS "sycl;cache;mem-handle;gpu-serial;mutant"
        ENVIRONMENT "${_lazy_table_env}"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "${_lazy_table_shortfall_mutant_regex}")

    # The token half of the same invariant is a COMPILE-TIME guarantee, and no
    # running program can witness one -- so this arm compiles probe TUs and
    # requires them to be rejected.  It is not redundant with the source gate in
    # tests/test-sycl-owner-allocation-migration.py: that gate reads source text,
    # and the aggregate-initialization escape this catches is invisible in source
    # text (`= default` vs `{}` on a private constructor decides whether the
    # class is an aggregate at C++17, hence whether `token{}` bypasses access
    # control entirely).  Only the compiler can answer it.
    #
    # -std is derived from CMAKE_CXX_STANDARD rather than hardcoded: the escape
    # exists at C++17 and closes at C++20, so the gate must ask the question at
    # whatever standard the project actually builds with.
    if (Python3_Interpreter_FOUND)
        add_test(NAME sycl-cache-backing-token-forgery-compile
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-cache-backing-forgery-compile.py
                ${CMAKE_CXX_COMPILER}
                -fsycl
                -std=c++${CMAKE_CXX_STANDARD}
                -DGGML_SYCL_WARP_SIZE=32
                -DGGML_SYCL_DNNL=${GGML_SYCL_DNNL}
                -DGGML_SYCL_PRIVATE_TESTING=1
                -I${CMAKE_CURRENT_SOURCE_DIR}
                -I${CMAKE_CURRENT_SOURCE_DIR}/..
                -I${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        set_tests_properties(sycl-cache-backing-token-forgery-compile PROPERTIES
            LABELS "sycl;host;source-contract;provenance;python"
            ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
            TIMEOUT 300
            # 77 when the compiler cannot be run or the control probe does not
            # compile: in both cases the rejection arms would be rejected for the
            # wrong reason, which is a skip, never a pass.
            SKIP_RETURN_CODE 77)
    endif()

    set(_ggml_sycl_private_fixture_consumers
        test-mem-handle-eviction
        test-moe-stream-ring
        test-moe-staged-ring-route
        test-sycl-intrusive-allocation-owner
        test-sycl-staging-replacement-failpoints
        test-sycl-cache-backing-provenance
        test-sycl-mem-handle-concurrent-resolve
        test-sycl-lifecycle-runtime-wrapper
        test-fattn-packed-k-lifecycle
        test-unified-cache-bugs
        test-sycl-kv-view-resolution
        test-sycl-layout-choice
        test-tensor-placement
        test-sycl-mem-handle-lifetime
        test-sycl-residency-reservation
        test-sycl-descriptor-retention
        test-sycl-moe-residency-preflight
        test-sycl-residency-diagnostics
        test-sycl-moe-fused-down-sum-policy
        test-sycl-moe-direct-final-scratch-plan
        test-sycl-moe-same-expert-grouping
        test-sycl-moe-gateup-prepack-policy
        test-sycl-moe-gateup-prepack-scratch
        test-sycl-moe-xmx-tiled-single-layout-policy
        test-sycl-moe-xmx-tiled-single-layout-planner
        test-sycl-moe-xmx-tiled-materialization
        test-sycl-moe-fusion-noactivation
        test-sycl-moe-sequence-graphlet-policy
        test-sycl-kv-planned-device-materialization
        test-fattn-thread-local
        test-ggml-sycl-soa
        test-q6k-dispatch
        test-sycl-orchestrator
        test-mmvq-q8-0-streaming-bench
        test-q6k-reorder-dispatch
        test-layer-stream-owner-lifecycle
        test-sycl-q1-nvfp4-admitted-device
        test-layout-cache
        test-sycl-tensor-placement
        test-sycl-moe-resolved-batch
        test-sycl-lifecycle-wrapper-overlap
        test-xmx-host-streaming
        test-q8-0-layout-cache-path
        test-q8-0-layout-cache-path-mmvq
        test-mmq-q6k-gpu
        test-dmmv-q6k-coalesced
        test-dmmv-q4-0-coalesced
        test-sycl-raw-free-unregisters)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        list(APPEND _ggml_sycl_private_fixture_consumers test-sycl-file-mapped-tier test-sycl-host-cpu-tier)
    endif()
    set(_ggml_sycl_private_fixture_binaries)
    foreach(_consumer IN LISTS _ggml_sycl_private_fixture_consumers)
        list(APPEND _ggml_sycl_private_fixture_binaries $<TARGET_FILE:${_consumer}>)
    endforeach()

    # Audit every carrier consumer, not only the intrusive-owner reproducer:
    # ldd must not find ordinary libggml-sycl and the embedded backend's process
    # global must have exactly one definition.  The aggregate build target runs
    # the same gate immediately after all consumers have linked.
    add_custom_target(ggml-sycl-private-fixtures-build
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-private-carrier-linkage.py
            ${_ggml_sycl_private_fixture_binaries}
        DEPENDS ${_ggml_sycl_private_fixture_consumers}
        COMMENT "Auditing private SYCL carrier dependency and global-symbol closure"
        VERBATIM)
    add_test(NAME sycl-private-carrier-linkage
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-private-carrier-linkage.py
            ${_ggml_sycl_private_fixture_binaries})
    set_tests_properties(sycl-private-carrier-linkage PROPERTIES
        LABELS "sycl;private-carrier;artifact;host;python"
        TIMEOUT 120)
endif()

# A DL lifecycle test needs mutable seed/failure procedures, but compiling those
# procedures into the ordinary module would turn BUILD_TESTING into an ABI and
# payload change. Clone the finalized backend settings into a private module:
# its registry owns the callable procedures while libggml-sycl stays production
# identical. The wrapper loads this carrier; the ordinary module is still built
# first and passes its RTLD_NOW/dependency/seam POST_BUILD audit without loading
# (or depending on) the carrier.
if (BUILD_TESTING AND GGML_BACKEND_DL)
    get_target_property(_sycl_lifecycle_carrier_sources ggml-sycl SOURCES)
    add_library(ggml-sycl-lifecycle-private-carrier MODULE EXCLUDE_FROM_ALL
        ${_sycl_lifecycle_carrier_sources})
    foreach(_property IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_OPTIONS LINK_LIBRARIES)
        get_target_property(_value ggml-sycl ${_property})
        if (_value AND NOT _value STREQUAL "_value-NOTFOUND")
            set_property(TARGET ggml-sycl-lifecycle-private-carrier PROPERTY ${_property} "${_value}")
        endif()
    endforeach()
    target_compile_definitions(ggml-sycl-lifecycle-private-carrier PRIVATE GGML_SYCL_PRIVATE_TESTING=1)
    set_target_properties(ggml-sycl-lifecycle-private-carrier PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        OUTPUT_NAME ggml-sycl-lifecycle-private-carrier)

    set(GGML_SYCL_RENAMED_RUNTIME_MODULE
        "$<TARGET_FILE_DIR:ggml-sycl-lifecycle-private-carrier>/ggml-sycl-lifecycle-private-carrier-renamed$<TARGET_FILE_SUFFIX:ggml-sycl-lifecycle-private-carrier>")
    add_custom_command(TARGET ggml-sycl-lifecycle-private-carrier POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-sycl-lifecycle-private-carrier>" "${GGML_SYCL_RENAMED_RUNTIME_MODULE}"
        COMMENT "Creating renamed private SYCL lifecycle carrier fixture")
    target_compile_definitions(test-sycl-lifecycle-runtime-wrapper PRIVATE
        GGML_SYCL_RUNTIME_MODULE="$<TARGET_FILE:ggml-sycl-lifecycle-private-carrier>"
        GGML_SYCL_RENAMED_RUNTIME_MODULE="${GGML_SYCL_RENAMED_RUNTIME_MODULE}")
    add_dependencies(test-sycl-lifecycle-runtime-wrapper
        ggml-sycl ggml-sycl-lifecycle-private-carrier)
    target_compile_definitions(test-sycl-lifecycle-wrapper-overlap PRIVATE
        GGML_SYCL_RUNTIME_MODULE="$<TARGET_FILE:ggml-sycl-lifecycle-private-carrier>")
    add_dependencies(test-sycl-lifecycle-wrapper-overlap
        ggml-sycl ggml-sycl-lifecycle-private-carrier)
    add_test(NAME sycl-lifecycle-private-carrier-linkage
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-private-carrier-linkage.py
            $<TARGET_FILE:ggml-sycl-lifecycle-private-carrier>)
    set_tests_properties(sycl-lifecycle-private-carrier-linkage PROPERTIES
        LABELS "sycl;lifecycle;private-carrier;artifact;host"
        TIMEOUT 120)
endif()

# ExpertPredictor guard-field race (llama.cpp-41bs): predict()/record_actual()
# read the plain, non-atomic guard fields initialized_/n_layers_ BEFORE taking
# mutex_, while reset() clears the backing vectors under mutex_ -- a
# concurrent reset() between the guard read and the lock could index into
# vectors reset() had already cleared. Fixed by locking before evaluating the
# guard (same ordering reset() already used).
#
# Host-only, same shape as test-attn-host-pool above: none of the methods
# exercised (init/reset/predict/record_actual/get_frequency_ranking) touch a
# sycl::queue or open a device -- it needs the SYCL compiler/runtime only
# because expert-prefetch.hpp includes sycl/sycl.hpp for other class members.
# No ONEAPI_DEVICE_SELECTOR pin and no SKIP_RETURN_CODE: unlike a
# device-touching test there is no "no device" case to skip.
# llama.cpp-9goq: same `NOT GGML_BACKEND_DL` guard as test-attn-host-pool
# above, for the same reason. This target exercises the real
# ggml_sycl::ExpertPredictor from expert-prefetch.cpp -- whose destructor
# calls ggml_sycl_is_shutting_down() (unified-cache.cpp) -- so it needs the
# ordinary ggml-sycl module's compiled object code, which CMake refuses to
# link into another target once GGML_BACKEND_DL makes ggml-sycl a MODULE
# library. See the comment on test-attn-host-pool for the disabled-placeholder
# rationale (llama.cpp-5exz).
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-expert-predictor-guard
        tests/test-sycl-expert-predictor-guard.cpp
    )
    target_include_directories(test-sycl-expert-predictor-guard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-expert-predictor-guard PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-sycl-expert-predictor-guard PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_compile_definitions(test-sycl-expert-predictor-guard PRIVATE
        GGML_SYCL_WARP_SIZE=32
        GGML_SYCL_DNNL=${GGML_SYCL_DNNL}
    )
    target_link_libraries(test-sycl-expert-predictor-guard PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-expert-predictor-guard PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-sycl-expert-predictor-guard PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-expert-predictor-guard COMMAND test-sycl-expert-predictor-guard)
    set_tests_properties(sycl-expert-predictor-guard PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;expert-predict;41bs;hostonly"
        TIMEOUT 30
    )
else()
    add_test(NAME sycl-expert-predictor-guard
        COMMAND ${CMAKE_COMMAND} -E echo
                "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly for ggml_sycl_is_shutting_down())")
    set_tests_properties(sycl-expert-predictor-guard PROPERTIES
        DISABLED TRUE
        LABELS "sycl;expert-predict;41bs;hostonly;not-built")
endif()

# The queue-profiling resolver (common.cpp, queue-profiling.hpp). Its pure parts, ggml_sycl_queue_profiling_decide() and
# ggml_sycl_queue_profiling_requested_diagnostic(), run with plain values and an injected getenv. Its memoised wrapper,
# ggml_sycl_queue_profiling_enabled() with its WARN lines, runs once per state in a forked child, each of which sets its
# environment, captures the log and asks twice. No SYCL device is opened, no model is loaded and nothing is allocated,
# so the test carries the `hostonly` label and none of `model`, `cache` or `mem-handle`, and the sweep may run it. It
# needs the ordinary libggml-sycl for the out-of-line functions, hence the same `NOT GGML_BACKEND_DL` guard and disabled
# placeholder as sycl-expert-predictor-guard above. There is no ONEAPI_DEVICE_SELECTOR pin, because there is no device.
# SKIP_RETURN_CODE 77 is for a platform without fork(), where the forked arms cannot run: the test then exits 77 and
# ctest reports a skip, not a pass.
if (NOT GGML_BACKEND_DL)
    add_executable(test-sycl-queue-profiling-resolver
        tests/test-sycl-queue-profiling-resolver.cpp
    )
    target_include_directories(test-sycl-queue-profiling-resolver PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${SYCL_INCLUDE_DIR}
    )
    target_compile_options(test-sycl-queue-profiling-resolver PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_options(test-sycl-queue-profiling-resolver PRIVATE ${SYCL_LINK_ONLY_TEST_OPTIONS})
    target_link_libraries(test-sycl-queue-profiling-resolver PRIVATE ggml-base ggml ggml-sycl Threads::Threads)
    if (IntelSYCL_FOUND)
        target_link_libraries(test-sycl-queue-profiling-resolver PRIVATE IntelSYCL::SYCL_CXX)
    endif()
    set_target_properties(test-sycl-queue-profiling-resolver PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME sycl-queue-profiling-resolver COMMAND test-sycl-queue-profiling-resolver)
    set_tests_properties(sycl-queue-profiling-resolver PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
        LABELS "sycl;queue-profiling;hostonly"
        SKIP_RETURN_CODE 77
        TIMEOUT 30
    )
else()
    add_test(NAME sycl-queue-profiling-resolver
        COMMAND ${CMAKE_COMMAND} -E echo
                "not built: needs -DGGML_BACKEND_DL=OFF (test links ggml-sycl directly for the resolver)")
    set_tests_properties(sycl-queue-profiling-resolver PROPERTIES
        DISABLED TRUE
        LABELS "sycl;queue-profiling;hostonly;not-built")
endif()

# Host zone routing, host-allocation lifetimes, the host SCRATCH demand ledger and the host holder plan
# (docs/design/sycl-mmap-host-tier.md §4.4). host-zone-plan.cpp includes no SYCL header and is also globbed into
# libggml-sycl, where it is the production copy; these targets compile it host-only, with no -fsycl, and link
# ggml-base (plus ggml-cpu for the real-scheduler test). None constructs a unified_cache or initializes SYCL, so all
# four are `sycl;host`.
#
# Each MUTANTS pair is a positive control: a macro that plants one defect the design names (in host-zone-plan.cpp or in
# the test) and the failure text the test prints when it does. Each builds its own executable and ctest, which passes
# only when that text appears. Three plant their defect in the test's own re-enactment of an order, so they score the
# fixture's model of the order, not production: HOST_ZONE_SELECT_MUTANT_BUFFER_CHECK_AT_BACKEND and
# HOST_ZONE_SELECT_MUTANT_MODEL_CHECK_AT_BUFFER_FREE (the fake registry's releases and checks) and
# HOST_STAGING_PLAN_MUTANT_FA_AFTER_STAGING (simulate_host_fa). The production order is pinned by
# tests/test-sycl-host-zone-boundary-owner-source.py (its pins O1-O6 and D1-D3).
function(ggml_sycl_host_zone_plan_test stem)
    cmake_parse_arguments(HZP "" "" "LIBS;MUTANTS" ${ARGN})
    set(_variants "${stem}" "")
    list(LENGTH HZP_MUTANTS _n)
    if (_n GREATER 0)
        math(EXPR _last "${_n} - 1")
        foreach (_i RANGE 0 ${_last} 2)
            list(GET HZP_MUTANTS ${_i} _macro)
            string(REGEX REPLACE "^.*_MUTANT_" "" _suffix "${_macro}")
            string(TOLOWER "${_suffix}" _suffix)
            string(REPLACE "_" "-" _suffix "${_suffix}")
            list(APPEND _variants "${stem}-mutant-${_suffix}" "${_macro}")
        endforeach()
    endif()
    list(LENGTH _variants _nv)
    math(EXPR _lastv "${_nv} - 1")
    foreach (_i RANGE 0 ${_lastv} 2)
        math(EXPR _j "${_i} + 1")
        list(GET _variants ${_i} _name)
        list(GET _variants ${_j} _macro)
        add_executable(test-sycl-${_name} tests/test-sycl-${stem}.cpp host-zone-plan.cpp)
        target_include_directories(test-sycl-${_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_link_libraries(test-sycl-${_name} PRIVATE ggml-base ${HZP_LIBS})
        set_target_properties(test-sycl-${_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
        add_test(NAME sycl-${_name} COMMAND test-sycl-${_name})
        if (_macro STREQUAL "")
            set_tests_properties(sycl-${_name} PROPERTIES LABELS "sycl;host" TIMEOUT 60)
        else()
            target_compile_definitions(test-sycl-${_name} PRIVATE ${_macro}=1)
            math(EXPR _k "${_i} - 1")
            list(GET HZP_MUTANTS ${_k} _regex)
            set_tests_properties(sycl-${_name} PROPERTIES
                LABELS "sycl;host;mutant"
                TIMEOUT 60
                PASS_REGULAR_EXPRESSION "${_regex}")
        endif()
    endforeach()
endfunction()

ggml_sycl_host_zone_plan_test(host-zone-select MUTANTS
    HOST_ZONE_PLAN_MUTANT_OWNER_BY_LIFETIME
        "the owner check fired on another context's or model's live record"
    HOST_ZONE_PLAN_MUTANT_DEVICE_CHECK_EVERY_FREE
        "the DEVICE check fired at a non-last backend's free while a second backend is live"
    HOST_ZONE_SELECT_MUTANT_BUFFER_CHECK_AT_BACKEND
        "llama_context's destruction order printed 2 leaked-record WARN"
    HOST_ZONE_SELECT_MUTANT_MODEL_CHECK_AT_BUFFER_FREE
        "the MODEL boundary printed 2 leaked-record WARN")

ggml_sycl_host_zone_plan_test(host-scratch-demand MUTANTS
    HOST_ZONE_PLAN_MUTANT_LEDGER_ACCUMULATE
        "demand 420.0 MiB after \\(100, 10\\) then \\(300, 10\\), expected 310.0 MiB"
    HOST_SCRATCH_DEMAND_MUTANT_PER_BACKEND
        "a two-backend context's demand is 2400.0 MiB with grow_zone called 2 times"
    HOST_ZONE_PLAN_MUTANT_LEDGER_ADDITIVE_GROW
        "a replacing notify within capacity grew again: grow_zone called 2 times, expected 1"
    HOST_ZONE_PLAN_MUTANT_NOTIFY_DEVICE0
        "with the host buft on device 1, the notify grew device 1 0 time\\(s\\) and device 0 1"
    HOST_ZONE_PLAN_MUTANT_NOTIFY_CTX_DEVICE
        "with the host buft on device 0, a device-1 backend's notify grew device 0 0 time\\(s\\) and device 1 1"
    HOST_ZONE_PLAN_MUTANT_LEDGER_NO_ROLLBACK
        "after a failed grow, the next notify for the same deficit grew 0 time\\(s\\), expected 1"
    HOST_ZONE_PLAN_MUTANT_LEDGER_NO_RESERVE
        "two notifies for one deficit grew 2 time\\(s\\), expected 1"
    HOST_ZONE_PLAN_MUTANT_LEDGER_WITHDRAW_KEPT
        "withdrawal, the same target grew 1 time\\(s\\) in all, expected 2: the reservation still counts"
    HOST_ZONE_PLAN_MUTANT_LEDGER_MARK_IGNORED
        "the commit's re-notify printed no measured=100.0 allocated=80.0 on its demand line")

if (NOT GGML_BACKEND_DL)
    # The real ggml-base scheduler over two CPU backend instances; ggml-cpu is a MODULE under GGML_BACKEND_DL.
    ggml_sycl_host_zone_plan_test(plan-walk-sched LIBS ggml-cpu)
endif()

ggml_sycl_host_zone_plan_test(attn-host-staging-plan MUTANTS
    HOST_ZONE_PLAN_MUTANT_WALK_TG_REPLACES_PP
        "committed q=1048512 expected 9437120[^~]*committed D=10 expected D=5120"
    HOST_STAGING_PLAN_MUTANT_NO_BEGIN
        "backend B committed a plan its reserve never walked"
    HOST_ZONE_PLAN_MUTANT_CAPACITY_HIGH_WATER
        "an auto-n_ubatch trial settled on 512 ends at Q capacity 34602944, expected 9437120"
    HOST_STAGING_PLAN_MUTANT_FA_AFTER_STAGING
        "a refused host FLASH_ATTN_EXT reads fa=0 refusals=1, expected fa=1 refusals=1"
    HOST_ZONE_PLAN_MUTANT_FAIL_CLOSED_ASSERTS
        "the fail-closed helper killed the process: rc 134"
    HOST_ZONE_PLAN_MUTANT_POOLS_OWN_SCAN
        "the pools initialized at D=32, expected the plan's D=16"
    HOST_ZONE_PLAN_MUTANT_POOLS_CHECK_REMOVED
        "no `exceeds its planned` line for graph needs D=32"
    HOST_ZONE_PLAN_MUTANT_POOLS_CHECK_STORAGE_SCAN
        "an all-device plan printed the over-plan WARN"
    HOST_ZONE_PLAN_MUTANT_POOLS_GATE_IS_HOST
        "pool demand 0.3 MiB for an all-device src0"
    HOST_ZONE_PLAN_MUTANT_POOLS_INIT_ONCE
        "pools hold D=16 below committed high-water D=32"
    HOST_ZONE_PLAN_MUTANT_DISPATCH_GROW
        "the over-plan request recorded an allocation"
    HOST_ZONE_PLAN_MUTANT_PLAN_IGNORES_SWITCH
        "with the host dispatch off the plan allocated [1-9][0-9]* slot"
    HOST_ZONE_PLAN_MUTANT_PREDICATE_IS_HOST
        "the walk counted 2 host-KV node\\(s\\), expected 1 \\(the view\\)"
    HOST_ZONE_PLAN_MUTANT_HELPER_DEVICE
        "device 1's slots are unplanned"
    HOST_ZONE_PLAN_MUTANT_UNPLANNED_GROWS
        "an unplanned device admitted a dispatch: [1-3] of 3 admits returned a slot"
    HOST_ZONE_PLAN_MUTANT_UNPLANNED_POOLS_SCAN
        "with no commit the pools initialized=1 at D=32"
    HOST_ZONE_PLAN_MUTANT_FREE_RELEASES_PLANNED
        "after an unrelated backend's free, device 1 did not admit by its plan")

endif() # BUILD_TESTING (llama.cpp-9goq, opened right after the production
        # GGML_SYCL_DEVICE_ARCH block near the top of this file)

# The runtime witnesses (GGML_SYCL_WITNESS) enforce the L0 lock order and the nesting
# rules (unified-cache.cpp, the audit above g_replan_txn_mutex).  A PRIVATE_TESTING
# build turns them on by itself; a test that links the production backend does not,
# so every lifecycle, replan and plan test sets GGML_SYCL_WITNESS_CHECKS=1 and the
# order is enforced on every test run.
get_property(_witness_candidate_tests DIRECTORY PROPERTY TESTS)
foreach (_witness_test IN LISTS _witness_candidate_tests)
    if (_witness_test MATCHES "lifecycle|replan|plan")
        set_property(TEST ${_witness_test} APPEND PROPERTY ENVIRONMENT "GGML_SYCL_WITNESS_CHECKS=1")
    endif()
endforeach()
