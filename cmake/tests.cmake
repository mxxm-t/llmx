# The tests and the tools, registered apart from the product's build so that registering one changes no numerics fingerprint (cmake/numerics-sources.txt).
# Included by CMakeLists.txt where BUILD_TESTING is on, in its scope: paths are the project's, and every target goes into LLMX_TARGETS.
# The compiled-code checks run Python scripts; a build host without Python 3 lists them as disabled, so ctest shows them not run and the configure and the other tests go on.
find_package(Python3 COMPONENTS Interpreter)
function(llmx_python_missing)
    foreach(name ${ARGN})
        add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E false)
        set_tests_properties(${name} PROPERTIES DISABLED TRUE)
    endforeach()
endfunction()
# A program built from one source with the project's headers: INCLUDE adds header directories and LINK libraries.
function(llmx_program target source)
    cmake_parse_arguments(PARSE_ARGV 2 P "" "" "INCLUDE;LINK")
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${P_INCLUDE})
    target_link_libraries(${target} PRIVATE ${P_LINK})
    set(LLMX_TARGETS ${LLMX_TARGETS} ${target} PARENT_SCOPE)
endfunction()
# The CTest NAME and its program llmx-NAME-test: ARGS is the program's command line and PROPERTIES the test's.
# With PARTS n the program's cases run in n CTests beside each other, NAME-1 to NAME-n, each given --part K/n, which the program refuses for another n than its own.
# With GROUP the source is compiled in that object library, and the program is the shared main calling the source's own (docs/TESTS.md, Tests compiled in a group).
function(llmx_test name source)
    cmake_parse_arguments(PARSE_ARGV 2 P "" "GROUP;PARTS" "INCLUDE;LINK;ARGS;PROPERTIES")
    if(P_GROUP)
        get_filename_component(stem ${source} NAME_WE)
        add_executable(llmx-${name}-test tests/group_main.cpp $<TARGET_OBJECTS:${P_GROUP}>)
        target_compile_definitions(llmx-${name}-test PRIVATE LLMX_GROUP_TEST=test_${stem})
        target_link_libraries(llmx-${name}-test PRIVATE ${P_LINK})
        list(APPEND LLMX_TARGETS llmx-${name}-test)
    else()
        llmx_program(llmx-${name}-test ${source} INCLUDE ${P_INCLUDE} LINK ${P_LINK})
    endif()
    set(LLMX_TARGETS ${LLMX_TARGETS} PARENT_SCOPE)
    set(tests ${name})
    if(P_PARTS)
        set(tests)
        foreach(part RANGE 1 ${P_PARTS})
            add_test(NAME ${name}-${part} COMMAND llmx-${name}-test ${P_ARGS} --part ${part}/${P_PARTS})
            list(APPEND tests ${name}-${part})
        endforeach()
    else()
        add_test(NAME ${name} COMMAND llmx-${name}-test ${P_ARGS})
    endif()
    if(P_PROPERTIES)
        set_tests_properties(${tests} PROPERTIES ${P_PROPERTIES})
    endif()
endfunction()
llmx_test(format-output tests/format_output.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/format-output-test PROPERTIES TIMEOUT 30)
add_test(NAME format-output-link COMMAND llmx-format-output-test ${CMAKE_CURRENT_BINARY_DIR}/format-output-link-test --link)
set_tests_properties(format-output-link PROPERTIES TIMEOUT 30 SKIP_REGULAR_EXPRESSION "the link check is skipped")
llmx_test(hub-manifest tests/hub_manifest.cpp PROPERTIES TIMEOUT 30)
llmx_test(hub-pull tests/hub_pull.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR} PROPERTIES TIMEOUT 60)
llmx_test(hub-transport tests/hub_transport.cpp PROPERTIES TIMEOUT 60)
llmx_test(gguf-shards tests/gguf_shards.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/gguf-shards-fixtures PROPERTIES TIMEOUT 30)
# It builds hundreds of small models, so it gets a longer timeout than the other unit tests.
llmx_test(model-validation tests/model_validation.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/model_refusals.txt PROPERTIES TIMEOUT 120)
# The hosted macOS runner has taken up to 62 s (docs/CI.md, Time limits of single tests).
llmx_test(shard tests/shard.cpp PROPERTIES TIMEOUT 240)
llmx_test(gguf-validation tests/gguf_validation.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/gguf-validation-fixture.gguf ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/vulkan/shaders/q.glsl PROPERTIES TIMEOUT 30)
llmx_test(safetensors tests/safetensors.cpp PROPERTIES TIMEOUT 30)
llmx_test(hf-config tests/hf_config.cpp PROPERTIES TIMEOUT 30)
llmx_test(hf-tokenizer tests/hf_tokenizer.cpp PROPERTIES TIMEOUT 30)
llmx_test(json tests/json.cpp PROPERTIES TIMEOUT 30)
llmx_test(tokenizer-encode tests/tokenizer_encode.cpp PROPERTIES TIMEOUT 60)
llmx_test(cli-output tests/cli_output.cpp LINK llmx-backends PROPERTIES TIMEOUT 30)
llmx_test(notes tests/notes.cpp PROPERTIES TIMEOUT 180)
llmx_test(load-progress tests/load_progress.cpp INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/tools ARGS ${CMAKE_CURRENT_BINARY_DIR}/load-progress-fixture.gguf PROPERTIES TIMEOUT 30)
llmx_test(file-reader tests/file_reader.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/file-reader-fixtures PROPERTIES TIMEOUT 180)
# One program in parts that run side by side, each in a folder of its own; the limit is three times the 60 s at which a slow disk had the undivided test cut (issue 3356).
llmx_test(expert-tier tests/expert_tier.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/expert-tier-fixtures tier PROPERTIES TIMEOUT 180)
add_test(NAME expert-tier-waves COMMAND llmx-expert-tier-test ${CMAKE_CURRENT_BINARY_DIR}/expert-tier-waves-fixtures waves)
add_test(NAME expert-tier-ring COMMAND llmx-expert-tier-test ${CMAKE_CURRENT_BINARY_DIR}/expert-tier-ring-fixtures ring)
set_tests_properties(expert-tier-waves expert-tier-ring PROPERTIES TIMEOUT 180)
# Its random sequences alone, over a fixed list of seeds (docs/TESTS.md).
add_test(NAME expert-tier-random COMMAND llmx-expert-tier-test ${CMAKE_CURRENT_BINARY_DIR}/expert-tier-random-fixtures random)
set_tests_properties(expert-tier-random PROPERTIES TIMEOUT 120)
llmx_test(read-queue tests/read_queue.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/read-queue-fixtures PROPERTIES TIMEOUT 60)
llmx_test(context-cut tests/context_cut.cpp)

llmx_test(disk-index tests/disk_index.cpp PROPERTIES TIMEOUT 30)
llmx_test(disk-store tests/disk_store.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/disk-store-fixtures PROPERTIES TIMEOUT 1800)
llmx_test(generation-stream tests/generation_stream.cpp PROPERTIES TIMEOUT 30)
llmx_test(backend-group tests/backend_group.cpp PROPERTIES TIMEOUT 60)
llmx_test(fused-dot-overflow tests/fused_dot_overflow.cpp PROPERTIES TIMEOUT 30)

llmx_test(quantize-range tests/quantize_range.cpp PROPERTIES TIMEOUT 30)

llmx_test(q8-dots tests/q8_dots.cpp PROPERTIES TIMEOUT 60)
llmx_test(qwen35-ops tests/qwen35_ops.cpp PROPERTIES TIMEOUT 60)
llmx_test(backend-errors tests/backend_errors.cpp PROPERTIES TIMEOUT 30)
llmx_test(prefill-scope tests/prefill_scope.cpp PROPERTIES TIMEOUT 60)
if(WIN32)
    llmx_test(prefill-placement tests/prefill_placement.cpp PROPERTIES TIMEOUT 60)
endif()
llmx_test(chat-template tests/chat_template.cpp
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/baseline_chat_template.json ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen35-0.8b/baseline_chat.json ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen35-4b/baseline_chat.json ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/deepseek41-1214 ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/deepseek41_control_text.json ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/nemochonk_control_text.json
    PROPERTIES TIMEOUT 30)
llmx_test(arch-qwen3vl-vision tests/arch_qwen3vl_vision.cpp PROPERTIES TIMEOUT 60)
llmx_test(vision-ops tests/vision_ops.cpp PROPERTIES TIMEOUT 120)
llmx_test(image-decode tests/image_decode.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/image_decode.json PROPERTIES TIMEOUT 120)
llmx_test(mxfp4 tests/mxfp4.cpp PROPERTIES TIMEOUT 60)
llmx_test(q5-0 tests/q5_0.cpp PROPERTIES TIMEOUT 60)
llmx_test(q2-k tests/q2_k.cpp PROPERTIES TIMEOUT 120)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-q2-k-test PRIVATE llmx-vulkan)
    add_test(NAME q2-k-vulkan COMMAND llmx-q2-k-test --vulkan)
    set_tests_properties(q2-k-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
llmx_test(q3-k tests/q3_k.cpp PROPERTIES TIMEOUT 120)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-q3-k-test PRIVATE llmx-vulkan)
    add_test(NAME q3-k-vulkan COMMAND llmx-q3-k-test --vulkan)
    set_tests_properties(q3-k-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
llmx_test(iq4-nl tests/iq4_nl.cpp PROPERTIES TIMEOUT 60)
llmx_test(dtype tests/dtype.cpp)

llmx_test(fp16 tests/fp16.cpp PROPERTIES TIMEOUT 60)

llmx_test(rope tests/rope.cpp PROPERTIES TIMEOUT 60)

llmx_test(twin-quotients tests/twin_quotients.cpp PROPERTIES TIMEOUT 120)
llmx_test(half-weights tests/half_weights.cpp PROPERTIES TIMEOUT 60)
llmx_test(cpus tests/cpus.cpp PROPERTIES TIMEOUT 30)
llmx_test(host-memory tests/host_memory.cpp PROPERTIES TIMEOUT 30)
llmx_test(sampler tests/sampler.cpp PROPERTIES TIMEOUT 30)
llmx_test(logprobs tests/logprobs.cpp PROPERTIES TIMEOUT 60)
# Reads the build's config.hpp first, so a build with Vulkan also runs its device case on device 0 when there is one.
# The CPU half runs as two groups of about equal time, and the device half apart; without an argument the binary runs all three.
# Both halves write histories to disk one after another, 40 syncs in the first, which a busy disk holds up.
llmx_test(server-resume tests/server_resume.cpp LINK llmx-backends ARGS cpu-resume PROPERTIES TIMEOUT 1800)
add_test(NAME server-resume-cache COMMAND llmx-server-resume-test cpu-cache)
set_tests_properties(server-resume-cache PROPERTIES TIMEOUT 1800)
add_test(NAME server-resume-device COMMAND llmx-server-resume-test device)
# One of its waits for the disk may take five minutes (kDiskWait), so the test has as long as the other two.
set_tests_properties(server-resume-device PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

llmx_test(image-cache tests/image_cache.cpp LINK llmx-backends PROPERTIES TIMEOUT 1800)
# The scripted conversation and the production-shaped script are two CTests of about equal time; without an argument the binary runs both.
llmx_test(cache-scenario tests/cache_scenario.cpp LINK llmx-backends ARGS legs PROPERTIES TIMEOUT 1800)
add_test(NAME cache-scenario-production COMMAND llmx-cache-scenario-test production)
set_tests_properties(cache-scenario-production PROPERTIES TIMEOUT 1800)
llmx_test(server-held tests/server_held.cpp LINK llmx-backends PROPERTIES TIMEOUT 120)
llmx_test(server-spec tests/server_spec.cpp LINK llmx-backends PROPERTIES TIMEOUT 900)
llmx_test(server-passes tests/server_passes.cpp PROPERTIES TIMEOUT 300)
llmx_test(job-threads tests/job_threads.cpp PROPERTIES TIMEOUT 60)
llmx_test(server-passes-cpu tests/server_passes_cpu.cpp PARTS 4 LINK llmx-backends PROPERTIES TIMEOUT 1500)
# One unit for the next four tests, each still a program and a CTest of its own (docs/TESTS.md, Tests compiled in a group).
add_library(llmx-group-drafting OBJECT tests/group_drafting.cpp)
target_include_directories(llmx-group-drafting PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(llmx-group-drafting PRIVATE llmx-backends)
# An inner main that ends without a return would give an undefined status, where the program's own main gives 0.
if(NOT MSVC)
    target_compile_options(llmx-group-drafting PRIVATE -Werror=return-type)
else()
    target_compile_options(llmx-group-drafting PRIVATE /we4715 /we4716)
endif()
list(APPEND LLMX_TARGETS llmx-group-drafting)
llmx_test(reply-end tests/reply_end.cpp GROUP llmx-group-drafting LINK llmx-backends PROPERTIES TIMEOUT 60)
llmx_test(slice-parity tests/slice_parity.cpp GROUP llmx-group-drafting LINK llmx-backends PROPERTIES TIMEOUT 120)
llmx_test(spec tests/spec.cpp GROUP llmx-group-drafting LINK llmx-backends PROPERTIES TIMEOUT 600)
llmx_test(draft-policy-parity tests/draft_policy_parity.cpp GROUP llmx-group-drafting LINK llmx-backends PROPERTIES TIMEOUT 120)
llmx_test(draft-round-parity tests/draft_round_parity.cpp LINK llmx-backends PROPERTIES TIMEOUT 120)

llmx_test(kv-cache tests/kv_cache.cpp PROPERTIES TIMEOUT 30)

llmx_test(arch-qwen35 tests/arch_qwen35.cpp ARGS models PROPERTIES TIMEOUT 60)
# A fit on a device that cannot hold the whole request waits five quiet seconds for its memory to settle, so the fit cases are a test of their own with a longer timeout.
add_test(NAME arch-qwen35-fit COMMAND llmx-arch-qwen35-test fit)
set_tests_properties(arch-qwen35-fit PROPERTIES TIMEOUT 240)

llmx_test(image-prompt tests/image_prompt.cpp PROPERTIES TIMEOUT 60)

llmx_test(placement tests/placement.cpp PROPERTIES TIMEOUT 240)

llmx_test(http tests/http.cpp PROPERTIES TIMEOUT 30)
if(WIN32)
    target_link_libraries(llmx-http-test PRIVATE ws2_32)
endif()
llmx_test(server-utf8 tests/server_utf8.cpp PROPERTIES TIMEOUT 30)
llmx_test(server-auth tests/server_auth.cpp PROPERTIES TIMEOUT 30)

# The suite compares original CPU F32 activations against independent HF fixtures beside quantized decode.
llmx_program(llmx-cpu-f32-check tools/cpu_f32_check.cpp LINK llmx-backends)

# Not a CTest: a model on one device against it split by layers over several, raw logits compared bit for bit; the suite's `split` component runs it over CPU backends, beside the executable.
# It reads the build's config.hpp first, so it takes Vulkan devices exactly when the build has them.
llmx_program(llmx-split-check tools/split_check.cpp LINK llmx-backends)
# Not a CTest: an image's rows from an mmproj file, which the suite's `vision` component holds to HF (docs/VISION.md, section 8).
llmx_program(llmx-encode-image tools/encode_image.cpp LINK llmx-backends)
# Not a CTest either: a fixture's forced reply read through the decode path of a real model, run by hand (docs/TESTS.md).
llmx_program(llmx-decode-probe tools/decode_probe.cpp LINK llmx-backends)
# Not a CTest: each op of a model's pass timed at the shapes its GGUF header gives, on synthetic weights, run by hand (docs/DEVICE-TUNING.md).
llmx_program(llmx-shape-bench tools/shape_bench.cpp LINK llmx-backends)
# Not a CTest: a prompt's logits rows and every routed step's picks, which a file-exact reference follows where it cannot order the experts; the suite's `minimax` component runs it on the tiny fixtures (docs/TESTS.md).
llmx_program(llmx-route-probe tools/route_probe.cpp LINK llmx-backends)
# Not a CTest: a model's MTP blocks split out into a drafter file beside it or embedded back, bytes unchanged; the suite's `drafters` component runs it on tiny fixtures (docs/SPECULATIVE.md, step 6).
llmx_program(llmx-drafter-pack tools/drafter_pack.cpp)
# Not a CTest: the suite runs many commands in one process with it (docs/TESTS.md, Several commands in one process).
# It links the object file of llmx, whose one source is src/cli/main.cpp, with main renamed to llmx_main, so the CLI is compiled once; objcopy cannot rename it in the object of a link-time optimized build.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_OBJCOPY AND NOT CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    set(cli_object ${CMAKE_CURRENT_BINARY_DIR}/generated/llmx_cli.o)
    add_custom_command(OUTPUT ${cli_object}
        COMMAND ${CMAKE_OBJCOPY} --redefine-sym main=llmx_main $<TARGET_OBJECTS:llmx> ${cli_object}
        DEPENDS llmx $<TARGET_OBJECTS:llmx>
        VERBATIM)
    llmx_program(llmx-cli-cases tools/cli_cases.cpp LINK llmx-backends)
    target_sources(llmx-cli-cases PRIVATE ${cli_object})
endif()
llmx_program(llmx-model-logits tools/model_logits.cpp LINK llmx-backends)


if(LLMX_HAS_BACKEND_VULKAN)
    # Exits 77 when there is no loader or no device, which CTest reports as skipped rather than passed.
    llmx_test(mxfp4-vulkan tests/mxfp4_vulkan.cpp LINK llmx-vulkan PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    llmx_test(iq4-nl-vulkan tests/iq4_nl_vulkan.cpp LINK llmx-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    llmx_test(backend-vulkan tests/backend_vulkan.cpp LINK llmx-vulkan)
    # Its write-set check reads each kernel's shader, the source every shader and variant entry names, as "name=source,...".
    # The list is a generated header of one literal an entry, since MSVC refuses a single string literal past 16 KB.
    set(sources "")
    foreach(entry IN LISTS LLMX_VK_MODULES)
        string(REPLACE "=" ";" parts ${entry})
        list(GET parts 0 shader)
        set(source ${shader})
        list(LENGTH parts nparts)
        if(nparts EQUAL 3)
            list(GET parts 1 source)
        endif()
        string(APPEND sources " \\\n    \"${shader}=${source},\"")
    endforeach()
    file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan_shader_sources.hpp
        CONTENT "// Generated by cmake/tests.cmake: each kernel's shader source as name=source, one literal an entry.\n#pragma once\n#define LLMX_VK_SHADER_SOURCES \"\"${sources}\n")
    target_compile_definitions(llmx-backend-vulkan-test PRIVATE LLMX_VK_SHADER_DIR="${LLMX_VK_SHADER_DIR}")
    # A driver that runs no kernel and lists the bindings off a storage offset alignment, so a runner without a device checks them; the loader's name is searched in LD_LIBRARY_PATH.
    if(UNIX AND NOT APPLE)
        add_library(llmx-vulkan-recorder SHARED tests/vulkan_recorder.cpp)
        add_dependencies(llmx-vulkan-recorder llmx-vulkan-shaders)
        target_include_directories(llmx-vulkan-recorder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${LLMX_VULKAN_INCLUDE_DIR})
        set_target_properties(llmx-vulkan-recorder PROPERTIES OUTPUT_NAME vulkan SOVERSION 1 CXX_VISIBILITY_PRESET hidden LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/vulkan-recorder)
        list(APPEND LLMX_TARGETS llmx-vulkan-recorder)
        if(Python3_Interpreter_FOUND)
            add_test(NAME vulkan-offsets COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan_offsets.py $<TARGET_FILE:llmx> $<TARGET_FILE_DIR:llmx-vulkan-recorder>)
            set_tests_properties(vulkan-offsets PROPERTIES TIMEOUT 600)
        else()
            llmx_python_missing(vulkan-offsets)
        endif()
    endif()
    # Includes the private implementation to read what a launch binds and to run kernels' own and shifted modules on a software device.
    add_executable(llmx-vulkan-placed-test tests/vulkan_placed.cpp)
    add_dependencies(llmx-vulkan-placed-test llmx-vulkan-shaders)
    target_include_directories(llmx-vulkan-placed-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${LLMX_VULKAN_INCLUDE_DIR})
    target_link_libraries(llmx-vulkan-placed-test PRIVATE ${CMAKE_DL_LIBS})
    list(APPEND LLMX_TARGETS llmx-vulkan-placed-test)
    add_test(NAME vulkan-placed COMMAND llmx-vulkan-placed-test)
    set_tests_properties(vulkan-placed PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    if(TARGET llmx-vulkan-recorder)
        add_test(NAME vulkan-placed-bindings COMMAND llmx-vulkan-placed-test --bindings)
        set_tests_properties(vulkan-placed-bindings PROPERTIES TIMEOUT 120 ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:llmx-vulkan-recorder>;LLMX_RECORD_ALIGNMENT=4")
    endif()
    # It checks millions of kernel outputs against the CPU backend, so it gets the longest timeout.
    set_tests_properties(backend-vulkan PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
    if(Python3_Interpreter_FOUND)
        add_test(NAME vulkan-write-sets COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan_write_sets.py $<TARGET_FILE:llmx-backend-vulkan-test> ${LLMX_VK_SHADER_DIR})
        set_tests_properties(vulkan-write-sets PROPERTIES TIMEOUT 60)
    else()
        llmx_python_missing(vulkan-write-sets)
    endif()
    # Includes the private implementation to inject resource failures without runtime hooks.
    llmx_test(vulkan-lifetime tests/vulkan_buffer.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} ARGS --queue)
    add_dependencies(llmx-vulkan-lifetime-test llmx-vulkan-shaders)
    add_test(NAME vulkan-buffer COMMAND llmx-vulkan-lifetime-test)
    add_test(NAME vulkan-float-controls COMMAND llmx-vulkan-lifetime-test --float-controls)
    set_tests_properties(vulkan-float-controls PROPERTIES TIMEOUT 30)
    add_test(NAME vulkan-float-controls-device COMMAND llmx-vulkan-lifetime-test --float-controls-device)
    set_tests_properties(vulkan-float-controls-device PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_test(NAME vulkan-scratch COMMAND llmx-vulkan-lifetime-test --scratch)
    set_tests_properties(vulkan-buffer vulkan-lifetime PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    # Its cost is the driver compiling every pipeline, which it does on every usable CPU: serially that took 130 s on the Radeon VII's Windows driver and past 300 s on a two-core RTX 3060 host.
    set_tests_properties(vulkan-scratch PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # Reads the private packed activation buffers, before consumer float arithmetic can flush them.
    llmx_test(vulkan-quantization tests/vulkan_quantization.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_dependencies(llmx-vulkan-quantization-test llmx-vulkan-shaders)
    # Includes the private implementation to drive the indexer's kernels on chosen inputs.
    llmx_test(vulkan-index tests/vulkan_index.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_dependencies(llmx-vulkan-index-test llmx-vulkan-shaders)
    # Includes the private implementation to lower the device's workgroup counts and to read every dispatch and every module's later pieces.
    llmx_test(vulkan-dispatch tests/vulkan_dispatch.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_dependencies(llmx-vulkan-dispatch-test llmx-vulkan-shaders)
    add_test(NAME vulkan-dispatch-modules COMMAND llmx-vulkan-dispatch-test --modules)
    set_tests_properties(vulkan-dispatch-modules PROPERTIES TIMEOUT 60)
    # Includes the private implementation to drive a tensor group's sum kernel on one device.
    llmx_test(vulkan-sum tests/vulkan_sum.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_dependencies(llmx-vulkan-sum-test llmx-vulkan-shaders)
    # Not a test: times the routed expert projections against dense matmuls of the same bytes.
    llmx_program(llmx-moe-kernel-bench tools/moe_kernel_bench.cpp LINK llmx-vulkan)
    # Not a test: the device queries and handoff timings of phase 0 in docs/MULTI-DEVICE.md, on the loader alone.
    # Its exchange's kernels, in tools/shaders and not among the backend's: plain for the sync-file exchange, and with the Vulkan memory model at device and queue-family scope for the flag wait.
    # Optimized, so the build validates every module; the memory model variants ask for the Vulkan memory model by pragma, which makes glslang declare the device-scope capability their atomics need.
    set(LLMX_HANDOFF_SPV)
    foreach(entry exchange_send exchange_sum
                  exchange_send_dev=exchange_send=LLMX_SCOPE=gl_ScopeDevice exchange_flag_dev=exchange_flag=LLMX_SCOPE=gl_ScopeDevice
                  exchange_spin_dev=exchange_spin=LLMX_SCOPE=gl_ScopeDevice exchange_sum_dev=exchange_sum=LLMX_SCOPE=gl_ScopeDevice
                  exchange_send_qf=exchange_send=LLMX_SCOPE=gl_ScopeQueueFamily exchange_flag_qf=exchange_flag=LLMX_SCOPE=gl_ScopeQueueFamily
                  exchange_spin_qf=exchange_spin=LLMX_SCOPE=gl_ScopeQueueFamily exchange_sum_qf=exchange_sum=LLMX_SCOPE=gl_ScopeQueueFamily)
        string(REPLACE "=" ";" parts ${entry})
        list(GET parts 0 shader)
        set(source ${shader})
        set(define)
        list(LENGTH parts nparts)
        if(nparts EQUAL 4)
            list(GET parts 1 source)
            list(GET parts 3 scope)
            set(define -DLLMX_MM -DLLMX_SCOPE=${scope})
        endif()
        set(spv ${CMAKE_CURRENT_BINARY_DIR}/generated/handoff/${shader}.inc)
        add_custom_command(OUTPUT ${spv}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/handoff
            COMMAND ${LLMX_GLSLC} -fshader-stage=compute --target-env=vulkan1.2 -O -mfmt=num ${define} -o ${spv} ${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/${source}.comp
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/${source}.comp ${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/exchange.glsl
            COMMENT "glslc ${shader}")
        list(APPEND LLMX_HANDOFF_SPV ${spv})
    endforeach()
    add_custom_target(llmx-vk-handoff-shaders DEPENDS ${LLMX_HANDOFF_SPV})
    llmx_program(llmx-vk-handoff tools/vulkan_handoff.cpp INCLUDE ${LLMX_VULKAN_INCLUDE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/generated/handoff LINK ${CMAKE_DL_LIBS})
    add_dependencies(llmx-vk-handoff llmx-vk-handoff-shaders)
    # Not a test: a split model's stage times, which the layer split's and the tensor split's models read.
    llmx_program(llmx-multi-device-bench tools/multi_device_bench.cpp LINK llmx-backends)
endif()

# Qwen4Exp support and its backend-level regression checks.
llmx_test(weight-rows tests/weight_rows.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/weight-rows-fixtures PROPERTIES TIMEOUT 120)

llmx_test(stream-ops tests/stream_ops.cpp LINK llmx-backends PROPERTIES TIMEOUT 60)

llmx_test(route-head tests/route_head.cpp INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/tests LINK llmx-backends PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)

llmx_test(dilated-conv tests/dilated_conv.cpp LINK llmx-backends PROPERTIES TIMEOUT 60)

llmx_test(kv-auxiliary tests/kv_auxiliary.cpp LINK llmx-backends PROPERTIES TIMEOUT 60)

llmx_test(kv-selection tests/kv_selection.cpp LINK llmx-backends ARGS --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json PROPERTIES TIMEOUT 120)

llmx_test(sparse-attention tests/sparse_attention.cpp LINK llmx-backends PROPERTIES TIMEOUT 120)

llmx_test(arch-qwen4exp tests/arch_qwen4exp.cpp ARGS --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json PROPERTIES TIMEOUT 30)

llmx_test(ngram-hash tests/ngram_hash.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/deepseek41_reference.json PROPERTIES TIMEOUT 30)

llmx_test(arch-inkling2 tests/arch_inkling2.cpp)
llmx_test(arch-nemochonk tests/arch_nemochonk.cpp)
llmx_test(nemochonk-ops tests/nemochonk_ops.cpp)
llmx_test(arch-sensenova-loop tests/arch_sensenova_loop.cpp)

llmx_test(arch-deepseek4 tests/arch_deepseek4.cpp LINK llmx-backends ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/deepseek41_reference.json PROPERTIES TIMEOUT 1800)

llmx_test(arch-minimax-m3 tests/arch_minimax_m3.cpp PROPERTIES TIMEOUT 30)

llmx_test(minimax-ops tests/minimax_ops.cpp PROPERTIES TIMEOUT 30)

llmx_test(inkling2-ops tests/inkling2_ops.cpp PROPERTIES TIMEOUT 30)

llmx_test(deepseek4-ops tests/deepseek4_ops.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/deepseek4_codecs.txt PROPERTIES TIMEOUT 60)

# It writes a history to disk and reads it back, which a busy disk holds up.
llmx_test(qwen4exp-mtp tests/qwen4exp_mtp.cpp LINK llmx-backends PROPERTIES TIMEOUT 900)

llmx_test(qwen4exp-dfly2 tests/qwen4exp_dfly2.cpp LINK llmx-backends ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_dfly2.txt PROPERTIES TIMEOUT 60)

llmx_test(qwen4exp-graph tests/qwen4exp_graph.cpp LINK llmx-backends ARGS --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json PROPERTIES TIMEOUT 60)

llmx_program(llmx-qwen4exp-model-test tests/qwen4exp_model.cpp LINK llmx-backends)

# Independent format, embedding and F32 product checks; model qualification is separate.
llmx_test(iq3-s tests/iq3_s.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-iq3-s-test PRIVATE llmx-vulkan)
    add_test(NAME iq3-s-vulkan COMMAND llmx-iq3-s-test --vulkan)
    set_tests_properties(iq3-s-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_test(iq2-s tests/iq2_s.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-iq2-s-test PRIVATE llmx-vulkan)
    add_test(NAME iq2-s-vulkan COMMAND llmx-iq2-s-test --vulkan)
    set_tests_properties(iq2-s-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_test(iq3-xxs tests/iq3_xxs.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-iq3-xxs-test PRIVATE llmx-vulkan)
    add_test(NAME iq3-xxs-vulkan COMMAND llmx-iq3-xxs-test --vulkan)
    set_tests_properties(iq3-xxs-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_test(iq2-small tests/iq2_small.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-iq2-small-test PRIVATE llmx-vulkan)
    add_test(NAME iq2-small-vulkan COMMAND llmx-iq2-small-test --vulkan)
    set_tests_properties(iq2-small-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_test(iq1 tests/iq1.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-iq1-test PRIVATE llmx-vulkan)
    add_test(NAME iq1-vulkan COMMAND llmx-iq1-test --vulkan)
    set_tests_properties(iq1-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_program(llmx-tq-test tests/tq.cpp)
add_test(NAME tq-format COMMAND llmx-tq-test)
set_tests_properties(tq-format PROPERTIES TIMEOUT 60)

llmx_test(low-bits tests/low_bits.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-low-bits-test PRIVATE llmx-vulkan)
    add_test(NAME low-bits-vulkan COMMAND llmx-low-bits-test --vulkan)
    set_tests_properties(low-bits-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llmx_test(weight-scales tests/weight_scales.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-weight-scales-test PRIVATE llmx-vulkan)
    add_test(NAME weight-scales-vulkan COMMAND llmx-weight-scales-test --vulkan)
    set_tests_properties(weight-scales-vulkan PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
endif()
llmx_test(model-weight-scales tests/model_weight_scales.cpp ARGS ${CMAKE_CURRENT_BINARY_DIR}/weight-scales-fixture.gguf PROPERTIES TIMEOUT 60)
llmx_test(nvfp4 tests/nvfp4.cpp PROPERTIES TIMEOUT 60)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-nvfp4-test PRIVATE llmx-vulkan)
    add_test(NAME nvfp4-vulkan COMMAND llmx-nvfp4-test --vulkan)
    set_tests_properties(nvfp4-vulkan PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

# The arithmetic port.h's CUDA mappings share with the host, against models of the AMD and NVIDIA instructions; it needs no toolkit.
llmx_test(gpu-port tests/gpu_port.cpp PROPERTIES TIMEOUT 60)
# The shared GPU host core over a fake Api: buffers, tickets, a refused call and every resource released, with no device.
llmx_test(gpu-core tests/gpu_core.cpp PROPERTIES TIMEOUT 60)
# Its checks wait out the limits on copies that never end, about 140 s whatever the machine, so they run beside the rest.
add_test(NAME gpu-core-copies COMMAND llmx-gpu-core-test copies)
set_tests_properties(gpu-core-copies PROPERTIES TIMEOUT 300)
add_test(NAME gpu-core-host-ring COMMAND llmx-gpu-core-test host-ring)
set_tests_properties(gpu-core-host-ring PROPERTIES TIMEOUT 120)

if(LLMX_HAS_BACKEND_CUDA)
    # The driver call table against the toolkit's stub driver and a library without the calls, then the installed driver if any; it needs no device.
    find_library(LLMX_CUDA_STUB cuda HINTS $ENV{CUDA_PATH}/lib64/stubs /usr/local/cuda/lib64/stubs NO_DEFAULT_PATH)
    llmx_test(cuda-driver tests/cuda_driver.cpp INCLUDE ${LLMX_CUDA_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} ARGS ${LLMX_CUDA_STUB} PROPERTIES TIMEOUT 60)
    # The fatbins' targets, the F32 matmul's FFMA, no flush to zero and no unlisted spill, read from the build without a device.
    find_program(LLMX_CUOBJDUMP cuobjdump HINTS $ENV{CUDA_PATH}/bin /usr/local/cuda/bin)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cuda-sass COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_sass.py ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda ${LLMX_CUOBJDUMP} "${LLMX_CUDA_ARCHS}")
        set_tests_properties(cuda-sass PROPERTIES TIMEOUT 1800 PROCESSORS 4)
    else()
        llmx_python_missing(cuda-sass)
    endif()
    # Device facts, buffers, a refused allocation, the F32 matmul and the F16 class's twin products against the CPU backend on cuda:0; it exits 77 without a driver or device.
    llmx_test(backend-cuda tests/backend_cuda.cpp INCLUDE ${LLMX_CUDA_INCLUDE_DIR} LINK llmx-backends PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
endif()
if(LLMX_HAS_BACKEND_ROCM)
    # The HIP runtime opened at run time and a device's memory round trip; it needs a ROCm device and exits 77 without one.
    llmx_test(rocm-runtime tests/rocm_runtime.cpp INCLUDE ${LLMX_HIP_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK llmx-rocm)
    target_compile_definitions(llmx-rocm-runtime-test PRIVATE __HIP_PLATFORM_AMD__)
    # A server's first HIP call comes while the process has one thread, read by a runtime library without a device, so it needs no card (docs/ROCM.md, First call).
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_library(llmx-fake-hip SHARED tests/fake_hip.cpp)
        target_include_directories(llmx-fake-hip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${LLMX_HIP_INCLUDE_DIR})
        target_compile_definitions(llmx-fake-hip PRIVATE __HIP_PLATFORM_AMD__)
        target_link_libraries(llmx-fake-hip PRIVATE ${CMAKE_DL_LIBS})
        set_target_properties(llmx-fake-hip PROPERTIES OUTPUT_NAME amdhip64 LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake-hip)
        list(APPEND LLMX_TARGETS llmx-fake-hip)
        add_test(NAME hip-first-call COMMAND llmx serve ${CMAKE_CURRENT_SOURCE_DIR}/README.md --host 127.0.0.1 --port 0 --no-auth --device rocm:0)
        set_tests_properties(hip-first-call PROPERTIES TIMEOUT 60 ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fake-hip" PASS_REGULAR_EXPRESSION "hipInit on 1 thread[^s]"
            REQUIRED_FILES ${CMAKE_CURRENT_BINARY_DIR}/fake-hip/libamdhip64.so)
        # The places kept for a hardware queue's watches, over a model of ROCr's list, so it needs no card (docs/ROCM.md, Queue watches).
        llmx_test(rocm-watches tests/rocm_watches.cpp INCLUDE ${LLMX_HIP_INCLUDE_DIR} LINK ${CMAKE_DL_LIBS} PROPERTIES TIMEOUT 60)
        target_compile_definitions(llmx-rocm-watches-test PRIVATE __HIP_PLATFORM_AMD__)
    endif()
endif()
if(LLMX_HAS_BACKEND_ROCM)
    # The ROCm backend's buffers, tickets, refusals and F32 ops against the CPU backend; it needs a ROCm device and exits 77 without one.
    # Its full run took 400 s on one MI50 with 4 CPUs once its host references ran on threads (2026-11-22), 970 s before, so its limit stays at 1200 s.
    llmx_test(backend-rocm tests/backend_rocm.cpp INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/tests ${LLMX_HIP_INCLUDE_DIR} LINK llmx-rocm PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)
    target_compile_definitions(llmx-backend-rocm-test PRIVATE __HIP_PLATFORM_AMD__)
    if(LLMX_ROCM_SET)
        target_compile_definitions(llmx-backend-rocm-test PRIVATE LLMX_ROCM_SET_MODULE)
    endif()
    add_test(NAME backend-rocm-sixteen COMMAND llmx-backend-rocm-test sixteen)
    set_tests_properties(backend-rocm-sixteen PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_test(NAME backend-rocm-queues COMMAND llmx-backend-rocm-test queues)
    set_tests_properties(backend-rocm-queues PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_test(NAME backend-rocm-queues-no-engine COMMAND llmx-backend-rocm-test queues)
    set_tests_properties(backend-rocm-queues-no-engine PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 ENVIRONMENT HSA_ENABLE_SDMA=0)
    add_test(NAME backend-rocm-land-no-engine COMMAND llmx-backend-rocm-test land)
    set_tests_properties(backend-rocm-land-no-engine PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 ENVIRONMENT HSA_ENABLE_SDMA=0)
    add_test(NAME backend-rocm-stream-trial COMMAND llmx-backend-rocm-test stream_trial)
    set_tests_properties(backend-rocm-stream-trial PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 ENVIRONMENT HSA_ENABLE_SDMA=0)
    add_test(NAME backend-rocm-ring COMMAND llmx-backend-rocm-test ring)
    set_tests_properties(backend-rocm-ring PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_test(NAME backend-rocm-scratch COMMAND llmx-backend-rocm-test scratch)
    set_tests_properties(backend-rocm-scratch PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    add_test(NAME backend-rocm-order COMMAND llmx-backend-rocm-test order)
    set_tests_properties(backend-rocm-order PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    # Each claims every card as a tensor group's, so two at once would refuse each other.
    set_tests_properties(backend-rocm backend-rocm-sixteen backend-rocm-queues backend-rocm-queues-no-engine backend-rocm-land-no-engine backend-rocm-ring backend-rocm-scratch backend-rocm-order PROPERTIES RESOURCE_LOCK llmx-rocm)
    # The code objects as built, read without a device: delta_step's code prefetch stays inside the kernel and the draws flush twice on each checked target the build holds.
    get_filename_component(LLMX_HIP_LLVM_BIN ${LLMX_HIP_CLANG} DIRECTORY)
    if(NOT Python3_Interpreter_FOUND)
        llmx_python_missing(rocm-isa)
    else()
        add_test(NAME rocm-isa COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/rocm_isa.py ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm ${LLMX_HIP_LLVM_BIN})
        set_tests_properties(rocm-isa PROPERTIES TIMEOUT 1200 PROCESSORS 4 SKIP_RETURN_CODE 77)
    endif()
    if("gfx906" IN_LIST LLMX_ROCM_ARCHS AND NOT Python3_Interpreter_FOUND)
        llmx_python_missing(rocm-isa-loops)
    elseif("gfx906" IN_LIST LLMX_ROCM_ARCHS)
        add_test(NAME rocm-isa-loops COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/rocm_isa_loops.py ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm ${LLMX_HIP_LLVM_BIN} ${LLMX_GPU_KERNEL_DIR})
        set_tests_properties(rocm-isa-loops PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
endif()

# The tests whose --device takes a GPU, each on the first device of each backend built; one lock a backend keeps `ctest -j` from running two on one card.
if(LLMX_HAS_BACKEND_VULKAN)
    add_test(NAME kv-selection-vulkan COMMAND llmx-kv-selection-test --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json --device vulkan:0)
    add_test(NAME sparse-attention-vulkan COMMAND llmx-sparse-attention-test --device vulkan:0)
    add_test(NAME stream-ops-vulkan COMMAND llmx-stream-ops-test --device vulkan:0)
    add_test(NAME dilated-conv-vulkan COMMAND llmx-dilated-conv-test --device vulkan:0)
    add_test(NAME kv-auxiliary-vulkan COMMAND llmx-kv-auxiliary-test --device vulkan:0)
    add_test(NAME qwen4exp-mtp-vulkan COMMAND llmx-qwen4exp-mtp-test --device vulkan:0)
    add_test(NAME qwen4exp-graph-vulkan COMMAND llmx-qwen4exp-graph-test --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json --device vulkan:0)
    add_test(NAME server-spec-vulkan COMMAND llmx-server-spec-test --flash-only --device vulkan:0)
    set_tests_properties(kv-selection-vulkan sparse-attention-vulkan stream-ops-vulkan dilated-conv-vulkan kv-auxiliary-vulkan qwen4exp-mtp-vulkan qwen4exp-graph-vulkan server-spec-vulkan
        PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK llmx-vulkan)
    # These write to a disk store, whose waits last five minutes (tests/waits.hpp).
    set_tests_properties(qwen4exp-mtp-vulkan server-spec-vulkan PROPERTIES TIMEOUT 900)
endif()
if(LLMX_HAS_BACKEND_ROCM)
    # device_absent.hpp tells a missing device by the runtime's own error, whose header reads HIP's.
    foreach(name kv-selection sparse-attention stream-ops dilated-conv kv-auxiliary qwen4exp-mtp qwen4exp-graph server-spec route-head)
        target_include_directories(llmx-${name}-test PRIVATE ${LLMX_HIP_INCLUDE_DIR})
        target_compile_definitions(llmx-${name}-test PRIVATE __HIP_PLATFORM_AMD__)
    endforeach()
    add_test(NAME kv-selection-rocm COMMAND llmx-kv-selection-test --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json --device rocm:0)
    add_test(NAME sparse-attention-rocm COMMAND llmx-sparse-attention-test --device rocm:0)
    add_test(NAME stream-ops-rocm COMMAND llmx-stream-ops-test --device rocm:0)
    add_test(NAME dilated-conv-rocm COMMAND llmx-dilated-conv-test --device rocm:0)
    add_test(NAME kv-auxiliary-rocm COMMAND llmx-kv-auxiliary-test --device rocm:0)
    add_test(NAME qwen4exp-mtp-rocm COMMAND llmx-qwen4exp-mtp-test --device rocm:0)
    add_test(NAME qwen4exp-graph-rocm COMMAND llmx-qwen4exp-graph-test --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4exp_reference.json --device rocm:0)
    set_tests_properties(kv-selection-rocm sparse-attention-rocm stream-ops-rocm dilated-conv-rocm kv-auxiliary-rocm qwen4exp-mtp-rocm qwen4exp-graph-rocm
        PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK llmx-rocm)
    # These write to a disk store, whose waits last five minutes (tests/waits.hpp).
    set_tests_properties(qwen4exp-mtp-rocm PROPERTIES TIMEOUT 900)
endif()

# Which targets each compiled target was made to wait for, read as the build files are written, for the one that must wait for the build's identity.
if(Python3_Interpreter_FOUND)
    get_property(compiled DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    set(waits "")
    foreach(target IN LISTS compiled)
        get_target_property(target_kind ${target} TYPE)
        if(NOT target_kind MATCHES "UTILITY|INTERFACE_LIBRARY")
            string(APPEND waits "${target} $<JOIN:$<TARGET_PROPERTY:${target},MANUALLY_ADDED_DEPENDENCIES>, >\n")
        endif()
    endforeach()
    file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/target_waits.txt CONTENT "${waits}")
    add_test(NAME build-info-order COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_info_order.py ${CMAKE_CURRENT_BINARY_DIR}/generated/target_waits.txt)
    set_tests_properties(build-info-order PROPERTIES TIMEOUT 30)
else()
    llmx_python_missing(build-info-order)
endif()

# What a job that runs one part of the tests builds (docs/CI.md): `llmx-ctests` is every program CTest runs in a CPU build, whose names end in -test, and `llmx-suite` the binary and the programs the Python suite runs beside it.
# A program missing here fails its job, as a CTest that is not run or under the suite's --require-tools.
set(LLMX_CTESTS ${LLMX_TARGETS})
list(FILTER LLMX_CTESTS INCLUDE REGEX "-test$")
add_custom_target(llmx-ctests)
add_dependencies(llmx-ctests ${LLMX_CTESTS})
# hip-first-call starts the binary over a runtime library, and neither name ends in -test; without that library the test does not run.
if(TARGET llmx-fake-hip)
    add_dependencies(llmx-ctests llmx llmx-fake-hip)
endif()
add_custom_target(llmx-suite)
if(TARGET llmx-cli-cases)
    add_dependencies(llmx-suite llmx-cli-cases)
endif()
add_dependencies(llmx-suite llmx llmx-cpu-f32-check llmx-split-check llmx-encode-image llmx-decode-probe llmx-route-probe llmx-drafter-pack llmx-model-logits
    llmx-arch-deepseek4-test llmx-arch-inkling2-test llmx-arch-minimax-m3-test llmx-arch-nemochonk-test llmx-arch-qwen4exp-test llmx-qwen4exp-model-test llmx-server-passes-cpu-test llmx-server-spec-test)
# With llmx-suite, every program of the build: each CTest program, and each program llmx-suite leaves out.
get_target_property(LLMX_SUITE llmx-suite MANUALLY_ADDED_DEPENDENCIES)
set(LLMX_OUTSIDE_SUITE ${LLMX_TARGETS})
list(REMOVE_ITEM LLMX_OUTSIDE_SUITE ${LLMX_SUITE})
add_custom_target(llmx-outside-suite)
add_dependencies(llmx-outside-suite llmx-ctests ${LLMX_OUTSIDE_SUITE})
