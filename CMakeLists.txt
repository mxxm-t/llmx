cmake_minimum_required(VERSION 3.16)
project(llmx VERSION 0.3.0 LANGUAGES CXX)

# llmx: a dependency-free GGUF runtime, built on Windows, Linux and macOS.
# The CPU backend is always built; the Vulkan backend is opt-in through LLMX_HAS_BACKEND_VULKAN and needs its SDK, the ROCm backend through LLMX_HAS_BACKEND_ROCM, on Linux or Windows, with the ROCm SDK, and the CUDA backend through LLMX_HAS_BACKEND_CUDA, on Linux, with the CUDA toolkit.
# Split mode and node count are runtime parameters, not build options.

option(LLMX_HAS_BACKEND_VULKAN "Build the Vulkan backend" OFF)
option(LLMX_HAS_BACKEND_ROCM "Build the ROCm backend (Linux, Windows)" OFF)
option(LLMX_HAS_BACKEND_CUDA "Build the CUDA backend (Linux)" OFF)
option(LLMX_NIGHTLY "Mark the build identifier as a nightly build of its commit (docs/RELEASE.md)" OFF)

add_executable(llmx
    src/cli/main.cpp
)

target_include_directories(llmx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Generate config.hpp into the build tree from cmake/llmx-config.hpp.in, with the release version and the Vulkan backend flag as 0/1; the committed src/config.hpp is the fallback for plain build.bat.
if(LLMX_HAS_BACKEND_VULKAN)
    set(LLMX_BACKEND_VULKAN_FLAG 1)
else()
    set(LLMX_BACKEND_VULKAN_FLAG 0)
endif()
if(LLMX_HAS_BACKEND_ROCM)
    set(LLMX_BACKEND_ROCM_FLAG 1)
else()
    set(LLMX_BACKEND_ROCM_FLAG 0)
endif()
if(LLMX_HAS_BACKEND_CUDA)
    set(LLMX_BACKEND_CUDA_FLAG 1)
else()
    set(LLMX_BACKEND_CUDA_FLAG 0)
endif()
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/llmx-config.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/generated/config.hpp
    @ONLY
)

# What the build identifier carries beyond the revision, for the disk tier's identity (docs/design/DISK-TIER.md, The entry file): the compiler, the flags of the configuration built and the shader compiler.
set(LLMX_GLSLC_VERSION "")
if(LLMX_HAS_BACKEND_VULKAN)
    find_program(LLMX_GLSLC glslc HINTS $ENV{VULKAN_SDK}/Bin $ENV{VULKAN_SDK}/bin)
    if(LLMX_GLSLC)
        execute_process(COMMAND ${LLMX_GLSLC} --version OUTPUT_VARIABLE LLMX_GLSLC_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        string(REGEX REPLACE "[\r\n]+" ", " LLMX_GLSLC_VERSION "${LLMX_GLSLC_VERSION}")
    endif()
endif()
add_custom_target(llmx-build-info
    COMMAND ${CMAKE_COMMAND}
        "-DSOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
        "-DBUILD_CONFIG=$<CONFIG>"
        "-DCXX_FLAGS=${CMAKE_CXX_FLAGS}"
        "-DCXX_FLAGS_DEBUG=${CMAKE_CXX_FLAGS_DEBUG}"
        "-DCXX_FLAGS_RELEASE=${CMAKE_CXX_FLAGS_RELEASE}"
        "-DCXX_FLAGS_RELWITHDEBINFO=${CMAKE_CXX_FLAGS_RELWITHDEBINFO}"
        "-DCXX_FLAGS_MINSIZEREL=${CMAKE_CXX_FLAGS_MINSIZEREL}"
        "-DVULKAN=${LLMX_BACKEND_VULKAN_FLAG}"
        "-DIPO=${CMAKE_INTERPROCEDURAL_OPTIMIZATION}"
        "-DGLSLC_VERSION=${LLMX_GLSLC_VERSION}"
        "-DNIGHTLY=${LLMX_NIGHTLY}"
        "-DOUTPUT_FILE=${CMAKE_CURRENT_BINARY_DIR}/generated/llmx-build-info.hpp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/generated/llmx-build-info.hpp"
    VERBATIM
)

# The one unit that holds the build's identity (src/core/build_id.hpp), so a new commit compiles it alone; every target links it.
add_library(llmx-build-id STATIC src/core/build_id.cpp)
target_compile_features(llmx-build-id PRIVATE cxx_std_17)
target_include_directories(llmx-build-id PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_dependencies(llmx-build-id llmx-build-info)

# The Vulkan backend (docs/VULKAN.md): the SDK supplies the headers at build time and the loader is opened at run time, so nothing links against vulkan-1.
# One static library, so the CLI and the tests compile the device code once.
if(LLMX_HAS_BACKEND_VULKAN)
    # A build needs only the headers and the shader compiler; FindVulkan would insist on the library too.
    find_path(LLMX_VULKAN_INCLUDE_DIR vulkan/vulkan.h HINTS $ENV{VULKAN_SDK}/Include $ENV{VULKAN_SDK}/include)
    find_program(LLMX_GLSLC glslc HINTS $ENV{VULKAN_SDK}/Bin $ENV{VULKAN_SDK}/bin)
    if(NOT LLMX_VULKAN_INCLUDE_DIR OR NOT LLMX_GLSLC)
        message(FATAL_ERROR "LLMX_HAS_BACKEND_VULKAN needs vulkan/vulkan.h and glslc: install the Vulkan headers and shaderc, or set VULKAN_SDK")
    endif()
    # Shaders are GLSL in the tree, compiled to SPIR-V at build time and embedded as uint32_t arrays, so the binary carries its kernels.
    set(LLMX_VK_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/vulkan/shaders)
    # Shaders include shared files transitively; keep the full include set current when files are added.
    file(GLOB LLMX_VK_SHADER_INCLUDES CONFIGURE_DEPENDS "${LLMX_VK_SHADER_DIR}/*.glsl")
    include(cmake/vulkan_shaders.cmake)
    add_custom_target(llmx-vulkan-shaders DEPENDS ${LLMX_VK_SPV})
    add_library(llmx-vulkan STATIC src/backends/vulkan/vulkan_backend.cpp)
    add_dependencies(llmx-vulkan llmx-vulkan-shaders)
    # The generated directory comes first, so every target linking the backend reads the build's config.hpp and not the checked-in fallback.
    target_include_directories(llmx-vulkan
        PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated ${CMAKE_CURRENT_SOURCE_DIR}/src
        PRIVATE ${LLMX_VULKAN_INCLUDE_DIR})
    target_link_libraries(llmx-vulkan PUBLIC ${CMAKE_DL_LIBS})
endif()

# The shared GPU kernels (docs/src/backends-gpu.md), compiled by each GPU backend's own compiler.
set(LLMX_GPU_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/gpu/kernels)
# The headers the kernel sources include, on which each module's build depends: the kernels' own by directory, and those shared with the host by name, which the dead-code component holds to the includes (docs/TESTS.md).
file(GLOB LLMX_GPU_KERNEL_HEADERS CONFIGURE_DEPENDS "${LLMX_GPU_KERNEL_DIR}/*.h")
set(LLMX_GPU_SHARED_HEADERS core/fp16.hpp core/tanh.hpp quant/fp4.hpp quant/iq_signs.hpp quant/types.hpp
    quant/iq1.hpp quant/iq1_grid.inc quant/iq2_s.hpp quant/iq2_s_grid.inc quant/iq2_xs.hpp quant/iq2_xs_grid.inc
    quant/iq2_xxs.hpp quant/iq2_xxs_grid.inc quant/iq3_s.hpp quant/iq3_s_grid.inc quant/iq3_xxs.hpp quant/iq3_xxs_grid.inc)
list(TRANSFORM LLMX_GPU_SHARED_HEADERS PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/src/)
list(APPEND LLMX_GPU_KERNEL_HEADERS ${LLMX_GPU_SHARED_HEADERS})
include(cmake/embed_modules.cmake)
# The memory the build may take, in GiB: the machine's, or a container's lower limit, which sets how many GPU targets compile at once (docs/BUILD.md, GPU architectures).
cmake_host_system_information(RESULT LLMX_BUILD_MEMORY_MIB QUERY TOTAL_PHYSICAL_MEMORY)
foreach(limit_file /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes)
    if(EXISTS ${limit_file})
        file(READ ${limit_file} limit)
        string(STRIP "${limit}" limit)
        if(limit MATCHES "^[0-9]+$" AND limit LESS 1099511627776)
            math(EXPR limit "${limit} / 1048576")
            if(limit LESS LLMX_BUILD_MEMORY_MIB)
                set(LLMX_BUILD_MEMORY_MIB ${limit})
            endif()
        endif()
    endif()
endforeach()
math(EXPR LLMX_BUILD_MEMORY_GIB "${LLMX_BUILD_MEMORY_MIB} / 1024")
# How many targets of one kernel file compile at once: one each, as far as the memory holds jobs of GIB_PER_JOB while both kernel files compile.
function(llmx_gpu_jobs out count gib_per_job)
    math(EXPR jobs "${LLMX_BUILD_MEMORY_GIB} / (2 * ${gib_per_job})")
    if(jobs LESS 1)
        set(jobs 1)
    elseif(jobs GREATER count)
        set(jobs ${count})
    endif()
    set(${out} ${jobs} PARENT_SCOPE)
endfunction()

# The ROCm backend (docs/ROCM.md): the SDK supplies the headers and the compiler at build time and the HIP runtime is opened at run time, so nothing links against libamdhip64.
if(LLMX_HAS_BACKEND_ROCM)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT WIN32)
        message(FATAL_ERROR "LLMX_HAS_BACKEND_ROCM is Linux and Windows only")
    endif()
    # ROCM_PATH on Linux; on Windows HIP_PATH, which the HIP SDK installer and TheRock's rocm-sdk wheels both set (docs/BUILD.md).
    set(LLMX_HIP_ROOTS $ENV{ROCM_PATH})
    if(WIN32)
        file(TO_CMAKE_PATH "$ENV{HIP_PATH}" LLMX_HIP_ROOTS)
        # TheRock wheels without symlinks return _rocm_sdk_devel from rocm-sdk path --root,
        # while clang++, headers and bitcode sit in the sibling _rocm_sdk_core directory.
        foreach(root IN LISTS LLMX_HIP_ROOTS)
            if(EXISTS "${root}/../_rocm_sdk_core")
                list(APPEND LLMX_HIP_ROOTS "${root}/../_rocm_sdk_core")
            endif()
        endforeach()
    endif()
    list(TRANSFORM LLMX_HIP_ROOTS APPEND /include OUTPUT_VARIABLE LLMX_HIP_INCLUDE_HINTS)
    set(LLMX_HIP_CLANG_HINTS)
    foreach(root IN LISTS LLMX_HIP_ROOTS)
        list(APPEND LLMX_HIP_CLANG_HINTS ${root}/llvm/bin ${root}/lib/llvm/bin)
        # The HIP SDK installer keeps its clang++ in bin.
        if(WIN32)
            list(APPEND LLMX_HIP_CLANG_HINTS ${root}/bin)
        endif()
    endforeach()
    find_path(LLMX_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS ${LLMX_HIP_INCLUDE_HINTS} /opt/rocm/include)
    find_program(LLMX_HIP_CLANG clang++ HINTS ${LLMX_HIP_CLANG_HINTS} /opt/rocm/llvm/bin NO_DEFAULT_PATH)
    if(NOT LLMX_HIP_INCLUDE_DIR OR NOT LLMX_HIP_CLANG)
        message(FATAL_ERROR "LLMX_HAS_BACKEND_ROCM needs hip/hip_runtime_api.h and the ROCm clang++: install the ROCm SDK, or set ROCM_PATH (HIP_PATH on Windows)")
    endif()
    # Kernels are HIP in the tree, compiled to a code object for each listed target and linked in as bytes (llmx_embed_modules); only gfx906 is gated on hardware (docs/BUILD.md).
    # Windows lists the targets a Windows HIP runtime runs: no Instinct target has one, and gfx906 runs on the display driver's HIP 5 runtime (docs/ROCM.md, Windows).
    if(WIN32)
        set(LLMX_ROCM_DEFAULT_ARCHS "gfx906;gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201")
    else()
        set(LLMX_ROCM_DEFAULT_ARCHS "gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201")
    endif()
    set(LLMX_ROCM_ARCHS "${LLMX_ROCM_DEFAULT_ARCHS}" CACHE STRING "AMD GPU architectures the ROCm kernels are compiled for (docs/BUILD.md)")
    if(NOT LLMX_ROCM_ARCHS)
        message(FATAL_ERROR "LLMX_ROCM_ARCHS names no architecture")
    endif()
    list(TRANSFORM LLMX_ROCM_ARCHS PREPEND --offload-arch= OUTPUT_VARIABLE LLMX_ROCM_ARCH_FLAGS)
    # A target of the int16 kernels compiles in about 0.6 GB.
    list(LENGTH LLMX_ROCM_ARCHS LLMX_ROCM_ARCH_COUNT)
    llmx_gpu_jobs(LLMX_ROCM_JOBS ${LLMX_ROCM_ARCH_COUNT} 1)
    list(APPEND LLMX_ROCM_ARCH_FLAGS -parallel-jobs=${LLMX_ROCM_JOBS})
    # The compiler reads the SDK it was found with, never another HIP installed beside it.
    get_filename_component(LLMX_ROCM_ROOT ${LLMX_HIP_INCLUDE_DIR} DIRECTORY)
    # The Windows driver's HIP 5 runtime refuses gfx906 code objects past version 4 (docs/ROCM.md, Windows).
    set(LLMX_ROCM_WINDOWS_FLAGS)
    if(WIN32 AND "gfx906" IN_LIST LLMX_ROCM_ARCHS)
        set(LLMX_ROCM_WINDOWS_FLAGS -Xarch_gfx906 -mcode-object-version=4)
    endif()
    # The Windows runtime orders work only by the allocations a kernel takes as top-level pointers, so its kernels take the trailing slots the host fills (docs/src/backends-gpu.md, Seen allocations).
    if(WIN32)
        list(APPEND LLMX_ROCM_WINDOWS_FLAGS -DLLMX_SEEN_SLOTS)
    endif()
    # TheRock keeps the device libraries under lib/llvm, where --rocm-path does not look.
    if(WIN32)
        set(LLMX_HIP_BITCODE_HINTS ${LLMX_ROCM_ROOT}/amdgcn/bitcode ${LLMX_ROCM_ROOT}/lib/llvm/amdgcn/bitcode)
        foreach(root IN LISTS LLMX_HIP_ROOTS)
            list(APPEND LLMX_HIP_BITCODE_HINTS ${root}/amdgcn/bitcode ${root}/lib/llvm/amdgcn/bitcode)
        endforeach()
        find_path(LLMX_HIP_BITCODE_DIR ocml.bc HINTS ${LLMX_HIP_BITCODE_HINTS} NO_DEFAULT_PATH)
        if(LLMX_HIP_BITCODE_DIR)
            list(APPEND LLMX_ROCM_WINDOWS_FLAGS --rocm-device-lib-path=${LLMX_HIP_BITCODE_DIR})
        endif()
    endif()
    set(LLMX_ROCM_KERNELS f32 int16 route)
    set(LLMX_ROCM_OBJECTS)
    # Every kernel compiles without contraction, so a build of a body cannot fuse a product another build of it keeps apart; a fused multiply-add is written as fmaf (docs/src/backends-gpu.md).
    # Every kernel starts on a 4096-byte page of its own, so adding or removing one elsewhere does not move another within its page, which moved decode kernels' times (docs/ROCM.md).
    set(LLMX_HIP_FLAGS -x hip -std=c++17 -O3 -ffp-contract=off -falign-functions=4096 --rocm-path=${LLMX_ROCM_ROOT} --cuda-device-only ${LLMX_ROCM_WINDOWS_FLAGS})
    foreach(kernel IN LISTS LLMX_ROCM_KERNELS)
        set(bundle ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/${kernel}.hipfb)
        add_custom_command(OUTPUT ${bundle}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm
            COMMAND ${LLMX_HIP_CLANG} ${LLMX_HIP_FLAGS} ${LLMX_ROCM_ARCH_FLAGS}
                    -I${CMAKE_CURRENT_SOURCE_DIR}/src -c ${LLMX_GPU_KERNEL_DIR}/${kernel}.gpu -o ${bundle}
            DEPENDS ${LLMX_GPU_KERNEL_DIR}/${kernel}.gpu ${LLMX_GPU_KERNEL_HEADERS}
            COMMENT "hip ${kernel}"
            VERBATIM)
        list(APPEND LLMX_ROCM_OBJECTS ${bundle})
    endforeach()
    # The int16 kernels again, their products on the 16-bit integer dot, for gfx906 alone, the one target that has run them; a build without gfx906 has no such module, and a device it holds no code object for runs the plain module (docs/src/backends-gpu.md).
    set(LLMX_ROCM_MODULES llmx_rocm_f32_module ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/f32.hipfb llmx_rocm_int16_module ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/int16.hipfb)
    if("gfx906" IN_LIST LLMX_ROCM_ARCHS)
        # columns holds int16dot's row builds of a fixed cluster alone, so that they move no kernel of it.
        foreach(kernel IN ITEMS int16dot columns)
            set(columns)
            if(kernel STREQUAL columns)
                set(columns -DLLMX_COLUMNS)
            endif()
            set(bundle ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/${kernel}.hipfb)
            add_custom_command(OUTPUT ${bundle}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm
                COMMAND ${LLMX_HIP_CLANG} ${LLMX_HIP_FLAGS} --offload-arch=gfx906 -DLLMX_DOT16 ${columns}
                        -I${CMAKE_CURRENT_SOURCE_DIR}/src -c ${LLMX_GPU_KERNEL_DIR}/int16.gpu -o ${bundle}
                DEPENDS ${LLMX_GPU_KERNEL_DIR}/int16.gpu ${LLMX_GPU_KERNEL_HEADERS}
                COMMENT "hip ${kernel}"
                VERBATIM)
            list(APPEND LLMX_ROCM_OBJECTS ${bundle})
            list(APPEND LLMX_ROCM_MODULES llmx_rocm_${kernel}_module ${bundle})
        endforeach()
        # The fused step's builds of two types on the same dot, a module of their own, so that no kernel of the module above moves for them.
        set(bundle ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/step_pair.hipfb)
        add_custom_command(OUTPUT ${bundle}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm
            COMMAND ${LLMX_HIP_CLANG} ${LLMX_HIP_FLAGS} --offload-arch=gfx906 -DLLMX_DOT16
                    -I${CMAKE_CURRENT_SOURCE_DIR}/src -c ${LLMX_GPU_KERNEL_DIR}/step_pair.gpu -o ${bundle}
            DEPENDS ${LLMX_GPU_KERNEL_DIR}/step_pair.gpu ${LLMX_GPU_KERNEL_HEADERS}
            COMMENT "hip step_pair"
            VERBATIM)
        list(APPEND LLMX_ROCM_OBJECTS ${bundle})
    endif()
    # The kernels of wave64.gpu in 64-lane waves for the gfx12 targets alone, in place of their f32 module's 32-lane builds; a build without gfx12 has no such module (docs/src/backends-gpu.md).
    set(LLMX_ROCM_WAVE64_ARCHS ${LLMX_ROCM_ARCHS})
    list(FILTER LLMX_ROCM_WAVE64_ARCHS INCLUDE REGEX "^gfx12")
    if(LLMX_ROCM_WAVE64_ARCHS)
        list(TRANSFORM LLMX_ROCM_WAVE64_ARCHS PREPEND --offload-arch= OUTPUT_VARIABLE wave64_flags)
        set(bundle ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/wave64.hipfb)
        add_custom_command(OUTPUT ${bundle}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm
            COMMAND ${LLMX_HIP_CLANG} ${LLMX_HIP_FLAGS} ${wave64_flags} -mwavefrontsize64
                    -I${CMAKE_CURRENT_SOURCE_DIR}/src -c ${LLMX_GPU_KERNEL_DIR}/wave64.gpu -o ${bundle}
            DEPENDS ${LLMX_GPU_KERNEL_DIR}/wave64.gpu ${LLMX_GPU_KERNEL_HEADERS}
            COMMENT "hip wave64"
            VERBATIM)
        list(APPEND LLMX_ROCM_OBJECTS ${bundle})
        list(APPEND LLMX_ROCM_MODULES llmx_rocm_wave64_module ${bundle})
    endif()
    # The gfx906 kernel set (docs/src/backends-rocm.md), assembled for xnack- alone since its fetches are not replay safe; the Windows driver's runtime takes no code object of its version.
    # Its prompt tile and its Q4_K tiles are a bundle each, so that the tile's placement stays as it is.
    set(LLMX_ROCM_SET OFF)
    if("gfx906" IN_LIST LLMX_ROCM_ARCHS AND NOT WIN32)
        set(LLMX_ROCM_SET ON)
        function(llmx_rocm_assemble module name)
            get_filename_component(tools ${LLMX_HIP_CLANG} DIRECTORY)
            set(source ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/rocm/sets/gfx906/${name}.s)
            set(bundle ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/${module}.hipfb)
            add_custom_command(OUTPUT ${bundle}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm
                COMMAND ${LLMX_HIP_CLANG} -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx906:xnack- -nogpulib ${source} -o ${bundle}.co
                COMMAND ${tools}/clang-offload-bundler --type=o --bundle-align=4096 --targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx906:xnack-
                        --input=/dev/null --input=${bundle}.co --output=${bundle}
                DEPENDS ${source}
                COMMENT "assemble ${name}"
                VERBATIM)
            set(LLMX_ROCM_OBJECTS ${LLMX_ROCM_OBJECTS} ${bundle} PARENT_SCOPE)
            set(LLMX_ROCM_MODULES ${LLMX_ROCM_MODULES} llmx_rocm_${module}_module ${bundle} PARENT_SCOPE)
        endfunction()
        llmx_rocm_assemble(tile256 attention_tile256_gfx906)
        llmx_rocm_assemble(gfx906set q4_k_tile8_gfx906)
    endif()
    list(APPEND LLMX_ROCM_MODULES llmx_rocm_route_module ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/route.hipfb)
    if("gfx906" IN_LIST LLMX_ROCM_ARCHS)
        list(APPEND LLMX_ROCM_MODULES llmx_rocm_step_pair_module ${CMAKE_CURRENT_BINARY_DIR}/generated/rocm/step_pair.hipfb)
    endif()
    add_custom_target(llmx-rocm-kernels DEPENDS ${LLMX_ROCM_OBJECTS})
    add_library(llmx-rocm STATIC src/backends/rocm/rocm_backend.cpp)
    add_dependencies(llmx-rocm llmx-rocm-kernels)
    set(LLMX_EMBED_ASSEMBLER ${LLMX_HIP_CLANG})
    llmx_embed_modules(llmx-rocm rocm ${LLMX_ROCM_MODULES})
    if("gfx906" IN_LIST LLMX_ROCM_ARCHS)
        target_compile_definitions(llmx-rocm PRIVATE LLMX_ROCM_DOT_MODULE)
    endif()
    if(LLMX_ROCM_SET)
        target_compile_definitions(llmx-rocm PRIVATE LLMX_ROCM_SET_MODULE)
    endif()
    if(LLMX_ROCM_WAVE64_ARCHS)
        target_compile_definitions(llmx-rocm PRIVATE LLMX_ROCM_WAVE64_MODULE)
    endif()
    # The generated directory comes first, so the backend reads the build's config.hpp and its embedded kernels.
    target_include_directories(llmx-rocm
        PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated ${CMAKE_CURRENT_SOURCE_DIR}/src
        PRIVATE ${LLMX_HIP_INCLUDE_DIR})
    target_compile_definitions(llmx-rocm PRIVATE __HIP_PLATFORM_AMD__)
    target_link_libraries(llmx-rocm PUBLIC ${CMAKE_DL_LIBS})
endif()

# The CUDA backend (docs/CUDA.md): the toolkit supplies cuda.h and nvcc at build time and the driver is opened at run time, so nothing links against libcuda or the CUDA runtime.
if(LLMX_HAS_BACKEND_CUDA)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "LLMX_HAS_BACKEND_CUDA is Linux only")
    endif()
    find_program(LLMX_NVCC nvcc HINTS $ENV{CUDA_PATH}/bin /usr/local/cuda/bin)
    find_path(LLMX_CUDA_INCLUDE_DIR cuda.h HINTS $ENV{CUDA_PATH}/include /usr/local/cuda/include)
    if(NOT LLMX_NVCC OR NOT LLMX_CUDA_INCLUDE_DIR)
        message(FATAL_ERROR "LLMX_HAS_BACKEND_CUDA needs nvcc and cuda.h: install the CUDA toolkit 12.8 or newer, or set CUDA_PATH")
    endif()
    # SASS for every listed target; 12.8 is the first toolkit with sm_120, and 13.0 the first without sm_70, which the default then leaves out (docs/BUILD.md).
    execute_process(COMMAND ${LLMX_NVCC} --version OUTPUT_VARIABLE LLMX_NVCC_VERSION)
    string(REGEX MATCH "release ([0-9]+)[.]([0-9]+)" LLMX_NVCC_VERSION "${LLMX_NVCC_VERSION}")
    if(CMAKE_MATCH_1 LESS 12 OR (CMAKE_MATCH_1 EQUAL 12 AND CMAKE_MATCH_2 LESS 8))
        message(FATAL_ERROR "LLMX_HAS_BACKEND_CUDA needs the CUDA toolkit 12.8 or newer, found ${LLMX_NVCC_VERSION}")
    endif()
    if(CMAKE_MATCH_1 LESS 13)
        set(LLMX_CUDA_DEFAULT_ARCHS "70;75;80;86;89;90;100;120")
    else()
        set(LLMX_CUDA_DEFAULT_ARCHS "75;80;86;89;90;100;120")
    endif()
    set(LLMX_CUDA_ARCHS "${LLMX_CUDA_DEFAULT_ARCHS}" CACHE STRING "NVIDIA compute capabilities the CUDA kernels are compiled for, as 86 for sm_86 (docs/BUILD.md)")
    # PTX of the lowest listed target with the integer tensor cores (sm_80), else of the lowest, which later GPUs compile at load.
    set(LLMX_CUDA_PTX)
    set(LLMX_CUDA_PTX_TENSOR)
    foreach(a IN LISTS LLMX_CUDA_ARCHS)
        if(NOT a MATCHES "^[0-9]+$")
            message(FATAL_ERROR "LLMX_CUDA_ARCHS takes compute capabilities as numbers, such as 86 for sm_86, not ${a}")
        endif()
        if(NOT LLMX_CUDA_PTX OR a LESS LLMX_CUDA_PTX)
            set(LLMX_CUDA_PTX ${a})
        endif()
        if(a GREATER_EQUAL 80 AND (NOT LLMX_CUDA_PTX_TENSOR OR a LESS LLMX_CUDA_PTX_TENSOR))
            set(LLMX_CUDA_PTX_TENSOR ${a})
        endif()
    endforeach()
    if(LLMX_CUDA_PTX_TENSOR)
        set(LLMX_CUDA_PTX ${LLMX_CUDA_PTX_TENSOR})
    endif()
    # ptxas takes about 2.4 GB for a target of the int16 kernels.
    list(LENGTH LLMX_CUDA_ARCHS LLMX_CUDA_ARCH_COUNT)
    llmx_gpu_jobs(LLMX_CUDA_JOBS ${LLMX_CUDA_ARCH_COUNT} 3)
    if(NOT LLMX_CUDA_PTX)
        message(FATAL_ERROR "LLMX_CUDA_ARCHS names no compute capability")
    endif()
    set(LLMX_CUDA_OBJECTS)
    foreach(kernel f32 int16)
        set(fatbin ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda/${kernel}.fatbin)
        add_custom_command(OUTPUT ${fatbin} ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda/${kernel}.ptxas
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda
            COMMAND ${CMAKE_COMMAND} -DNVCC=${LLMX_NVCC} -DSRC=${LLMX_GPU_KERNEL_DIR}/${kernel}.gpu -DOUT=${fatbin}
                    -DREPORT=${CMAKE_CURRENT_BINARY_DIR}/generated/cuda/${kernel}.ptxas -DINCLUDE=${CMAKE_CURRENT_SOURCE_DIR}/src
                    "-DARCHS=${LLMX_CUDA_ARCHS}" -DPTX=${LLMX_CUDA_PTX} -DJOBS=${LLMX_CUDA_JOBS} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nvcc.cmake
            DEPENDS ${LLMX_GPU_KERNEL_DIR}/${kernel}.gpu ${LLMX_GPU_KERNEL_HEADERS}
                    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nvcc.cmake
            COMMENT "nvcc ${kernel}"
            VERBATIM)
        list(APPEND LLMX_CUDA_OBJECTS ${fatbin})
    endforeach()
    add_custom_target(llmx-cuda-kernels DEPENDS ${LLMX_CUDA_OBJECTS})
    add_library(llmx-cuda STATIC src/backends/cuda/cuda_backend.cpp)
    add_dependencies(llmx-cuda llmx-cuda-kernels)
    llmx_embed_modules(llmx-cuda cuda llmx_cuda_f32_module ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda/f32.fatbin llmx_cuda_int16_module ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda/int16.fatbin)
    target_include_directories(llmx-cuda
        PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated ${CMAKE_CURRENT_SOURCE_DIR}/src
        PRIVATE ${LLMX_CUDA_INCLUDE_DIR})
    target_link_libraries(llmx-cuda PUBLIC ${CMAKE_DL_LIBS})
endif()

# llmx-backends links every backend library the build has; llmx and each test or tool that reaches backends/devices.hpp link it.
add_library(llmx-backends INTERFACE)
if(LLMX_HAS_BACKEND_VULKAN)
    target_link_libraries(llmx-backends INTERFACE llmx-vulkan)
endif()
if(LLMX_HAS_BACKEND_ROCM)
    target_link_libraries(llmx-backends INTERFACE llmx-rocm)
endif()
if(LLMX_HAS_BACKEND_CUDA)
    target_link_libraries(llmx-backends INTERFACE llmx-cuda)
endif()
target_link_libraries(llmx PRIVATE llmx-backends)

include(CTest)
set(LLMX_TARGETS llmx)
if(LLMX_HAS_BACKEND_VULKAN)
    list(APPEND LLMX_TARGETS llmx-vulkan)
endif()
if(LLMX_HAS_BACKEND_ROCM)
    list(APPEND LLMX_TARGETS llmx-rocm)
endif()
if(LLMX_HAS_BACKEND_CUDA)
    list(APPEND LLMX_TARGETS llmx-cuda)
endif()
if(BUILD_TESTING)
    include(cmake/tests.cmake)
endif()

find_package(Threads REQUIRED)
foreach(target IN LISTS LLMX_TARGETS)
    # The x86 build requires AVX2/FMA/F16C, which the CPU kernels use with no runtime check; without them cpu_backend.hpp stops the compile.
    # /bigobj lifts COFF's section count for the one translation unit the runtime compiles in, changing the object format and not the code.
    if(MSVC)
        target_compile_options(${target} PRIVATE /std:c++17 /O2 /arch:AVX2 /bigobj)
        get_target_property(target_kind ${target} TYPE)
        if(target_kind STREQUAL "EXECUTABLE")
            target_sources(${target} PRIVATE cmake/windows.manifest)
        endif()
    else()
        # A multiply-add fuses only where the code writes an FMA, as under MSVC, so no build's bits rest on what its compiler version fuses (docs/BUILD.md).
        target_compile_options(${target} PRIVATE -std=c++17 -O3 -ffp-contract=off)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(${target} PRIVATE -mavx2 -mfma -mf16c)
        endif()
    endif()

    # An unused function of one translation unit, or an unused local, fails the build, since nothing reaches it (AGENTS.md, Dead code and stale docs).
    # So does an initializer that leaves out a struct's field with no default in the struct.
    # So does a narrowing conversion in braces, which GCC and MSVC (C4838) alone would only warn of and Clang refuses.
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /we4505 /we4838 /we4101 /we4189)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Werror=unused-function -Werror=unused-variable -Werror=unused-but-set-variable -Werror=missing-field-initializers -Werror=narrowing)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(${target} PRIVATE -Werror=unused-private-field)
        endif()
    endif()

    # The generated directory comes before every other, so each target reads the build's config.hpp and not the checked-in fallback in src/.
    target_include_directories(${target} BEFORE PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(${target} PRIVATE llmx-build-id Threads::Threads)
endforeach()
