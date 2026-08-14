cmake_minimum_required(VERSION 3.20)
project(armmoe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ARMMOE_WITH_LLAMA "Link ArmMoE against third_party/llama.cpp" OFF)

set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)

if(ARMMOE_WITH_LLAMA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
  add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)
endif()

add_library(armmoe_native
  native/arm_info.cpp
  native/arm_dotbench.cpp
  native/expert_cache.cpp
  native/expert_file_reader.cpp
  native/expert_index.cpp
  native/moe_callback.cpp
  native/moe_architecture.cpp
  native/moe_pager.cpp
  native/physical_expert_cache.cpp
  native/physical_streamer.cpp
  native/runtime.cpp
  native/telemetry.cpp
  native/virtual_memory.cpp
)
target_include_directories(armmoe_native PUBLIC native)
if(TARGET llama)
  target_link_libraries(armmoe_native PUBLIC llama)
  target_compile_definitions(armmoe_native PUBLIC ARMMOE_WITH_LLAMA=1)
  target_include_directories(armmoe_native PRIVATE third_party/llama.cpp/src)
endif()

add_executable(armmoe-cli native/main.cpp)
target_link_libraries(armmoe-cli PRIVATE armmoe_native)

enable_testing()
add_executable(test_expert_cache tests/test_expert_cache.cpp)
target_link_libraries(test_expert_cache PRIVATE armmoe_native)
add_test(NAME test_expert_cache COMMAND test_expert_cache)

add_executable(test_expert_index tests/test_expert_index.cpp)
target_link_libraries(test_expert_index PRIVATE armmoe_native)
add_test(NAME test_expert_index COMMAND test_expert_index)

add_executable(test_moe_architecture tests/test_moe_architecture.cpp)
target_link_libraries(test_moe_architecture PRIVATE armmoe_native)
add_test(NAME test_moe_architecture COMMAND test_moe_architecture)

add_executable(test_runtime_options tests/test_runtime_options.cpp)
target_link_libraries(test_runtime_options PRIVATE armmoe_native)
add_test(NAME test_runtime_options COMMAND test_runtime_options)

add_executable(test_runtime_telemetry tests/test_runtime_telemetry.cpp)
target_link_libraries(test_runtime_telemetry PRIVATE armmoe_native)
add_test(NAME test_runtime_telemetry COMMAND test_runtime_telemetry)

add_executable(test_arm_dotbench tests/test_arm_dotbench.cpp)
target_link_libraries(test_arm_dotbench PRIVATE armmoe_native)
add_test(NAME test_arm_dotbench COMMAND test_arm_dotbench)

add_executable(test_virtual_memory tests/test_virtual_memory.cpp)
target_link_libraries(test_virtual_memory PRIVATE armmoe_native)
add_test(NAME test_virtual_memory COMMAND test_virtual_memory)

add_executable(test_expert_file_reader tests/test_expert_file_reader.cpp)
target_link_libraries(test_expert_file_reader PRIVATE armmoe_native)
add_test(NAME test_expert_file_reader COMMAND test_expert_file_reader)

add_executable(test_physical_expert_cache tests/test_physical_expert_cache.cpp)
target_link_libraries(test_physical_expert_cache PRIVATE armmoe_native)
add_test(NAME test_physical_expert_cache COMMAND test_physical_expert_cache)
