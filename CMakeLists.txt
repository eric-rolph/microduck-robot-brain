cmake_minimum_required(VERSION 3.20)
project(microduck_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Explicit target architecture selector (prevents -march=native from overriding cross/RK3566 flags)
set(MICRODUCK_TARGET_ARCH "native" CACHE STRING "Target CPU arch: native | rk3566 | cm4 | cm5 | generic")
option(MICRODUCK_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(MSVC)
    add_compile_options(/O2 /W4 /permissive-)
    if(MICRODUCK_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
else()
    add_compile_options(-O3 -Wall -Wextra -Wpedantic -fno-omit-frame-pointer)
    if(MICRODUCK_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
    string(FIND "${CMAKE_CXX_FLAGS}" "-march=" _HAS_USER_MARCH)
    if(_HAS_USER_MARCH EQUAL -1)
        if(MICRODUCK_TARGET_ARCH STREQUAL "rk3566")
            add_compile_options(-march=armv8.2-a+fp16+dotprod -mtune=cortex-a55)
        elseif(MICRODUCK_TARGET_ARCH STREQUAL "cm4")
            add_compile_options(-march=armv8-a+crc -mtune=cortex-a72)
        elseif(MICRODUCK_TARGET_ARCH STREQUAL "cm5")
            add_compile_options(-march=armv8.2-a+crypto+dotprod -mtune=cortex-a76)
        elseif(MICRODUCK_TARGET_ARCH STREQUAL "native")
            add_compile_options(-march=native)
        endif()
    endif()
endif()

find_package(Threads REQUIRED)
if(UNIX AND NOT APPLE)
    find_library(LIBRT rt)
endif()

# ONNX Runtime C++ discovery (supports static/shared link OR dynamic ORT_API_MANUAL_INIT via bundled headers)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional root directory containing include/ and lib/ for ONNX Runtime C++")
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS
        "${ONNXRUNTIME_ROOT}/include"
        "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
        /usr/local/include/onnxruntime
        /usr/include/onnxruntime
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS
        "${ONNXRUNTIME_ROOT}/lib"
        /usr/local/lib
        /usr/lib
)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(robotd src/robotd_main.cpp)
target_link_libraries(robotd PRIVATE
    Threads::Threads
    $<$<BOOL:${LIBRT}>:${LIBRT}>
    $<$<BOOL:${UNIX}>:${CMAKE_DL_LIBS}>
)

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    message(STATUS "Microduck robotd: ONNX Runtime C++ linked (${ONNXRUNTIME_LIBRARY})")
    target_compile_definitions(robotd PRIVATE MICRODUCK_WITH_ONNXRUNTIME=1)
    target_include_directories(robotd PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(robotd PRIVATE "${ONNXRUNTIME_LIBRARY}")
elseif(ONNXRUNTIME_INCLUDE_DIR)
    message(STATUS "Microduck robotd: ONNX Runtime C++ dynamic-load mode enabled (${ONNXRUNTIME_INCLUDE_DIR})")
    target_compile_definitions(robotd PRIVATE MICRODUCK_WITH_ONNXRUNTIME=1 ORT_API_MANUAL_INIT=1)
    target_include_directories(robotd PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
else()
    message(STATUS "Microduck robotd: ONNX Runtime headers not found; portable fallback only")
endif()

add_executable(bt_bridge_node src/bt_bridge_node.cpp)
target_link_libraries(bt_bridge_node PRIVATE
    Threads::Threads
    $<$<BOOL:${LIBRT}>:${LIBRT}>
)

enable_testing()
add_executable(robotd_unit_tests tests/cpp/test_robotd_unit.cpp)
target_link_libraries(robotd_unit_tests PRIVATE
    Threads::Threads
    $<$<BOOL:${LIBRT}>:${LIBRT}>
    $<$<BOOL:${UNIX}>:${CMAKE_DL_LIBS}>
)
add_test(NAME robotd_unit_tests COMMAND robotd_unit_tests)

install(TARGETS robotd bt_bridge_node RUNTIME DESTINATION bin)
