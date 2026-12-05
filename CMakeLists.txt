# ----------------------------------------------------------------------------------------------------------------------
# general_binary: the header-only C++ implementation and its test-vector runner.
#
# As a subproject, link the INTERFACE target general_binary::general_binary. At top level,
# cmake -S . -B build && cmake --build build && ctest --test-dir build runs vectors/cases.txt against the header.
# ----------------------------------------------------------------------------------------------------------------------
# Author          : Maks Kliczkowski
# File            : CMakeLists.txt
# ----------------------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.23)
project(general_binary VERSION 0.1.0 LANGUAGES CXX)

add_library(general_binary INTERFACE)
add_library(general_binary::general_binary ALIAS general_binary)
target_include_directories(general_binary INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(general_binary INTERFACE cxx_std_20)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    enable_testing()
    add_executable(general_binary_vectors cpp/tests/vectors.cpp)
    target_link_libraries(general_binary_vectors PRIVATE general_binary)
    target_compile_options(general_binary_vectors PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME vectors COMMAND general_binary_vectors ${CMAKE_CURRENT_SOURCE_DIR}/vectors/cases.txt)
endif()

# ----------------------------------------------------------------------------------------------------------------------
#! EOF
# ----------------------------------------------------------------------------------------------------------------------
