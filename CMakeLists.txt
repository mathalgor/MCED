cmake_minimum_required(VERSION 3.18)
project(mced_multicanny LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.9
    COMPONENTS Interpreter Development.Module
    REQUIRED)

# Locate nanobind via its installed Python package (pulled in by
# scikit-build-core from pyproject.toml build-requires).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

find_package(OpenCV REQUIRED COMPONENTS core imgproc)

nanobind_add_module(_multicanny
    NB_STATIC
    cpp/bindings.cpp
    cpp/Canny.cpp
    cpp/Canny.h
)

target_link_libraries(_multicanny PRIVATE ${OpenCV_LIBS})
target_include_directories(_multicanny PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    cpp)

install(TARGETS _multicanny LIBRARY DESTINATION mced)
