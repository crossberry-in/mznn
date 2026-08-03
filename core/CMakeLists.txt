cmake_minimum_required(VERSION 3.14)
project(mznn_core VERSION 2.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(mznn SHARED
    src/c_api.cpp
)

target_include_directories(mznn PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set_target_properties(mznn PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    add_executable(mznn_test tests/test_core.cpp)
    target_link_libraries(mznn_test PRIVATE mznn)
    add_test(NAME core COMMAND mznn_test)
endif()
