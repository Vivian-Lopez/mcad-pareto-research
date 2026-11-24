cmake_minimum_required(VERSION 3.20)
project(distributed_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(runner_cli STATIC src/cli.cpp)
target_include_directories(runner_cli PUBLIC include)

add_executable(distributed_runner src/main.cpp)
target_link_libraries(distributed_runner PRIVATE runner_cli)

include(CTest)
if(BUILD_TESTING)
    add_executable(cli_tests tests/test_cli.cpp)
    target_link_libraries(cli_tests PRIVATE runner_cli)
    add_test(NAME runner_cli COMMAND cli_tests)
endif()
