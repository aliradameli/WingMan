cmake_minimum_required(VERSION 3.16)
project(WingMan VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WINGMAN_BUILD_TESTS "Build WingMan tests" ON)
option(WINGMAN_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

# ---------------------------------------------------------------------------
# Warnings (shared by the library and the tests)
# ---------------------------------------------------------------------------
add_library(wingman_warnings INTERFACE)
if(MSVC)
  target_compile_options(wingman_warnings INTERFACE /W4)
  if(WINGMAN_WARNINGS_AS_ERRORS)
    target_compile_options(wingman_warnings INTERFACE /WX)
  endif()
else()
  target_compile_options(wingman_warnings INTERFACE -Wall -Wextra -Wpedantic)
  if(WINGMAN_WARNINGS_AS_ERRORS)
    target_compile_options(wingman_warnings INTERFACE -Werror)
  endif()
endif()

# ---------------------------------------------------------------------------
# WingMan static library: pure C++17, NO SFML.
# Sources are listed explicitly; new .cpp files are added per build step.
# ---------------------------------------------------------------------------
set(WINGMAN_SOURCES
  src/Tensor.cpp
  src/Activation.cpp
  src/Layer.cpp
  src/Network.cpp
  src/Optimizer.cpp
  src/Serialization.cpp
  src/ReplayBuffer.cpp
  src/DQNAgent.cpp
  src/Trainer.cpp
  src/WingMan.cpp
)

add_library(wingman STATIC ${WINGMAN_SOURCES})
target_include_directories(wingman PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(wingman PUBLIC cxx_std_17)
target_link_libraries(wingman PRIVATE wingman_warnings)

# ---------------------------------------------------------------------------
# Tests (each test executable is added only if its source file exists, so the
# project builds cleanly at every step of the incremental build order).
# ---------------------------------------------------------------------------
if(WINGMAN_BUILD_TESTS)
  enable_testing()

  function(wingman_add_test name)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/tests/${name}.cpp")
    if(EXISTS "${src}")
      add_executable(${name} "${src}")
      target_link_libraries(${name} PRIVATE wingman wingman_warnings)
      add_test(NAME ${name} COMMAND ${name})
    endif()
  endfunction()

  wingman_add_test(test_tensor)   # Step 1 smoke test
  wingman_add_test(test_network)  # Step 2
  wingman_add_test(test_rl_loop)  # Step 3
  wingman_add_test(test_wingman)  # WingMan::decide interface
  wingman_add_test(main)          # realtime/latency benchmark (Step 3+)
endif()
