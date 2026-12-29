cmake_minimum_required(VERSION 3.16)
project(wind_ref CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The scalar formulas. Their flat C API (wind_ref_c.cpp) is what the golden table
# (goldens.inc, see derive_goldens.py) calls, natively and in WebAssembly.
add_library(wind_ref STATIC wind_ref.cpp)
target_include_directories(wind_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(wind_ref_test wind_ref_test.cpp wind_ref_c.cpp)
target_link_libraries(wind_ref_test PRIVATE wind_ref)

# -ffp-contract=off: no FMA fusion, so results do not depend on the CPU target.
# Deliberately no -ffast-math: the goldens assume IEEE semantics.
# CMakePresets.json has the release and sanitizer builds.
set(WIND_REF_FLAGS
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion -Werror
  -ffp-contract=off)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(tgt wind_ref wind_ref_test)
    target_compile_options(${tgt} PRIVATE ${WIND_REF_FLAGS})
  endforeach()
endif()

# WebAssembly build for Vitest (npm run build:ref-wasm): `emcmake cmake` sets
# EMSCRIPTEN. One self-contained ES module (the .wasm is inlined) exporting every
# wr_* function of wind_ref_c.h; test/ref/goldens.test.ts loads it.
if(EMSCRIPTEN)
  # The C++ test itself also runs under Node (ctest uses the emulator emcmake
  # sets); .cjs because package.json says "type": "module".
  set_target_properties(wind_ref_test PROPERTIES SUFFIX .cjs)
  add_executable(wind_ref_wasm wind_ref_c.cpp)
  target_link_libraries(wind_ref_wasm PRIVATE wind_ref)
  set_target_properties(wind_ref_wasm PROPERTIES OUTPUT_NAME wind_ref SUFFIX .mjs)
  target_compile_options(wind_ref_wasm PRIVATE ${WIND_REF_FLAGS})
  target_link_options(wind_ref_wasm PRIVATE
    --no-entry -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=node -sSINGLE_FILE=1
    -sFILESYSTEM=0 -sEXPORT_NAME=createWindRef)
endif()

enable_testing()
add_test(NAME wind_ref_test COMMAND wind_ref_test)
