cmake_minimum_required(VERSION 3.20)
project(FreeAiMatte LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")   # static CRT: no VC++ redist needed

set(OFX_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/openfx/include"
    CACHE PATH "Path to the OpenFX include folder (ofxCore.h)")

add_library(FreeAiMatte MODULE FreeAiMatte.cpp)
target_include_directories(FreeAiMatte PRIVATE "${OFX_INCLUDE_DIR}")
target_compile_definitions(FreeAiMatte PRIVATE _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE)
target_link_libraries(FreeAiMatte PRIVATE ws2_32 opengl32 windowscodecs ole32 shell32)
if(MSVC)
  target_compile_options(FreeAiMatte PRIVATE /W4 /O2 /EHsc /utf-8)
endif()
set_target_properties(FreeAiMatte PROPERTIES PREFIX "" SUFFIX ".ofx")

# Assemble FreeAiMatte.ofx.bundle/Contents/{Win64,Resources}
set(BUNDLE_DIR "${CMAKE_BINARY_DIR}/FreeAiMatte.ofx.bundle/Contents")
add_custom_command(TARGET FreeAiMatte POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_DIR}/Win64"
  COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:FreeAiMatte>" "${BUNDLE_DIR}/Win64/"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/../licenses" "${BUNDLE_DIR}/Resources/Licenses"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_DIR}/Resources/Documentation"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/../README.md" "${BUNDLE_DIR}/Resources/Documentation/README.md"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/../docs" "${BUNDLE_DIR}/Resources/Documentation/docs"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" "${BUNDLE_DIR}/Resources/Licenses/LICENSE.txt"
)
