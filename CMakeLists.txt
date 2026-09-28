cmake_minimum_required(VERSION 3.13)
project(bout-control-examples LANGUAGES CXX)

if(NOT TARGET bout++::bout++)
  find_package(bout++ REQUIRED)
endif()

option(BOUT_CONTROL_BUILD_MINIMAL "Build the minimal controlled model" ON)
option(BOUT_CONTROL_BUILD_KH "Build the paper's Kelvin-Helmholtz models" ON)

if(BOUT_CONTROL_BUILD_MINIMAL)
  add_subdirectory(examples/minimal)
endif()
if(BOUT_CONTROL_BUILD_KH)
  add_subdirectory(examples/kelvin_helmholtz/inductionless)
  add_subdirectory(examples/kelvin_helmholtz/inductive)
endif()
