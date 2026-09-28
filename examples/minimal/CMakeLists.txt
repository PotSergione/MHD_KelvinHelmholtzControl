cmake_minimum_required(VERSION 3.13)
project(BOUT_controlled_decay LANGUAGES CXX)

if(NOT TARGET bout++::bout++)
  find_package(bout++ REQUIRED)
endif()

bout_add_model(BOUT_controlled_decay SOURCES model.cxx)
target_include_directories(BOUT_controlled_decay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
