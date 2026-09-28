cmake_minimum_required(VERSION 3.13)

project(BOUT_KH_inductionless LANGUAGES CXX)

if (NOT TARGET bout++::bout++)
  find_package(bout++ REQUIRED)
endif()

bout_add_model(BOUT_KH_inductionless SOURCES model.cxx)
