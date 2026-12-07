# A project that uses the installed library. Not part of the build: see README,
# "Use as a library".
cmake_minimum_required(VERSION 3.22)
project(consumer LANGUAGES CXX)

find_package(sorosimpp 0.1 CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE sorosimpp::sorosimpp)
