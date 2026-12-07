# A project that uses the installed library (docs/tutorials/03_control_contact.md).
cmake_minimum_required(VERSION 3.22)
project(my_controller LANGUAGES CXX)

find_package(sorosimpp 0.1 CONFIG REQUIRED)
add_executable(my_controller main.cpp)
target_link_libraries(my_controller PRIVATE sorosimpp::sorosimpp)
