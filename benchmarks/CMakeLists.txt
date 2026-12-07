# Timing programs, run by hand.
set(VCPKG_APPLOCAL_DEPS OFF) # the DLLs are already next to the programs
foreach(bench bench_adjoint_product bench_forward_pass_multithreading bench_joints bench_passes)
  add_executable(${bench} ${bench}.cpp)
  target_include_directories(${bench} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(${bench} PRIVATE sorosimpp sorosimpp_build_options)
  target_compile_definitions(${bench} PRIVATE ROOT_DIR="${PROJECT_SOURCE_DIR}")
endforeach()

# GCC and Clang run std::execution::par on TBB.
find_package(TBB CONFIG QUIET)
if(TBB_FOUND)
  target_link_libraries(bench_forward_pass_multithreading PRIVATE TBB::tbb)
endif()
