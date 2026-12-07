# The Python extension module (SOROSIMPP_BUILD_PYTHON): pyproject.toml builds the
# root project with it. Everything the wheel ships is in the install component
# "python", the only one pyproject.toml installs.
set(_find_python Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
if(VCPKG_TOOLCHAIN AND COMMAND _find_package)
  _find_package(${_find_python}) # not the Python that vcpkg may have installed
else()
  find_package(${_find_python})
endif()
if(NOT nanobind_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT)
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_sorosimpp
  NB_STATIC
  ${PROJECT_SOURCE_DIR}/bindings/bindings.cpp
  ${PROJECT_SOURCE_DIR}/bindings/SimulationBindings.cpp
  ${PROJECT_SOURCE_DIR}/bindings/LinkageRollout.cpp)
# The library's own options, so the glue inlines against it. They are compile
# options only: -ffast-math at link time would change the floating-point mode
# of the whole Python process.
target_link_libraries(_sorosimpp PRIVATE sorosimpp sorosimpp_build_options)
if(SOROSIMPP_HAVE_VIEWER)
  target_sources(_sorosimpp PRIVATE ${PROJECT_SOURCE_DIR}/bindings/ViewerBindings.cpp)
  target_link_libraries(_sorosimpp PRIVATE sorosimpp_viewer sorosimpp_hurdf_visuals)
  target_compile_definitions(_sorosimpp PRIVATE SOROSIMPP_HAVE_VIEWER)
endif()

install(TARGETS _sorosimpp LIBRARY DESTINATION sorosimpp COMPONENT python)

# Coal is a shared library: it ships next to the module, with the libraries it
# needs that are not static.
if(WIN32)
  install(FILES "$<TARGET_FILE:coal>"
    "$<FILTER:$<TARGET_RUNTIME_DLLS:_sorosimpp>,EXCLUDE,[Pp]ython[0-9]*\.dll$>"
    DESTINATION sorosimpp COMPONENT python)
  # The DLLs those need in turn, which vcpkg copies next to Coal.
  install(CODE [[
    file(GLOB _dlls "$<TARGET_FILE_DIR:coal>/*.dll")
    file(INSTALL ${_dlls} DESTINATION "${CMAKE_INSTALL_PREFIX}/sorosimpp")
  ]] COMPONENT python)
else()
  if(APPLE)
    set(_origin "@loader_path")
  else()
    set(_origin "$ORIGIN")
  endif()
  set_target_properties(_sorosimpp PROPERTIES INSTALL_RPATH "${_origin}")
  install(FILES "$<TARGET_FILE:coal>" DESTINATION sorosimpp COMPONENT python)
endif()

# Samples that need no other file: sorosimpp.models.path("<robot>") and
# world_path("<world>"). The folders keep their places, as the worlds refer to
# ../robots and ../objects.
foreach(robot branched_manipulator cable_arm continuum_arm four_bar kirchhoff_rod length_tendon
              limited_pendulum parallel_platform planar_rod precurved_cantilever rolling_rod
              serial_soft_arm soft_cantilever soft_pendulum soft_rod
              spacer_disk_rod tensegrity_prism twisted_tendon_arm)
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/models/robots/${robot}
    DESTINATION sorosimpp/models/robots COMPONENT python)
endforeach()
foreach(object ball box_100mm)
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/models/objects/${object}
    DESTINATION sorosimpp/models/objects COMPONENT python)
endforeach()
foreach(world cantilever_on_cylinder continuum_arm cube_drop parallel_platform pendulum_impacts
              planar_rod_drop precurved_cantilever soft_rod_drop
              spacer_disk_rod tdcr_grasp tensegrity_drop rod_ball_rolling
              three_rod_drop)
  install(FILES ${PROJECT_SOURCE_DIR}/models/worlds/${world}.world
    DESTINATION sorosimpp/models/worlds COMPONENT python)
endforeach()

# Type stubs, made by importing the installed module; a failure leaves the package
# without stubs.
if(NOT CMAKE_CROSSCOMPILING)
  nanobind_add_stub(_sorosimpp_stub
    INSTALL_TIME
    RECURSIVE
    MODULE _sorosimpp
    PYTHON_PATH sorosimpp
    OUTPUT_PATH sorosimpp
    COMPONENT python)
endif()
