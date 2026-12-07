# Assimp, Coal and the viewer's packages. Settings meant for a fetched project
# are plain variables inside a function: they stay out of the cache and of any
# parent project.
include(FetchContent)

# ---- Assimp: the installed one, fetched only when there is none. Coal and the
# mesh loader use the same copy.
find_package(assimp CONFIG QUIET)

function(sorosimpp_fetch_assimp)
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON) # linked into Coal's shared library
  set(ASSIMP_BUILD_TESTS OFF)
  set(ASSIMP_INSTALL OFF)
  set(ASSIMP_BUILD_ASSIMP_TOOLS OFF)
  set(ASSIMP_WARNINGS_AS_ERRORS OFF)
  set(ASSIMP_NO_EXPORT ON)
  set(ASSIMP_BUILD_ZLIB ON)
  set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT OFF)
  set(ASSIMP_BUILD_COLLADA_IMPORTER ON)
  set(ASSIMP_BUILD_STL_IMPORTER ON)
  set(ASSIMP_BUILD_OBJ_IMPORTER ON)
  FetchContent_Declare(assimp
    GIT_REPOSITORY https://github.com/assimp/assimp.git
    GIT_TAG        v5.4.3
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(assimp)
endfunction()

if(NOT assimp_FOUND)
  message(STATUS "Assimp not found: fetching it.")
  sorosimpp_fetch_assimp()
  # Coal calls find_package(assimp): point it at the target just added.
  set(_assimp_config_dir ${CMAKE_CURRENT_BINARY_DIR}/assimp-config)
  file(WRITE ${_assimp_config_dir}/assimpConfig.cmake
    "set(assimp_LIBRARIES assimp::assimp)\n")
  set(assimp_DIR ${_assimp_config_dir})
endif()

# ---- Boost packages whose CMake files place the DLLs in lib/ while they are
# installed in bin/ (conda on Windows).
if(WIN32)
  foreach(_bt Boost::serialization Boost::filesystem Boost::system)
    if(TARGET ${_bt})
      foreach(_prop IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_DEBUG)
        get_target_property(_loc ${_bt} ${_prop})
        if(_loc AND _loc MATCHES "\\.dll$" AND NOT EXISTS "${_loc}")
          get_filename_component(_dir "${_loc}" DIRECTORY)
          get_filename_component(_name "${_loc}" NAME)
          get_filename_component(_bin "${_dir}/../bin/${_name}" ABSOLUTE)
          if(EXISTS "${_bin}")
            set_target_properties(${_bt} PROPERTIES ${_prop} "${_bin}")
          endif()
        endif()
      endforeach()
    endif()
  endforeach()
endif()

# ---- Coal: collision detection. Our fork https://github.com/GVSRobotics/coal of
# https://github.com/coal-library/coal (adds the truncated cone and contact
# derivatives), pinned by commit. To move the pin, change COAL_GIT_TAG and delete
# build/_deps/coal-*.
set(COAL_GIT_TAG "8d7e838b2fd36e1119920d15600e0cf2b57ac216" CACHE STRING "Coal commit to build against")

function(sorosimpp_fetch_coal)
  set(CMAKE_CXX_STANDARD 17) # Qhull 2020 headers are not valid C++20
  set(BUILD_TESTING OFF)
  set(BUILD_PYTHON_INTERFACE OFF)
  set(INSTALL_DOCUMENTATION OFF)
  set(COAL_HAS_QHULL ON) # convex hulls: coal::ConvexBase
  set(COAL_USE_FLOAT_PRECISION OFF)
  set(CMAKE_DISABLE_FIND_PACKAGE_octomap TRUE) # octrees are not used
  FetchContent_Declare(coal
    GIT_REPOSITORY https://github.com/GVSRobotics/coal.git
    GIT_TAG        ${COAL_GIT_TAG}
    GIT_SHALLOW    FALSE # a commit is not reliably fetchable at depth 1
    UPDATE_DISCONNECTED TRUE)
  FetchContent_MakeAvailable(coal)
endfunction()
sorosimpp_fetch_coal()

# Coal is a shared library: it must have our instruction set (see
# SOROSIMPP_ISA_FLAGS). It goes next to the programs, with the DLLs it needs
# (vcpkg copies those when it links Coal; the target covers other packages).
target_compile_options(coal PRIVATE ${SOROSIMPP_ISA_FLAGS})
if(WIN32 AND CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set_target_properties(coal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
  if(NOT VCPKG_TOOLCHAIN)
    add_custom_target(sorosimpp_runtime_dlls ALL
      COMMAND "$<IF:$<BOOL:$<TARGET_RUNTIME_DLLS:coal>>,${CMAKE_COMMAND};-E;copy_if_different;$<TARGET_RUNTIME_DLLS:coal>;$<TARGET_FILE_DIR:coal>,${CMAKE_COMMAND};-E;true>"
      COMMAND_EXPAND_LISTS)
  endif()
endif()

# ---- The viewer's packages.
set(SOROSIMPP_HAVE_VIEWER OFF)
if(SOROSIMPP_BUILD_VIEWER)
  find_package(glfw3 CONFIG QUIET)
  find_package(glad CONFIG QUIET)
  find_package(imgui CONFIG QUIET)
  if(glfw3_FOUND AND glad_FOUND AND imgui_FOUND AND SOROSIMPP_BUILD_VISUALS)
    set(SOROSIMPP_HAVE_VIEWER ON)
  else()
    message(STATUS "GLFW, glad or Dear ImGui not found: the viewer and sorosimulate are not built.")
  endif()
endif()
