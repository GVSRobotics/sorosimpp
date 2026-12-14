cmake_minimum_required(VERSION 3.22)
project(sorosimpp VERSION 0.1.0 LANGUAGES CXX)

# ==========================================
# Options
# ==========================================
option(SOROSIMPP_BUILD_APPS "Build simulation and sorosimulate" ${PROJECT_IS_TOP_LEVEL})
option(SOROSIMPP_BUILD_VIEWER "Build the OpenGL viewer (needs GLFW, glad and Dear ImGui)" ${PROJECT_IS_TOP_LEVEL})
option(SOROSIMPP_BUILD_VISUALS "Build the mesh loader and the robot visuals (needs Assimp)" ${PROJECT_IS_TOP_LEVEL})
option(SOROSIMPP_BUILD_TESTS "Build the tests" OFF)
option(SOROSIMPP_BUILD_EXAMPLES "Build the short programs in examples/" OFF)
option(SOROSIMPP_BUILD_BENCHMARKS "Build the timing programs in benchmarks/" OFF)
option(SOROSIMPP_BUILD_PYTHON "Build the Python extension module" OFF)
option(SOROSIMPP_INSTALL "Generate the install rules" ${PROJECT_IS_TOP_LEVEL})
option(SOROSIMPP_PORTABLE "Target any x86-64 CPU with AVX2 instead of the build machine's CPU" OFF)
option(SOROSIMPP_CHECK_EIGEN_ALLOCATIONS "Enable Eigen runtime heap-allocation checks" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF) # no C++ modules: no dependency scanner needed

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  # Every program and DLL in one folder: the build folder, or its <config>
  # subfolder with a multi-configuration generator.
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
  if(CMAKE_GENERATOR MATCHES "Visual Studio")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/MP>)
  endif()
endif()

if(SOROSIMPP_BUILD_PYTHON)
  # The static libraries are linked into a shared module.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# IPO/LTO stays off: MSVC's /GL with LTCG inlines the Eigen kernels less and
# makes them many times slower (bench_joints measures it).

# ==========================================
# Instruction set
# ==========================================
# The only compiler flags users of the library inherit: Eigen's memory layout
# depends on them, so every file that shares Eigen types must agree.
# SOROSIMPP_PORTABLE selects x86-64-v3 (AVX2, FMA); MSVC always targets AVX2.
set(SOROSIMPP_ISA_FLAGS "")
if(MSVC)
  set(SOROSIMPP_ISA_FLAGS /arch:AVX2)
elseif(NOT SOROSIMPP_PORTABLE)
  set(SOROSIMPP_ISA_FLAGS -march=native)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set(SOROSIMPP_ISA_FLAGS -march=x86-64-v3)
endif()

# ==========================================
# Dependencies
# ==========================================
find_package(Eigen3 REQUIRED CONFIG)
find_package(Threads REQUIRED) # before Boost, whose policies would make the check scan for modules
find_package(Boost REQUIRED CONFIG COMPONENTS serialization filesystem)
find_package(OpenMP) # optional: multithreaded joint kinematics and collision
include(cmake/Dependencies.cmake) # Assimp, Coal, the viewer's packages

# ==========================================
# Compiler options of our own targets
# ==========================================
# Linked privately by the library, apps, tests and bindings; never installed.
add_library(sorosimpp_build_options INTERFACE)
if(MSVC)
  target_compile_options(sorosimpp_build_options INTERFACE
    $<$<CONFIG:Release>:/O2 /fp:fast> /bigobj)
else()
  # -fno-finite-math-only keeps isfinite/allFinite (the step's divergence check).
  # RelWithDebInfo has no fast math: the configuration for derivative checks.
  target_compile_options(sorosimpp_build_options INTERFACE
    $<$<CONFIG:Release>:-O3 -ffast-math -fno-finite-math-only>
    $<$<CONFIG:RelWithDebInfo>:-O3>)
endif()
if(WIN32)
  target_compile_definitions(sorosimpp_build_options INTERFACE NOMINMAX)
endif()
if(OpenMP_CXX_FOUND)
  # The engine threads its own loops; Eigen's own threading of large products
  # is slower at these sizes.
  target_compile_definitions(sorosimpp_build_options INTERFACE EIGEN_DONT_PARALLELIZE)
  target_link_libraries(sorosimpp_build_options INTERFACE OpenMP::OpenMP_CXX)
endif()
if(SOROSIMPP_CHECK_EIGEN_ALLOCATIONS)
  # Eigen's assertions must be active.
  string(REGEX REPLACE "[/-]DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
  target_compile_definitions(sorosimpp_build_options INTERFACE EIGEN_RUNTIME_NO_MALLOC)
else()
  target_compile_definitions(sorosimpp_build_options INTERFACE $<$<CONFIG:Release>:EIGEN_NO_DEBUG>)
endif()

# ==========================================
# Core library
# ==========================================
add_library(sorosimpp STATIC
  src/math/LieBrary.cpp
  src/math/GaussLegendre.cpp
  src/math/StrainBasis.cpp
  src/math/ImplicitEulerDAE.cpp
  src/robot/Link.cpp
  src/robot/Joint.cpp
  src/robot/RoutedActuator.cpp
  src/robot/StraightActuator.cpp
  src/robot/Hydrodynamics.cpp
  src/robot/Linkage.cpp
  src/robot/LinkageData.cpp
  src/robot/Rod.cpp
  src/robot/CollisionModel.cpp
  src/viz/CollisionWire.cpp
  src/viz/Configuration.cpp
  src/viz/VisualTypes.cpp
  src/algorithms/contact/CollisionKinematics.cpp
  src/algorithms/contact/ConstraintSolver.cpp
  src/algorithms/contact/IcfSolver.cpp
  src/algorithms/contact/AdmmSolver.cpp
  src/algorithms/integrators/ImexStepping.cpp
  src/parsing/HurdfShared.cpp
  src/parsing/HurdfRobot.cpp
  src/parsing/HurdfWorld.cpp
  src/parsing/PackageMap.cpp
  src/algorithms/mechanics/Actuation.cpp
  src/algorithms/mechanics/StraightActuation.cpp
  src/algorithms/mechanics/GeneralizedInternalForce.cpp
  src/algorithms/kinematics/ForwardPass.cpp
  src/algorithms/kinematics/BodyFrame.cpp
  src/Simulation.cpp
  src/algorithms/mechanics/BackwardPass.cpp
  src/algorithms/constraints/LoopClosure.cpp
  src/algorithms/mechanics/PointWrench.cpp
  src/algorithms/mechanics/InverseDynamics.cpp
  src/algorithms/mechanics/Energy.cpp
  src/algorithms/mechanics/DynamicsResidual.cpp
  src/algorithms/integrators/ImplicitStepping.cpp
  src/algorithms/integrators/TimeStepping.cpp
  src/algorithms/constraints/JointLimits.cpp
  src/algorithms/mechanics/ForwardDynamics.cpp
  src/algorithms/mechanics/EquilibriumSolver.cpp
  src/algorithms/mechanics/EquilibriumResidual.cpp
)
add_library(sorosimpp::sorosimpp ALIAS sorosimpp)
target_compile_features(sorosimpp PUBLIC cxx_std_20)
target_include_directories(sorosimpp PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(sorosimpp PUBLIC ${SOROSIMPP_ISA_FLAGS})
target_compile_definitions(sorosimpp PUBLIC $<$<PLATFORM_ID:Windows>:_USE_MATH_DEFINES>) # M_PI in the headers
# Boost (property_tree) is used only inside the library.
target_link_libraries(sorosimpp
  PUBLIC Eigen3::Eigen coal::coal
  PRIVATE $<BUILD_INTERFACE:sorosimpp_build_options> $<BUILD_INTERFACE:Boost::headers>)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sorosimpp PRIVATE OpenMP::OpenMP_CXX)
endif()

# ==========================================
# Meshes and viewer
# ==========================================
if(SOROSIMPP_BUILD_VISUALS)
  add_library(sorosimpp_mesh STATIC src/parsing/MeshLoader.cpp)
  target_include_directories(sorosimpp_mesh PUBLIC include)
  target_compile_options(sorosimpp_mesh PUBLIC ${SOROSIMPP_ISA_FLAGS})
  target_link_libraries(sorosimpp_mesh PUBLIC Eigen3::Eigen PRIVATE assimp::assimp sorosimpp_build_options)

  add_library(sorosimpp_hurdf_visuals STATIC src/viz/HurdfVisuals.cpp)
  target_link_libraries(sorosimpp_hurdf_visuals PUBLIC sorosimpp sorosimpp_mesh PRIVATE sorosimpp_build_options)
endif()

if(SOROSIMPP_HAVE_VIEWER)
  add_library(sorosimpp_viewer STATIC
    src/viz/Shader.cpp
    src/viz/MeshBuilder.cpp
    src/viz/PngWriter.cpp
    src/viz/Viewer.cpp
    src/viz/ViewerIcon.cpp
    src/viz/ViewerScene.cpp
    src/viz/ViewerDraw.cpp
    src/viz/ViewerPick.cpp
    src/viz/ViewerCapture.cpp
    src/viz/ViewerGui.cpp)
  target_link_libraries(sorosimpp_viewer
    PUBLIC sorosimpp glfw glad::glad imgui::imgui
    PRIVATE sorosimpp_build_options)
endif()

# ==========================================
# Programs
# ==========================================
if(SOROSIMPP_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(SOROSIMPP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(SOROSIMPP_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(SOROSIMPP_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
if(SOROSIMPP_BUILD_PYTHON)
  add_subdirectory(python)
endif()
if(SOROSIMPP_INSTALL)
  include(cmake/Install.cmake)
endif()
