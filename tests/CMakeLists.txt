# Every test is one executable registered with CTest:
#   ctest --test-dir build -C Release

# The tests check with assert: keep it active in every configuration.
string(REGEX REPLACE "[/-]DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REGEX REPLACE "[/-]DNDEBUG" "" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")

# sorosimpp_add_test(<name> [extra libraries]): builds <name>.cpp. The DLLs are
# already next to the programs, except the viewer's, which vcpkg copies.
function(sorosimpp_add_test name)
  if(NOT name MATCHES "^(test_serial_soft_robot|test_solve_dynamics)$")
    set(VCPKG_APPLOCAL_DEPS OFF)
  endif()
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE sorosimpp sorosimpp_build_options ${ARGN})
  target_compile_definitions(${name} PRIVATE ROOT_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME ${name} COMMAND ${name})
endfunction()

set(SOROSIMPP_TESTS
  test_adjoint_product
  test_body_frame
  test_closed_chain
  test_collision_model
  test_contact_dynamics
  test_cs_tensors
  test_energy
  test_equilibrium
  test_gauss_legendre
  test_hurdf_loader
  test_idbackwardpass
  test_idforwardpass
  test_idforwardpass_multithreading
  test_hydrodynamics
  test_inertia_tensor
  test_joint_limits
  test_joints
  test_length_actuator
  test_link
  test_linkage
  test_linkage_derivatives
  test_no_malloc
  test_parallel_platform
  test_point_wrench
  test_routed_actuators
  test_serial_soft_robot
  test_simulation
  test_solve_dynamics
  test_straight_actuator
  test_strain_basis
  test_urdf_loop_closure
)
foreach(test IN LISTS SOROSIMPP_TESTS)
  sorosimpp_add_test(${test})
endforeach()

if(SOROSIMPP_BUILD_VISUALS)
  sorosimpp_add_test(test_mesh_loader sorosimpp_mesh)
endif()

# Argument "gl" of these two opens the viewer at the end.
if(SOROSIMPP_HAVE_VIEWER)
  foreach(test test_serial_soft_robot test_solve_dynamics)
    target_link_libraries(${test} PRIVATE sorosimpp_viewer sorosimpp_hurdf_visuals)
    target_compile_definitions(${test} PRIVATE SOROSIMPP_TEST_VIEWER=1)
  endforeach()
endif()

# The naming rule of CONTRIBUTING.md.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME check_naming COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/check_naming.py)
endif()

# Every scene that needs no download, headless: a failed step or a constraint
# solve that did not converge fails the test.
if(TARGET sorosimulate)
  set(SOROSIMPP_SCENES
    cantilever_on_cylinder
    continuum_arm
    gripper_pick_place
    parallel_platform
    pendulum_impacts
    plectoneme
    rod_ball_rolling
    soft_rod_drop
    spacer_disk_rod
    tdcr_grasp
    tensegrity_drop
    three_rod_drop
    underwater_trident
  )
  foreach(scene IN LISTS SOROSIMPP_SCENES)
    add_test(NAME scene_${scene} COMMAND sorosimulate ${scene} nogui)
    set_tests_properties(scene_${scene} PROPERTIES LABELS scene TIMEOUT 600
      FAIL_REGULAR_EXPRESSION "nonconverged [1-9]")
  endforeach()
endif()
