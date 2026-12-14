# The programs. ROOT_DIR is where they find models/.
add_executable(simulation simulation.cpp ModelsDir.cpp)
target_link_libraries(simulation PRIVATE sorosimpp sorosimpp_build_options)
target_compile_definitions(simulation PRIVATE ROOT_DIR="${PROJECT_SOURCE_DIR}")

# The interactive viewer. Each scene is a builder in scenes/; some reuse the
# demo builders in tests/.
if(SOROSIMPP_HAVE_VIEWER)
  add_executable(sorosimulate
    sorosimulate.cpp
    sorosimulate/App.cpp
    sorosimulate/Headless.cpp
    sorosimulate/Options.cpp
    sorosimulate/Panels.cpp
    sorosimulate/PullSpring.cpp
    sorosimulate/SceneRunner.cpp
    sorosimulate/ViewOptions.cpp
    ModelsDir.cpp
    scenes/registry.cpp
    scenes/Scene.cpp
    scenes/a1_trot.cpp
    scenes/a1_soft_trot.cpp
    scenes/h1_stand.cpp
    scenes/fr3_tdcr_contact.cpp
    scenes/baxter_deformable.cpp
    scenes/gripper_pick_place.cpp
    scenes/tdcr_grasp.cpp
    scenes/plectoneme.cpp
    scenes/rod_ball_rolling.cpp
    scenes/pendulum_impacts.cpp
    scenes/cantilever_on_cylinder.cpp
    scenes/continuum_arm.cpp
    scenes/soft_rod_drop.cpp
    scenes/underwater_trident.cpp
    scenes/three_rod_drop.cpp
    scenes/parallel_platform.cpp
    scenes/spacer_disk_rod.cpp
    scenes/tensegrity_drop.cpp)
  target_link_libraries(sorosimulate PRIVATE sorosimpp_viewer sorosimpp_hurdf_visuals sorosimpp_build_options)
  target_include_directories(sorosimulate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tests)
  target_compile_definitions(sorosimulate PRIVATE ROOT_DIR="${PROJECT_SOURCE_DIR}")
endif()
