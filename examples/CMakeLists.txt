# Short programs, one idea each. MODELS_DIR is where they find the robots.
foreach(example
    forward_kinematics
    inverse_dynamics
    equilibrium
    tendon
    closed_chain
    contact
    length_control
    derivatives
    simulation_class
    external_force
    underwater_trident)
  add_executable(example_${example} ${example}.cpp)
  target_link_libraries(example_${example} PRIVATE sorosimpp sorosimpp_build_options)
  target_compile_definitions(example_${example} PRIVATE MODELS_DIR="${PROJECT_SOURCE_DIR}/models/")
endforeach()

# The robot of docs/tutorials/02_own_robot.md.
add_executable(example_tutorial_robot tutorial_robot/tutorial_robot.cpp)
target_link_libraries(example_tutorial_robot PRIVATE sorosimpp sorosimpp_build_options)
target_compile_definitions(example_tutorial_robot PRIVATE
  TUTORIAL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tutorial_robot/")
