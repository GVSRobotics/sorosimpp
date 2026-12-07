#pragma once

// The whole engine in one include (no viewer, no mesh loading).

#include "sorosimpp/Simulation.hpp"
#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp"
#include "sorosimpp/algorithms/mechanics/Energy.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/kinematics/BodyFrame.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
