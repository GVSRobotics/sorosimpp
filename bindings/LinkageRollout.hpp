// Python-bindings helper (only used by bindings/bindings.cpp): a contact-free rollout
// with step() under a constant input, written row by row into caller buffers.
#ifndef SOROSIMPP_LINKAGE_ROLLOUT_HPP
#define SOROSIMPP_LINKAGE_ROLLOUT_HPP

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <string>

namespace sorosimpp
{
    // Row-major (time-major): one row per sample, the layout of a C-contiguous NumPy array.
    using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    // Rows of a rollout over [0, T_total] at step dt: round(T_total / dt) + 1.
    std::size_t linkage_rollout_num_rows(double dt, double T_total);

    // "implicit", "imex", or "auto": implicit Euler for a model with equality rows only,
    // IMEX for one with inequality rows (joint limits, unilateral cables). Throws
    // std::invalid_argument on another name.
    Integrator rollout_integrator(const Linkage& model, const std::string& name);

    // Integrates from the state in data under the constant given inputs u_const (entries
    // of model.dof_partition.given_inputs); motion-controlled joints hold their velocity.
    // Loop closures and joint limits are solved in every step, contact is not.
    // Writes one row per sample into {q,qd,qdd,u}_out and t_out (rows beyond the buffers'
    // are dropped), leaves the final state in data and returns the rows written.
    // Throws std::runtime_error if a step fails.
    std::size_t rollout_linkage_into(const Linkage& model, LinkageData& data,
                                    double dt, double T_total,
                                    const VectorXd& u_const,
                                    Eigen::Ref<RowMatrixXd> q_out,
                                    Eigen::Ref<RowMatrixXd> qd_out,
                                    Eigen::Ref<RowMatrixXd> qdd_out,
                                    Eigen::Ref<RowMatrixXd> u_out,
                                    Eigen::Ref<VectorXd> t_out,
                                    const StepOptions& options);
}

#endif // SOROSIMPP_LINKAGE_ROLLOUT_HPP
