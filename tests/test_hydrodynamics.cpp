#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/Energy.hpp"
#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "check.hpp"
#include <iostream>
#include <numbers>

using namespace sorosimpp;
using namespace Eigen;

Link cylinder(bool soft)
{
    Link link;
    link.is_soft = soft;
    link.geometry.L = 0.3;
    link.geometry.r = constant(0.02);
    link.material.rho = 1000.0;
    link.material.E = 1e5;
    link.material.nu = 0.45;
    link.material.eta = 0.0;
    link.validate();
    return link;
}

Linkage fixture(bool soft)
{
    Linkage model;
    const int instance = model.add_link(cylinder(soft));
    const Rod base({1, 1, 1, 1, 1, 1}, Vector6d::Zero(), MatrixXd(), MatrixXd(), JointControl::Effort);
    const int root = model.add_rod(base, Linkage::NO_PARENT, Matrix4d::Identity(), {instance});
    if (soft)
    {
        const Rod body(cylinder(true), BasisType::LegendrePolynomial, {1, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0},
                       4);
        model.add_rod(body, root, Matrix4d::Identity(), {}, instance);
    }
    model.set_gravity_vector(Vector3d(0, 0, -9.81));
    model.precompute_joints();
    return model;
}

void check_model(bool soft)
{
    auto model = fixture(soft);
    LinkageData data(model);
    const int n = model.dof();
    data.q = 0.12 * VectorXd::Random(n);
    data.qd = 0.3 * VectorXd::Random(n);
    data.qdd = 0.4 * VectorXd::Random(n);
    inverse_dynamics(model, data);
    const VectorXd dry = data.ID, dry_q = data.q, dry_v = data.qd, dry_a = data.qdd;
    const MatrixXd dry_mass = mass_matrix(model, data);
    model.fluid_density = 1000.0;
    model.precompute_hydrodynamics();
    data.q.setZero();
    data.qd.setZero();
    data.qdd.setZero();
    inverse_dynamics(model, data);
    require(data.ID.norm() < 1e-10, "neutral buoyancy must cancel structural weight");
    // Added mass cannot alter the hydrostatic load.
    const VectorXd hydrostatic = data.ID;
    for (auto& node : model.joints) node.added_mass *= 2.0;
    inverse_dynamics(model, data);
    require((data.ID - hydrostatic).norm() < 1e-10, "added inertia changed weight");
    model.precompute_hydrodynamics();
    data.q = 0.12 * VectorXd::Random(n);
    data.qd = 0.3 * VectorXd::Random(n);
    data.qdd = 0.4 * VectorXd::Random(n);
    inverse_dynamics_jacobian(model, data);
    const MatrixXd analytic_q = data.dID_dq, analytic_v = data.dID_dqd, analytic_a = data.dID_dqdd;
    const VectorXd value = data.ID;
    const double h = 1e-6;
    for (int kind = 0; kind < 3; ++kind)
    {
        VectorXd& state = kind == 0 ? data.q : kind == 1 ? data.qd : data.qdd;
        MatrixXd fd(n, n);
        for (int c = 0; c < n; ++c)
        {
            const double saved = state(c);
            state(c) = saved + h;
            inverse_dynamics(model, data);
            const VectorXd plus = data.ID;
            state(c) = saved - h;
            inverse_dynamics(model, data);
            fd.col(c) = (plus - data.ID) / (2 * h);
            state(c) = saved;
        }
        const MatrixXd& analytic = kind == 0 ? analytic_q : kind == 1 ? analytic_v : analytic_a;
        require((fd - analytic).norm() / std::max(1.0, fd.norm()) < 2e-6, "fluid ID derivative mismatch");
    }
    const MatrixXd wet_mass = mass_matrix(model, data);
    require((wet_mass - analytic_a).norm() < 1e-10, "standalone mass differs from ID derivative");
    inverse_dynamics_forward_mass(model, data);
    inverse_dynamics_backward_mass(model, data);
    require((data.ID - value).norm() < 1e-10 && (data.M - wet_mass).norm() < 1e-10, "ID+M tier differs");
    data.qd.setZero();
    data.qdd.setZero();
    inverse_dynamics(model, data);
    const VectorXd static_id = data.ID;
    forward_pose(model, data);
    backward_equilibrium(model, data);
    require((data.ID - static_id).norm() < 1e-10, "static tier differs");
    forward_equilibrium_jacobian(model, data);
    backward_equilibrium_jacobian(model, data);
    const MatrixXd static_jac = data.dID_dq;
    inverse_dynamics_jacobian(model, data);
    require((data.dID_dq - static_jac).norm() < 1e-10, "static derivative differs");
    // Positive drag power in ID's sign means negative mechanical power on the body.
    model.set_gravity_vector(Vector3d::Zero());
    data.qd = VectorXd::Random(n);
    inverse_dynamics(model, data);
    require(data.qd.dot(data.ID) >= -1e-10, "drag must dissipate energy");
    require(std::abs(compute_energy(model, data).kinetic - 0.5 * data.qd.dot(wet_mass * data.qd)) < 1e-9,
            "fluid kinetic energy inconsistent with mass");
    ForwardDynamicsWorkspace ws;
    ws.resize(model);
    forward_dynamics(model, data, ws);
    inverse_dynamics(model, data);
    require((data.ID - data.tau).norm() < 1e-8, "forward dynamics does not satisfy wet equations");
    model.fluid_density = 0.0;
    model.precompute_hydrodynamics();
    model.set_gravity_vector(Vector3d(0, 0, -9.81));
    data.q = dry_q;
    data.qd = dry_v;
    data.qdd = dry_a;
    inverse_dynamics(model, data);
    require((data.ID - dry).norm() < 1e-10, "disable did not restore dry dynamics");
    require((mass_matrix(model, data) - dry_mass).norm() < 1e-10, "disable did not restore dry mass");
    model.fluid_density = 1000.0;
    model.precompute_hydrodynamics();
    inverse_dynamics_jacobian(model, data);
#ifdef EIGEN_RUNTIME_NO_MALLOC
    Eigen::internal::set_is_malloc_allowed(false);
    inverse_dynamics_jacobian(model, data);
    mass_matrix(model, data);
    Eigen::internal::set_is_malloc_allowed(true);
#endif
    // Exercise the same residual and Newton solver used by implicit integration.
    data.q.setZero();
    data.qd.setZero();
    data.qdd.setZero();
    data.u.setZero();
    data.qd(4) = 0.1;
    ImplicitEulerWorkspace implicit;
    implicit.resize(n, model.num_actuators());
    implicit.q_n = data.q;
    implicit.qd_n = data.qd;
    DAEKnownUnknown idx;
    idx.free_dofs = model.dof_partition.free_dofs;
    idx.given_inputs = model.dof_partition.given_inputs;
    const auto residual = [&](bool jacobian)
    {
        if (jacobian)
            compute_dynamics_residual_jacobians(model, data, implicit);
        else
            compute_dynamics_residual(model, data, implicit);
    };
    require(implicit_euler_DAE_solve(idx, implicit.q_n, implicit.qd_n, 1e-3, data.q, data.qd, data.qdd,
                                     data.u, data.lambda, implicit, residual),
            "underwater implicit step did not converge");
    require(data.q.allFinite() && data.qd.allFinite(), "underwater step produced invalid state");
    model.fluid_density = -1;
    bool rejected = false;
    try
    {
        model.precompute_hydrodynamics();
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    require(rejected, "negative density accepted");
}

int main()
{
    std::srand(9);
    check_model(false);
    check_model(true);
    // A transverse force on a neutral rigid cylinder accelerates its displaced water too.
    auto model = fixture(false);
    model.set_gravity_vector(Vector3d::Zero());
    model.fluid_density = 1000;
    model.precompute_hydrodynamics();
    LinkageData data(model);
    const double displaced = 1000 * std::numbers::pi * 0.02 * 0.02 * 0.3;
    data.u(4) = 1.0;
    forward_dynamics(model, data);
    // Rotation is free; check the force/acceleration relation through the assembled mass.
    require(std::abs(data.M(4, 4) - 1.6 * displaced) < 1e-10, "transverse added mass incorrect");
    // A single translation gives a closed-form acceleration and drag check.
    Linkage slider;
    const int body = slider.add_link(cylinder(false));
    slider.add_rod(Rod({0, 0, 0, 0, 1, 0}, Vector6d::Zero(), MatrixXd(), MatrixXd(), JointControl::Effort),
                   Linkage::NO_PARENT, Matrix4d::Identity(), {body});
    slider.fluid_density = 1000.0;
    slider.precompute_joints();
    LinkageData moving(slider);
    moving.u(0) = 1.0;
    forward_dynamics(slider, moving);
    expect_near(moving.qdd(0), 1.0 / (1.6 * displaced), "added-mass acceleration");
    moving.qd(0) = 0.2;
    forward_dynamics(slider, moving);
    const double drag_force = 1000.0 * 0.02 * 0.3 * 1.1 * 0.2 * 0.2;
    expect_near(moving.qdd(0), (1.0 - drag_force) / (1.6 * displaced), "quadratic drag acceleration");
    moving.qd.setZero();
    moving.qdd.setZero();
    inverse_dynamics_jacobian(slider, moving);
    require(moving.dID_dqd.allFinite() && moving.dID_dqd.norm() < 1e-12, "zero-speed drag tangent");
    slider.set_gravity_vector(Vector3d(0, -9.81, 0));
    slider.fluid_density = 500.0;
    slider.precompute_hydrodynamics();
    moving.u.setZero();
    forward_dynamics(slider, moving);
    expect_near(moving.qdd(0), -0.5 * 9.81 / 1.3, "partial density buoyancy");
    slider.links[0].hydrodynamics.enabled = false;
    slider.precompute_hydrodynamics();
    forward_dynamics(slider, moving);
    expect_near(moving.qdd(0), -9.81, "per-link fluid disable");
    std::cout << "hydrodynamics: passed\n";
}
