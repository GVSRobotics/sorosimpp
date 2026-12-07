// Energies and momentum (algorithms/mechanics/Energy) against the mass matrix, the
// stiffness matrix and finite differences, on the branched rigid-soft manipulator and
// on the tensegrity prism (elastic straight actuators, floating base).
#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/Energy.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include "check.hpp"
#include <iostream>

using namespace std;
using namespace Eigen;
using namespace sorosimpp;

namespace
{
    double rel_error(const MatrixXd& a, const MatrixXd& b)
    {
        return (a - b).cwiseAbs().maxCoeff() / std::max(1.0, b.cwiseAbs().maxCoeff());
    }

    void check_model(Linkage& model, const string& name, bool springs)
    {
        LinkageData data(model);
        srand(5);
        const int n = model.dof();
        const VectorXd q0 = 0.2 * VectorXd::Random(n);
        data.q = q0;
        data.qd = VectorXd::Random(n);

        const Energy e = compute_energy(model, data);
        inverse_dynamics_forward_mass(model, data);
        inverse_dynamics_backward_mass(model, data);
        expect_near(e.kinetic, 0.5 * data.qd.dot(data.M * data.qd), name + " kinetic energy", 1e-12, 1e-12);
        const double bending = 0.5 * q0.dot(model.K * q0);
        if (springs)
            require(e.elastic > bending, name + ": taut springs add elastic energy");
        else
            expect_near(e.elastic, bending, name + " elastic energy", 1e-12, 1e-12);

        // The gradient of the potential is the static generalized force: gravity and
        // springs in ID(q, 0, 0), plus K q.
        const VectorXd qd = data.qd;
        data.qd.setZero();
        inverse_dynamics(model, data);
        const VectorXd force = data.ID + model.K * q0;
        const double h = 1e-6;
        VectorXd grad(n);
        for (int k = 0; k < n; ++k)
        {
            data.q = q0; data.q(k) += h;
            const double plus = compute_energy(model, data).potential();
            data.q = q0; data.q(k) -= h;
            grad(k) = (plus - compute_energy(model, data).potential()) / (2 * h);
        }
        const double err = rel_error(grad, force);
        cout << name << ": dV/dq vs static force, rel error " << err << '\n';
        require(err < 1e-7, name + ": potential gradient");

        // Linear momentum is the rate of sum m p: minus the gravity energy's, per axis.
        data.q = q0;
        data.qd = qd;
        const Vector6d momentum = compute_momentum(model, data);
        const Vector3d g = model.gravity_vector;
        Vector3d linear;
        for (int i = 0; i < 3; ++i)
        {
            model.set_gravity_vector(Vector3d::Unit(i));
            data.q = q0 + h * qd;
            const double plus = -compute_energy(model, data).gravitational;
            data.q = q0 - h * qd;
            linear(i) = (plus + compute_energy(model, data).gravitational) / (2 * h);
        }
        model.set_gravity_vector(g);
        require(rel_error(momentum.tail<3>(), linear) < 1e-7, name + ": linear momentum");
#ifdef EIGEN_RUNTIME_NO_MALLOC
        data.q = q0;
        Eigen::internal::set_is_malloc_allowed(false);
        compute_energy(model, data);
        compute_momentum(model, data);
        Eigen::internal::set_is_malloc_allowed(true);
#endif
    }
}

int main()
{
    try
    {
        DemoLinkage demo = build_demo_linkage();
        demo.S.set_gravity_vector(Vector3d(1.0, -2.0, -9.0));
        check_model(demo.S, "branched manipulator", false);

        HurdfOptions options;
        options.floating_base = true;
        LoadedRobot prism = load_robot(string(ROOT_DIR) + "/models/robots/tensegrity_prism/tensegrity_prism.urdf", options);
        check_model(prism.linkage, "tensegrity prism", true);

        // mass_matrix, gravity_forces and forward_dynamics against the passes they wrap:
        // M qdd + ID(q, qd, 0) = tau (no closures).
        {
            LinkageData d(demo.S);
            const int n = demo.S.dof();
            d.q = 0.3 * VectorXd::Random(n);
            d.qd = VectorXd::Random(n);
            d.u = VectorXd::Random(demo.S.num_actuators());
            const VectorXd qd = d.qd, qdd = forward_dynamics(demo.S, d);
            const MatrixXd M = mass_matrix(demo.S, d);
            d.qdd.setZero();
            inverse_dynamics(demo.S, d);
            compute_tau(demo.S, d);
            require(rel_error(M * qdd + d.ID, d.tau) < 1e-9, "forward_dynamics / mass_matrix");
            d.qd.setZero();
            inverse_dynamics(demo.S, d);
            const VectorXd G = d.ID;
            d.qd = qd;
            require(rel_error(gravity_forces(demo.S, d), G) < 1e-12, "gravity_forces");
        }

        // Floating base at the identity: the root's generalized momentum is the total
        // spatial momentum about the world origin.
        LoadedRobot arm = load_robot(string(ROOT_DIR) + "/models/robots/cable_arm/cable_arm.urdf", options);
        LinkageData data(arm.linkage);
        data.q = 0.3 * VectorXd::Random(arm.linkage.dof());
        data.q.head<6>().setZero();
        data.qd = VectorXd::Random(arm.linkage.dof());
        const Vector6d momentum = compute_momentum(arm.linkage, data);
        inverse_dynamics_forward_mass(arm.linkage, data);
        inverse_dynamics_backward_mass(arm.linkage, data);
        require(rel_error(momentum, data.M.topRows(6) * data.qd) < 1e-12, "spatial momentum vs M");

        cout << "[ok] Energies and momentum\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
