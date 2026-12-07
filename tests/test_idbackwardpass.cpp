#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "demo_linkage.hpp"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    constexpr double TOL = 1.0e-9;          // Exact identities (ID agreement between the two tiers).
    constexpr double FINITE_DIFF_TOL = 1.0e-5;

    void require_near(const MatrixXd& actual, const MatrixXd& expected,
                     double tol, const std::string& message)
    {
        require(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
                message + " size mismatch");
        const double err = (actual - expected).cwiseAbs().maxCoeff();
        if(err > tol)
            throw std::runtime_error(message + " max error = " + std::to_string(err));
    }

    // ID via the cheap (subspace-tier) path -- inverse_dynamics_forward +
    // inverse_dynamics_backward -- used both directly and as the probe function for
    // finite-differencing dID_dq/dqd/dqdd (so the FD check exercises a
    // genuinely independent code path from the one being checked, not the
    // Jacobian tier computing its own reference). Not inverse_dynamics_forward:
    // that cheaper tier never forms S, which inverse_dynamics_backward needs.
    VectorXd id_via_kinematics_tier(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward(model, data);
        inverse_dynamics_backward(model, data);
        return data.ID;
    }

    // Central-difference Jacobian of ID wrt q, qd, or qdd (selected by
    // `wrt`), re-evaluated via the CHEAP kinematics-only tier each time.
    MatrixXd finite_difference_ID(const Linkage& model, const LinkageData& base, int wrt)
    {
        const double eps = 1.0e-6;
        const int n_dof = model.dof();
        MatrixXd jac = MatrixXd::Zero(n_dof, n_dof);
        LinkageData plus(model);
        LinkageData minus(model);
        for(int k = 0; k < n_dof; ++k)
        {
            plus.q = base.q;
            minus.q = base.q;
            plus.qd = base.qd;
            minus.qd = base.qd;
            plus.qdd = base.qdd;
            minus.qdd = base.qdd;

            VectorXd& p = (wrt == 0) ? plus.q : (wrt == 1) ? plus.qd : plus.qdd;
            VectorXd& m = (wrt == 0) ? minus.q : (wrt == 1) ? minus.qd : minus.qdd;
            p(k) += eps;
            m(k) -= eps;

            jac.col(k) = (id_via_kinematics_tier(model, plus) - id_via_kinematics_tier(model, minus))/(2.0*eps);
        }
        return jac;
    }

    void check_correctness(const DemoLinkage& demo)
    {
        const Linkage& model = demo.S;
        LinkageData data(model);
        for(int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.02*(i + 1) - 0.05;
        for(int i = 0; i < data.qd.size(); ++i)
            data.qd(i) = 0.03*(i + 1);
        for(int i = 0; i < data.qdd.size(); ++i)
            data.qdd(i) = -0.01*(i + 1);

        // Tier agreement: inverse_dynamics_backward (kinematics-only precondition)
        // and inverse_dynamics_backward_jacobian (full-Jacobian precondition) must
        // produce the EXACT same ID -- inverse_dynamics_backward_jacobian does not
        // call inverse_dynamics_backward internally (no doubled F_C computation),
        // so this is a genuine cross-check between two independently
        // written accumulation loops.
        LinkageData kin(model);
        kin.q = data.q;
        kin.qd = data.qd;
        kin.qdd = data.qdd;
        const VectorXd ID_kin = id_via_kinematics_tier(model, kin);

        inverse_dynamics_forward_jacobian(model, data);
        inverse_dynamics_backward_jacobian(model, data);
        require_near(data.ID, ID_kin, TOL, "ID (kinematics tier vs Jacobian tier)");
        std::cout << "[ok] inverse_dynamics_backward and inverse_dynamics_backward_jacobian agree on ID exactly\n";

        // Mass matrix (dID_dqdd) symmetry -- a real structural property of
        // a physically valid mass matrix, and a cheap sanity check
        // independent of finite differences.
        {
            const double asym = (data.dID_dqdd - data.dID_dqdd.transpose()).cwiseAbs().maxCoeff();
            require(asym < TOL, "dID_dqdd (mass matrix) is not symmetric, max asymmetry = " + std::to_string(asym));
            require_near(data.M, data.dID_dqdd, TOL, "M vs dID_dqdd");
        }
        std::cout << "[ok] dID_dqdd is symmetric and matches M\n";

        // Finite-difference checks against the independent kinematics-tier
        // probe function above.
        require_near(data.dID_dq, finite_difference_ID(model, data, 0), FINITE_DIFF_TOL, "dID_dq");
        std::cout << "[ok] dID_dq matches finite difference\n";
        require_near(data.dID_dqd, finite_difference_ID(model, data, 1), FINITE_DIFF_TOL, "dID_dqd");
        std::cout << "[ok] dID_dqd matches finite difference\n";
        require_near(data.dID_dqdd, finite_difference_ID(model, data, 2), FINITE_DIFF_TOL, "dID_dqdd");
        std::cout << "[ok] dID_dqdd matches finite difference\n";

        // Repeated calls on the same LinkageData -- no stale-state leaks
        // (backward-pass accumulators are all explicitly zeroed at the top
        // of each call, not just at construction).
        {
            LinkageData repeat(model);
            repeat.q = data.q*1.7;
            repeat.qd = data.qd*0.8;
            repeat.qdd = data.qdd*1.3;
            inverse_dynamics_forward_jacobian(model, repeat);
            inverse_dynamics_backward_jacobian(model, repeat);
            inverse_dynamics_forward_jacobian(model, repeat);
            inverse_dynamics_backward_jacobian(model, repeat);
            const VectorXd ID_ref = id_via_kinematics_tier(model, repeat);
            require_near(repeat.ID, ID_ref, TOL, "repeated-call ID staleness");
        }
        std::cout << "[ok] repeated calls don't accumulate stale state\n";
    }
}

int main()
{
    try
    {
        DemoLinkage demo = build_demo_linkage();
        demo.S.set_gravity_vector(Vector3d(0.5, -1.2, -9.81)); // non-axis-aligned -- exercises the gravity term genuinely

        check_correctness(demo);

        std::cout << "test_idbackwardpass: all inverse_dynamics_backward/inverse_dynamics_backward_jacobian checks passed\n";
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "[FAIL] uncaught exception: " << e.what() << std::endl;
        return 1;
    }
}
