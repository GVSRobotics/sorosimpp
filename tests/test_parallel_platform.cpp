// Hybrid parallel robot (tests/demo_parallel_platform.hpp) against the MATLAB
// model of Mathew et al. 2025 (3LeggedPlatform.mat): the loop closes at q = 0,
// and the static equilibrium under a global point wrench on the platform
// matches the reference solution (StaticsSolution_SoRoSimwithJacobian.mat,
// case 1), q and the closure multipliers.
#include "demo_parallel_platform.hpp"

#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/robot/CollisionData.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"

#include <coal/shape/geometric_shapes.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{

    // Reference case 1: Fp = [M; F] in world axes, the solved q (63) and lambda (10).
    const double WRENCH[6] = {0.0133548540041859, 0.00154184980743843, -0.0303679422759509,
                               -0.430450788791662, -0.102526885309792, 0.298993260684706};
    const double Q_REF[63] = {
        -0.00296376877986474, 0.00532141220716886, -0.00289355096028435, 0.000448057609257635,
        -0.0402266881923642, 0.0400482438293646, 0.000749478790779277, -0.000836094841561881,
        -0.120432716534269, 0.117921019669483, 0.0094743968466496, -0.00825480262227659,
        -0.00167773377236831, 0.000749329323834869, -0.000550595824819071, -0.000150890442144396,
        0.000786509798878536, 4.82248986548939e-05, 0.0468654037252292, 0.126522939262352,
        -0.133453721311383, -0.135722605379802, -0.0181669961576762, 0.0503955702934132,
        0.000102971430239679, 0.000155986498237372, 3.91615405130196e-05, -2.59869001300311e-05,
        0.0118319112760121, 0.0118226986446348, -0.000165723781635502, -0.000233988589190297,
        0.01205362241454, 0.000405510783177083, -0.0121868332710848, -0.000437405309474246,
        -0.00151811729721052, -0.000734547327395423, -9.85932915600561e-08, 0.000180241514102008,
        0.000232244677395564, -1.13973742298221e-05, -0.138972324749863, 0.197893352197999,
        0.0228558045912316, -0.000735705203500741, -0.00111752242741665, -0.000284525132072728,
        0.000185234544082488, -0.201079210067255, -0.199164601573259, 0.0050644063641198,
        0.00449535343901198, 0.00504287186665226, 0.000259525801365052, -0.0051107202316303,
        -0.000278070080537064, -0.00194917706074306, -0.000859124656340439, -1.33124437048121e-06,
        7.30765281616155e-05, -0.00389789008666564, 0.000331629226323949};
    const double LAMBDA[10] = {-0.000356968460447699, 0.00522908818425361, -1.0129830430119,
                                -0.0463786131312149, 0.03010113545161, 0.00221013274651519,
                                -0.0880124451737516, -1.27993789234054, -0.0236791532107854,
                                -0.47448026678816};
}

int main()
{
    try
    {
        ParallelPlatform p = build_parallel_platform();
        const Linkage& model = p.S;
        require(model.dof() == 63, "Expected 63 dof (3 x 18 strain + 3 x 3 spherical), got "
                                   + std::to_string(model.dof()));
        require(model.num_closure_rows() == 10, "Expected 2 revolute closures (10 constraints)");
        require(model.is_fully_assembled(), "Every link instance must be attached");

        // The loop is closed in the reference configuration.
        LinkageData data(model);
        data.q.setZero();
        forward_pose(model, data);
        closure_constraints_equilibrium(model, data);
        const double gap0 = data.constraint_residual.cwiseAbs().maxCoeff();
        std::cout << "Closure residual at q = 0: " << gap0 << '\n';
        require(gap0 < 1e-12, "Closures are not satisfied at q = 0");

        // Static equilibrium under the case-1 wrench, from rest.
        data.q.setZero();
        data.lambda.setZero();
        for (int i = 0; i < 6; ++i) data.point_wrench_values(i) = WRENCH[i];
        EquilibriumWorkspace ws(model);
        EquilibriumOptions options;
        options.method = EquilibriumMethod::TrustRegionDogleg;
        const EquilibriumResult result = solve_equilibrium(model, data, ws, options);
        const double q_err = (data.q - Map<const VectorXd>(Q_REF, 63)).cwiseAbs().maxCoeff();
        const double lambda_err = (data.lambda - Map<const VectorXd>(LAMBDA, 10)).cwiseAbs().maxCoeff();
        std::cout << "Static equilibrium (dogleg): iterations " << result.iterations
                  << ", max |q - q_ref| = " << q_err << ", max |lambda - lambda_ref| = " << lambda_err << '\n';
        require(result.converged, "Static equilibrium did not converge");
        require(q_err < 1e-6 && lambda_err < 1e-6, "Static equilibrium differs from the reference solution");

        std::cout << "[ok] Parallel platform: closed at q = 0, statics match the reference\n";

        // ---- Contact with loop closures (ICF): a downward push presses the
        // ---- platform onto a fixed sphere; the loops must stay closed.
        {
            const int platform_joint = model.rod_last_joint[p.platform_rod];
            LinkageData d0(model);
            forward_pose_jacobian(model, d0);
            const Matrix4d g_com = d0.joints[platform_joint].global.g * p.platform_com;
            Vector3d down = g_com.block<3, 1>(0, 2);       // platform normal (local z), world
            if (down.z() > 0.0) down = -down;
            constexpr double SPHERE_R = 0.02, GAP = 3.0e-4; // the push alone lowers it ~0.9 mm
            Matrix4d g_sphere = Matrix4d::Identity();
            g_sphere.block<3, 1>(0, 3) = g_com.block<3, 1>(0, 3)
                                       + (0.5 * p.thickness + GAP + SPHERE_R) * down;

            auto run = [&](ConstraintSolver method, bool obstacle, Trajectory& traj, double& max_gap, int& contact_steps)
            {
                CollisionModel cm;
                cm.add_link_collision(platform_joint, p.platform_com, coal::Box(0.06, 0.06, p.thickness));
                if (obstacle)
                    cm.add_environment_primitive(coal::Sphere(SPHERE_R), g_sphere);
                build_contact_pairs(model, cm);
                LinkageData data(model);
                StepOptions opt;
                opt.dt = 1.0e-3;
                opt.integrator = Integrator::Imex; // contact: IMEX only
                opt.imex.solver.method = method;
                opt.imex.contact.k = 1.0e4;
                opt.imex.broadphase_margin = 0.01;
                InputFunction push = [](double, GeneralizedData& g)
                {
                    g.point_wrench_values << 0, 0, 0, 0, 0, -5.0;
                };
                std::vector<std::vector<ContactForceSample>> forces;
                rollout(model, &cm, data, 1.0, {push}, opt, traj, &forces);
                max_gap = 0.0;
                LinkageData check(model);
                for (int k = 0; k < traj.Q.cols(); ++k)
                {
                    check.q = traj.Q.col(k);
                    forward_pose(model, check);
                    closure_constraints_equilibrium(model, check);
                    max_gap = std::max(max_gap, check.constraint_residual.cwiseAbs().maxCoeff());
                }
                contact_steps = 0;
                for (const auto& f : forces)
                {
                    double fn = 0.0;
                    for (const ContactForceSample& c : f) fn += std::max(0.0, c.force.dot(c.normal));
                    contact_steps += fn > 1e-6 ? 1 : 0; // a real normal force, not just an admitted pair
                }
            };

            // Platform CoM height at the end of a run.
            auto com_z = [&](const VectorXd& q)
            {
                LinkageData d(model);
                d.q = q;
                forward_pose_jacobian(model, d);
                return (d.joints[platform_joint].global.g * p.platform_com)(2, 3);
            };
            VectorXd lambda_end[2];
            for (ConstraintSolver method : {ConstraintSolver::IcfLagged, ConstraintSolver::NcpAdmm})
            {
                const char* name = method == ConstraintSolver::IcfLagged ? "ICF" : "NCP";
                Trajectory with_obstacle, free;
                double gap_obstacle = 0.0, gap_free = 0.0;
                int contact_steps = 0, contact_steps_free = 0;
                run(method, true, with_obstacle, gap_obstacle, contact_steps);
                run(method, false, free, gap_free, contact_steps_free);
                const double z_obstacle = com_z(with_obstacle.Q.rightCols<1>());
                const double z_free = com_z(free.Q.rightCols<1>());
                lambda_end[method == ConstraintSolver::IcfLagged ? 0 : 1] = with_obstacle.Lambda.rightCols<1>();
                std::cout << "Contact + closures (" << name << "): contact in " << contact_steps << "/"
                          << with_obstacle.T.size() - 1 << " steps, max closure residual " << gap_obstacle
                          << " (no obstacle: " << gap_free << "), final CoM z " << z_obstacle << " vs " << z_free
                          << " without the sphere\n"
                          << "  final lambda = [" << with_obstacle.Lambda.rightCols<1>().transpose() << "]\n";
                require(with_obstacle.Q.allFinite() && with_obstacle.Lambda.allFinite(), "Non-finite contact rollout");
                require(contact_steps > 0, "The platform never touched the sphere");
                require(gap_obstacle < 1e-3 && gap_free < 1e-3, "Loop closures opened under contact");
                require(z_obstacle > z_free + 0.5 * GAP, "The sphere did not hold the platform up");
            }
            const double lambda_diff = (lambda_end[0] - lambda_end[1]).cwiseAbs().maxCoeff();
            std::cout << "  ICF vs NCP final closure forces: max difference " << lambda_diff << '\n';
        }
        std::cout << "[ok] Contact with loop closures (ICF and NCP): loops stay closed, contact supports the platform\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
