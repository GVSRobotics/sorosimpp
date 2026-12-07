// Contact solve: compliant (ICF) and rigid (NCP).
//   2a   contact Jacobian Jc  -- FD vs d/dt(contact-point relative position)
//   2b   lagged_contact_impulse -- FD of G = -d(gamma)/d(vc), symmetry, PSD, for
//                                Hunt-Crossley + Kelvin-Voigt, n = 1 and n = 1.5;
//                                HC(d=0,n=1) == KV(c=0,n=1) equivalence
//   2b'  lagged_contact_moment_impulse -- FD of Gw = -d(moment)/d(omega)
//   2c   free path            -- no contact anywhere == the contact-free rollout()
//   2d   convex Newton solve  -- residual balance + a drop that settles
//   2e   equality-constrained solve -- motion-controlled qd stays exact
//        under a foot contact (KKT via Schur), reaction lambda is finite
//   2e'  position-primary command -- q[known] tracks q_cmd(t) exactly, no drift

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <coal/shape/geometric_shapes.h>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp"
#include "sorosimpp/algorithms/integrators/ImexStepping.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/math/LieBrary.hpp"

#include "demo_a1_quadruped.hpp"
#include "demo_contact_scene.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

static int g_fail = 0;
#define REQUIRE(cond, msg)                                                        \
    do {                                                                          \
        if (!(cond)) { std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__); g_fail = 1; } \
    } while (0)

static auto no_input = [](double, GeneralizedData& g) { g.u.setZero(); };

// One imex_step, with the inputs evaluated the way TimeStepping's step() does:
// inputs at t_next, then the driven dof's position command or, without one,
// their velocity. These tests drive imex_step directly to inspect the contact
// workspace step by step.
static bool contact_step_with(const Linkage& S, const CollisionModel& cm, LinkageData& d, CollisionData& cd,
                            ConstraintWorkspace& cws, double dt, double t_next, const VectorXd& q_n,
                            const VectorXd& qd_n, const InputFunction& inputs, const ImexStepOptions& opt,
                            ConstraintSolveStats* cs = nullptr, std::vector<ContactForceSample>* forces = nullptr,
                            const PositionCommandFunction& q_cmd = {})
{
    d.q = q_n;
    d.qd = qd_n;
    inputs(t_next, d);
    VectorXd q_known, qd_known;
    const VectorXd* qk = nullptr;
    const VectorXd* qdk = nullptr;
    if (q_cmd)
    {
        q_known = d.q;
        q_cmd(t_next, q_known);
        qk = &q_known;
    }
    else if (!S.dof_partition.driven_dofs.empty())
    {
        qd_known = d.qd;
        qdk = &qd_known;
    }
    ImexWorkspace iws;
    iws.resize(S);
    const bool ok = imex_step(S, &cm, d, cd, iws, cws, cws.dae_index, dt, q_n, qd_n, qk, qdk, nullptr, opt, cs, forces);
    for (const ContactConstraint& cc : cws.active())
    {
        const Vector3d vc0 = cc.Jc * qd_n;
        REQUIRE(std::abs(cc.vn0 - cc.normal.dot(vc0)) < 1.0e-12,
                "contact lag sampled the free predictor/new command instead of the full pre-step velocity");
    }
    return ok;
}

// Seed NCP warm-start history as if the previous solve had a contact point of
// `pair` at `witness` carrying `impulse` on B (geometry-A frame) -- per-point cache.
static void seed_ncp_prev_point(ConstraintWorkspace& cws, int slot, int pair, const Vector3d& witness,
                             const Vector3d& impulse)
{
    cws.ncp_prev_pair[slot] = pair;
    cws.ncp_prev_witness[slot] = witness;
    cws.ncp_prev_impulse[slot] = impulse;
    cws.ncp_n_prev = std::max(cws.ncp_n_prev, slot + 1);
}

int main()
{
    // A separating speculative contact must not acquire a repulsive HC force
    // from multiplying a negative penetration by a negative rate factor.
    {
        ContactParams p;
        p.k = 1.0e4;
        p.d = 80.0;
        p.mu = 0.0;
        for (double exponent : {1.0, 1.5})
        {
            p.n = exponent;
            Vector3d impulse;
            Matrix3d G;
            double gn = -1.0;
            lagged_contact_impulse(p, 0.01, Vector3d(0, 0, 0.1), Vector3d::UnitZ(),
                                 -0.002, 0.0, impulse, &G, &gn);
            REQUIRE(gn == 0.0 && impulse.isZero(0.0), "separated HC contact generated a normal impulse");
            REQUIRE(G.isZero(0.0), "inactive HC normal law has a nonzero derivative");
        }
    }

    // A linear normal-only problem is solved by one Newton update. Statistics
    // must describe the returned velocity, including at the iteration limit.
    {
        Linkage S;
        const Rod slider(std::vector<int>{0, 0, 0, 0, 0, 1}, Vector6d::Zero(),
                         MatrixXd::Zero(1, 1), MatrixXd::Zero(1, 1));
        S.add_rod(slider, Linkage::NO_PARENT);
        S.precompute_joints();
        S.D(0, 0) = 2.0;
        S.is_damped = false;
        ConstraintWorkspace cws;
        cws.resize(S, 1);
        ContactConstraint& cc = cws.active_pool[0];
        cc.normal = Vector3d::UnitZ();
        cc.depth0 = 0.01;
        cc.Jc.setZero(); cc.Jc(2, 0) = 1.0;
        cc.Jcw.setZero();
        cws.n_active = 1;
        ContactParams p;
        p.k = 100.0; p.d = p.mu = 0.0;
        IcfOptions opt;
        opt.newton_max_iters = 1;
        opt.newton_tol = 1.0e-12;
        const auto st = solve_constraints(S, p, 0.1, MatrixXd::Identity(1, 1),
                                     VectorXd::Zero(1), cws, {ConstraintSolver::IcfLagged, opt});
        REQUIRE(std::abs(cws.qd(0) - 0.05) < 1.0e-12, "single Newton update missed the linear contact solution");
        REQUIRE(st.converged && st.residual < opt.newton_tol, "ICF reported failure after converging on its last update");

        // Reuse the same workspace and dt while changing the public damping
        // toggle. Its cached contact matrix must follow the model each time.
        opt.newton_max_iters = 3;
        for (bool damped : {true, false, true})
        {
            S.is_damped = damped;
            const auto toggled = solve_constraints(S, p, 0.1, MatrixXd::Identity(1, 1),
                                              VectorXd::Zero(1), cws, {ConstraintSolver::IcfLagged, opt});
            const double expected = 0.1 / (2.0 + (damped ? 0.2 : 0.0));
            REQUIRE(toggled.converged && std::abs(cws.qd(0) - expected) < 1.0e-12,
                    "cached contact matrix ignored a damping toggle");
        }
    }

    // ICF Eq. 18: gamma_n0 = h*fn(depth_n, vn_n). Analytic slider/spin
    // responses check damping, exponent, separation, independence from stored
    // impulses, and use of the start state rather than the free velocity.
    {
        Linkage S;
        const Rod slider_spin(std::vector<int>{0, 0, 1, 1, 0, 1}, Vector6d::Zero(),
                              MatrixXd::Zero(3, 3), MatrixXd::Zero(3, 3));
        S.add_rod(slider_spin, Linkage::NO_PARENT);
        S.precompute_joints();
        struct Case { double depth, vn0; double force[4]; }; // HC linear/Hertz, KV linear/Hertz
        const Case cases[] = {
            { .04, -.1, {80, 16, 50, 18}},
            { .04,   0, {40,  8, 40,  8}},
            { .04,  .1, { 0,  0, 30,  0}},
            { .04,   1, { 0,  0,  0,  0}},
            {   0,   0, { 0,  0,  0,  0}},
            {-.04,  .1, { 0,  0,  0,  0}},
            {-.04,  -1, { 0,  0, 60,100}},
        };
        constexpr double dt = 0.01;
        const VectorXd qd_free = Vector3d(2.0, 1.0, -0.3); // spin, slip, free normal speed
        for (int law = 0; law < 2; ++law)
            for (int exponent = 0; exponent < 2; ++exponent)
              for (double stale_lag : {0.0, 0.3})
                for (const Case& c : cases)
                {
                    ConstraintWorkspace cws;
                    cws.resize(S, 1);
                    cws.n_active = 1;
                    ContactConstraint& cc = cws.active_pool[0];
                    cc.normal = Vector3d::UnitZ();
                    cc.depth0 = c.depth;
                    cc.vn0 = c.vn0; cc.gamma_n0 = stale_lag;
                    cc.Jc.setZero(); cc.Jc(0, 1) = 1.0; cc.Jc(2, 2) = 1.0;
                    cc.Jcw.setZero(); cc.Jcw(2, 0) = 1.0;
                    ContactParams p;
                    p.normal_model = law == 0 ? ContactParams::NormalModel::HuntCrossley
                                             : ContactParams::NormalModel::KelvinVoigt;
                    p.k = 1000.0; p.n = exponent == 0 ? 1.0 : 1.5; p.d = 10.0; p.c = 100.0;
                    p.mu = 0.5; p.mu_spin = 0.1;
                    p.eps_s = 0.0; // nonzero slip: exact Coulomb sliding branch
                    p.eps_w = 1.0e-6; // spin >> eps_w: saturation error below 1e-13
                    IcfOptions opt;
                    opt.newton_tol = 1.0e-12;
                    const auto st = solve_constraints(S, p, dt, MatrixXd::Identity(3, 3),
                                                 qd_free, cws, {ConstraintSolver::IcfLagged, opt});
                    const double budget = dt * c.force[2 * law + exponent];
                    REQUIRE(st.converged && std::abs(cc.gamma_n0 - budget) < 1.0e-12,
                            "ICF lag must use the full old-state normal law, independent of history");
                    REQUIRE(std::abs(cws.qd(1) - (1.0 - p.mu * budget)) < 1.0e-10 &&
                                std::abs(cc.impulse.x() + p.mu * budget) < 1.0e-10,
                            "old-state lag budget must determine sliding impulse");
                    REQUIRE(std::abs(cws.qd(0) - (2.0 - p.mu_spin * budget)) < 1.0e-11 &&
                                std::abs(cc.moment_impulse.z() + p.mu_spin * budget) < 1.0e-11,
                            "old-state lag budget must determine spin resistance");
                }
    }

    // Speculative NCP admission alone is not an impact: allow a slow approach
    // while the next position still lies outside the surface, even with e > 0.
    {
        ConstraintWorkspace cws;
        cws.resize_reduced(1, 1);
        ContactConstraint& cc = cws.active_pool[0];
        cc.normal = Vector3d::UnitZ();
        cc.depth0 = -0.002;
        cc.Jc.setZero(); cc.Jc(2, 0) = 1.0;
        cc.Jcw.setZero();
        cws.n_active = 1;
        ContactParams p;
        p.mu = 0.0;
        for (double restitution : {0.0, 0.8})
        {
            NcpAdmmOptions opt;
            opt.restitution = restitution; // default baumgarte: it must not scale the gap
            opt.eps_abs = 1.0e-10;
            const VectorXd qd_free = VectorXd::Constant(1, -0.05);
            const auto st = solve_constraints_ncp_admm(p, 0.004, MatrixXd::Identity(1, 1), qd_free, cws, opt);
            REQUIRE(st.converged, "speculative NCP contact did not converge");
            REQUIRE((cws.qd - qd_free).norm() < 1.0e-8, "NCP stopped a separated body before impact");
            REQUIRE(cc.impulse.norm() < 1.0e-8, "NCP applied restitution before touching");

            // Fast approach must close only the available 2 mm gap in this
            // step; speculative admission must not cause a restitution bounce.
            const auto fast = solve_constraints_ncp_admm(p, 0.004, MatrixXd::Identity(1, 1),
                                                  VectorXd::Constant(1, -1.0), cws, opt);
            REQUIRE(fast.converged && std::abs(cws.qd(0) + 0.5) < 1.0e-8,
                    "NCP speculative contact did not limit approach to the available gap");
            REQUIRE(std::abs(cc.impulse.z() - 0.5) < 1.0e-8,
                    "NCP speculative normal impulse must act on B along A-to-B normal");

            const auto separating = solve_constraints_ncp_admm(p, 0.004, MatrixXd::Identity(1, 1),
                                                        VectorXd::Constant(1, 0.05), cws, opt);
            REQUIRE(separating.converged && std::abs(cws.qd(0) - 0.05) < 1.0e-8 &&
                        cc.impulse.norm() < 1.0e-8,
                    "NCP applied an impulse to a separating speculative contact");
        }
    }

    // A point mass gives independent Coulomb solutions: the normal impulse
    // removes approach velocity (with compliance R_N when enabled), and the
    // tangential impulse either stops sliding or saturates at mu*p_N.
    // An exact warm-start impulse must remain a fixed point of the solve,
    // even when sliding leaves a nonzero contact velocity / dual multiplier.
    {
        constexpr double mass = 2.0, dt = 0.1;
        const MatrixXd A = mass * MatrixXd::Identity(3, 3);
        auto point_contact = [](ConstraintWorkspace& cws, const Vector3d& separating_normal) {
            cws.resize_reduced(3, 1);
            cws.n_active = 1;
            auto& cc = cws.active_pool[0];
            cc.pair = 0;
            cc.normal = separating_normal;
            cc.depth0 = 0.0;
            cc.Jc.setIdentity();
            cc.Jcw.setZero();
        };
        ContactParams params;
        params.k = 200.0;
        params.mu = 0.4;
        NcpAdmmOptions opt;
        opt.eta = 0.03; // proximal regularization is not physical compliance
        opt.rho0 = 0.8;
        opt.tau = 0.7;
        opt.eps_abs = 1.0e-10;
        opt.eps_rel = 0.0; // tight absolute solves; the default relative stop (1e-6) would end them early
        const Vector3d normal = Vector3d(0.3, -0.4, 0.5).normalized();
        const Vector3d tangent = normal.cross(Vector3d::UnitY()).normalized();
        int cases = 0;
        for (bool rigid : {true, false})
        {
            opt.rigid = rigid;
            const double compliance = rigid ? 0.0 : 1.0 / (dt * dt * params.k);
            for (int regime : {0, 1, 2}) // separating, sticking, sliding
            {
                const double approach = regime == 0 ? -0.4 : 0.6;
                const double tangent_speed = regime == 1 ? 0.1 : 0.8;
                const VectorXd v_free = tangent_speed * tangent - approach * normal;
                const double pn = std::max(approach, 0.0) / (1.0 / mass + compliance);
                const double pt = std::min(mass * tangent_speed, params.mu * pn);
                const Vector3d expected_impulse = pn * normal - pt * tangent;
                const VectorXd expected_velocity = v_free + expected_impulse / mass;

                ConstraintWorkspace warm;
                point_contact(warm, normal);
                seed_ncp_prev_point(warm, 0, 0, Vector3d::Zero(), expected_impulse);
                opt.max_iters = 1000;
                const auto ws = solve_constraints_ncp_admm(params, dt, A, v_free, warm, opt);
                REQUIRE(ws.converged, "NCP warm solve from the exact impulse did not converge");
                REQUIRE((warm.active_pool[0].impulse - expected_impulse).norm() < 1.0e-9 &&
                        (warm.qd - expected_velocity).norm() < 1.0e-9,
                        "NCP warm solve moved away from the analytic Coulomb solution");

                ConstraintWorkspace cold;
                point_contact(cold, normal);
                opt.max_iters = 1000;
                const auto cs = solve_constraints_ncp_admm(params, dt, A, v_free, cold, opt);
                REQUIRE(cs.converged, "NCP cold point-mass solve did not converge");
                REQUIRE((cold.active_pool[0].impulse - expected_impulse).norm() < 1.0e-8 &&
                        (cold.qd - expected_velocity).norm() < 1.0e-8,
                        "NCP cold solve disagrees with the analytic Coulomb solution");
                REQUIRE((cold.qd - warm.qd).norm() < 1.0e-8,
                        "NCP warm start changed the physical point-mass solution");
                ++cases;
            }
        }

        // A sliding impulse of one solve is tensile after the normal rotates and the
        // friction coefficient changes: warm-started from it, the solution must obey
        // the rotated normal and cone.
        ConstraintWorkspace warm;
        point_contact(warm, Vector3d::UnitZ());
        params.mu = 0.8;
        opt.rigid = true;
        const VectorXd previous_v = Vector3d(0.8, 0.0, -0.6);
        const auto previous = solve_constraints_ncp_admm(params, dt, A, previous_v, warm, opt);
        REQUIRE(previous.converged, "NCP previous contact for rotated-cone test did not converge");
        const Vector3d previous_impulse = warm.active_pool[0].impulse;
        REQUIRE(previous_impulse.x() < 0.0, "rotated-cone test needs a tensile historical normal impulse");
        warm.active_pool[0].normal = Vector3d::UnitX();
        const VectorXd v_free = Vector3d(-0.6, 0.8, 0.0);
        for (double mu : {0.0, 0.25})
        {
            params.mu = mu;
            seed_ncp_prev_point(warm, 0, 0, Vector3d::Zero(), previous_impulse);
            const Vector3d expected_impulse(1.2, -mu * 1.2, 0.0);
            const auto ws = solve_constraints_ncp_admm(params, dt, A, v_free, warm, opt);
            const Vector3d impulse = warm.active_pool[0].impulse;
            REQUIRE(ws.converged && (impulse - expected_impulse).norm() < 1.0e-8,
                    "NCP stale impulse did not resolve to the current normal/friction solution");
            REQUIRE(impulse.x() >= -1.0e-10 && impulse.tail<2>().norm() <= mu * impulse.x() + 1.0e-9,
                    "NCP rotated warm start returned an impulse outside the current cone");

            ConstraintWorkspace cold;
            point_contact(cold, Vector3d::UnitX());
            const auto cs = solve_constraints_ncp_admm(params, dt, A, v_free, cold, opt);
            REQUIRE(cs.converged && (warm.qd - cold.qd).norm() < 1.0e-8,
                    "NCP rotated-cone warm start changed the cold physical solution");
            ++cases;
        }
        std::printf("NCP point-mass warm starts: %d analytic/current-cone cases\n", cases);
    }

    // Golden iterates from an independent scalar dense calculation of the
    // ADMMConstraintSolverTpl equations, not captured from this implementation:
    // https://github.com/stack-of-tasks/pinocchio/blob/bd73985e42ddb85fb2e5da94948656572609f502/include/pinocchio/src/algorithm/solvers/admm-solver.hxx
    // Manual proximal rule, no Anderson acceleration, two Coulomb cones.
    // x <- raw impulse guess; y <- cone projection; z <- (G+R)y+g+Gamma(...).
    // Each sweep is y, then x, then z. At this pinned revision the initial
    // x/z are used for BOTH first sweeps (k=0,1); subsequent sweeps use the
    // preceding x/z. OSQP uses rho *= sqrt(r_prim/(r_dual+1e-8)), outside
    // the alpha=10 residual tube, first eligible after the second sweep.
    // Dense off-diagonal inertia couples both contacts, so update ordering,
    // compliance and dual initialization affect the intermediate solutions.
    {
        struct Golden {
            NcpAdmmUpdateRule rule;
            bool rigid, warm;
            double momentum;
            int updates;
            double rho, primal, dual, complementarity;
            double x[6], y[6], z[6];
            double relative_tol = 0.0;
            bool converged = false;
        };
        const Golden cases[] = {
            {NcpAdmmUpdateRule::Constant, true, false, 0, 1,
             0.059999999999999998, 10.925767050166039, 0.021117783893026446, 0.29347857678708600,
             {-0.25621270765907961, -0.064594910763627861, 0.50280437840539161, 0.092973151146943933, -0.040300914987101671, 0.33440935583164416},
             {-5.3504524432516840, 2.0064196662193816, 11.428571428571431, 2.1263097358150027, -3.7210420376762543, 8.5714285714285730},
             {0.58604193110511071, -0.21301738776671361, 0.28608240337285018, -0.31459986344394159, 0.54540887284705564, 0.29906769446999842}}, // constant cold rigid, one update
            {NcpAdmmUpdateRule::Constant, true, false, 0, 2,
             0.059999999999999998, 10.925767050166039, 0.021117783893026446, 0.29347857678708600,
             {-0.25621270765907961, -0.064594910763627861, 0.50280437840539161, 0.092973151146943933, -0.040300914987101671, 0.33440935583164416},
             {-5.3504524432516840, 2.0064196662193816, 11.428571428571431, 2.1263097358150027, -3.7210420376762543, 8.5714285714285730},
             {0.58604193110511071, -0.21301738776671361, 0.28608240337285018, -0.31459986344394159, 0.54540887284705564, 0.29906769446999842}}, // constant cold rigid, repeated startup
            {NcpAdmmUpdateRule::Constant, true, false, 0, 4,
             0.059999999999999998, 0.19976325425142810, 0.00047804284383810120, 0.00041854028412657840,
             {-0.25327033569802659, -0.082670449947088651, 0.67106910974881662, 0.10505338331933967, -0.023733145793899096, 0.45648398558988118},
             {-0.34630674217355828, 0.11709280430433945, 0.73113359790045962, 0.12119679640084048, -0.20497326528132395, 0.47624658712862100},
             {0.57326182271945658, -0.19405615616284921, 0.30203573479059015, -0.31196436471993538, 0.52773029604180011, 0.30618578192375329}}, // constant cold rigid, four updates
            {NcpAdmmUpdateRule::Constant, false, true, 0, 4,
             0.059999999999999998, 0.42954838638261372, 0.00045136856034887120, 0.00010617591629380474,
             {-0.067012926739583242, -0.023447090061301717, 0.34083254033970983, -0.15598739926814398, 0.14902145728756638, 0.42954838638261372},
             {-0.16186873585504705, 0.051783233481331813, 0.33989993184520129, 0.0, 0.0, 0.0},
             {0.73221444098146160, -0.23428684644373077, 0.38407945474564253, -0.47967558840868546, 0.71941805026197336, 0.83932226325569825}}, // constant invalid compliant, four updates
            {NcpAdmmUpdateRule::Osqp, true, false, 0, 5,
             1.3647495043239597, 0.025084328431887015, 0.018060887761450796, 0.016138279926844940,
             {-0.29012397550229613, 0.029740347925729986, 0.61462695187672978, 0.10444464018716719, -0.12826415125565613, 0.38317870813897148},
             {-0.30478008093780112, 0.050050067726564743, 0.61772455679173499, 0.11070716032706426, -0.15334847968754314, 0.37826885449459430},
             {0.54143508016124120, -0.10047625592657868, 0.24915504709842740, -0.30083800462074095, 0.42782862240017233, 0.24533213806864398}}, // OSQP cold rigid, five updates
            {NcpAdmmUpdateRule::Osqp, false, true, 0.15, 5,
             1.9911068370690941, 0.10163496926532151, 0.059073506262676989, 0.0042060720246334532,
             {-0.13210490765813623, 0.030741319667930523, 0.30273918601172156, 0.0068621995217095560, -0.016601077412769411, 0.21174565848144991},
             {-0.14432550232264507, 0.040108511379866485, 0.29959000855030338, 0.028582352093430567, -0.047054650341064791, 0.11011068921612840},
             {0.68646823015211100, -0.19866993469351155, 0.34325962990128228, -0.38377075229004315, 0.60719463467735157, 0.38800237039218921}}, // OSQP invalid compliant, dual momentum
            {NcpAdmmUpdateRule::Osqp, true, true, 0.25, 8,
             0.80447671979454216, 0.051624063057997133, 0.010725648601510950, 0.0038735461195893994,
             {-0.28368734066219170, 0.033262496265393869, 0.63763599775581792, 0.081429203269865136, -0.10156944538337001, 0.39873986132538675},
             {-0.30929892973793316, 0.056167402652433605, 0.62871489582401829, 0.10857535451425182, -0.15319350844136714, 0.37553619605290084},
             {0.55120865888562132, -0.10374368677997241, 0.27427649115585939, -0.32108032649681456, 0.45525017634981085, 0.27108479636964072}}, // OSQP invalid rigid, dual momentum
            {NcpAdmmUpdateRule::Osqp, false, true, 0.15, 7,
             1.9911068370690941, 0.015234710063514026, 0.024459565200131771, 0.0021996324876948220,
             {-0.14289296206441782, 0.035426205515805817, 0.30755708515459040, 0.041139537459520134, -0.062816116101758454, 0.19984815750066268},
             {-0.14803444299928067, 0.040422361994650387, 0.30690821861484147, 0.049435469947109047, -0.078050826165272480, 0.18477875585654432},
             {0.67119321811323196, -0.18467774066168396, 0.34147451015273517, -0.35778660619559227, 0.56240755028733369, 0.32137942587936158}, 0.1, true}, // relative-progress exit; complementarity > 0.002
        };
        MatrixXd A(6, 6);
        A << 2.0, 0.2, 0.1, 0.4, -0.1, 0.15,
             0.2, 1.5, -0.1, 0.05, 0.3, -0.2,
             0.1, -0.1, 1.0, 0.12, 0.08, 0.25,
             0.4, 0.05, 0.12, 1.8, 0.1, -0.05,
             -0.1, 0.3, 0.08, 0.1, 1.3, 0.2,
             0.15, -0.2, 0.25, -0.05, 0.2, 0.9;
        VectorXd v_free(6);
        v_free << 0.8, -0.3, -0.6, -0.4, 0.7, -0.45;
        ContactParams params;
        params.mu = 0.5;
        params.k = 100.0; // dt=0.1 -> R_N=1 in the compliant cases
        double worst = 0.0;
        for (const Golden& expected : cases)
        {
            ConstraintWorkspace cws;
            cws.resize_reduced(6, 2);
            cws.n_active = 2;
            for (int i = 0; i < 2; ++i)
            {
                auto& cc = cws.active_pool[i];
                cc.pair = i;
                cc.normal = Vector3d::UnitZ(); // local contact frame is identity
                cc.depth0 = 0.0;
                cc.Jc.setZero();
                cc.Jc.middleCols<3>(3 * i).setIdentity();
                cc.Jcw.setZero();
            }
            if (expected.warm)
            {
                // Both warm-start guesses violate the friction cones.
                seed_ncp_prev_point(cws, 0, 0, Vector3d::Zero(), Vector3d(0.9, -0.4, -0.2));
                seed_ncp_prev_point(cws, 1, 1, Vector3d::Zero(), Vector3d(-0.7, 0.6, 0.1));
            }
            NcpAdmmOptions opt;
            opt.polish = false; // golden iterates pin the plain ADMM sequence
            opt.update_rule = expected.rule;
            opt.rigid = expected.rigid;
            opt.eta = 0.03;
            opt.tau_prox = 0.6;
            opt.tau = 0.7;
            opt.rho0 = 0.06;
            opt.warmstart_rho = false;
            opt.alpha = 10.0;
            opt.dual_momentum = expected.momentum;
            opt.max_iters = expected.converged ? 20 : expected.updates;
            opt.eps_abs = 1.0e-14;
            opt.eps_rel = expected.relative_tol;
            const auto st = solve_constraints_ncp_admm(params, 0.1, A, v_free, cws, opt);
            const Map<const VectorXd> x(expected.x, 6), y(expected.y, 6), z(expected.z, 6);
            const double state_error = std::max({(cws.ncp_f.head(6) - x).lpNorm<Infinity>(),
                                                (cws.ncp_y.head(6) - y).lpNorm<Infinity>(),
                                                (cws.ncp_z.head(6) - z).lpNorm<Infinity>()});
            worst = std::max(worst, state_error);
            REQUIRE(state_error < 2.0e-11, "NCP iterates differ from pinned golden equations");
            REQUIRE(std::abs(cws.ncp_rho_warm - expected.rho) < 2.0e-11,
                    "NCP penalty adaptation differs from pinned golden equations");
            REQUIRE(std::abs(st.r_prim - expected.primal) < 2.0e-11 &&
                    std::abs(st.r_dual - expected.dual) < 2.0e-11 &&
                    std::abs(st.r_comp - expected.complementarity) < 2.0e-11,
                    "NCP stopping residuals differ from pinned golden equations");
            REQUIRE(st.converged == expected.converged && st.iters == expected.updates,
                    "NCP stopping or update count differs from the pinned reference");
            REQUIRE((A * (cws.qd - v_free) - y).norm() < 2.0e-11,
                    "NCP returned velocity does not use the projected contact impulse");
        }
        std::printf("NCP golden iterates: %zu cases, max error = %.2e\n",
                    sizeof(cases) / sizeof(cases[0]), worst);
    }


    // Spectral golden cases from the same pinned equations. Isotropic
    // G=0.5*I gives exact L=0.53 and the prescribed lower bound m=eta=0.03.
    // All runs begin with cached rho=0.2, outside the configured upper bound.
    // They distinguish explicit rho0 from reuse, multiplicative updates,
    // update frequency, clamp-before-geometric-momentum, and ratio rejection.
    {
        struct SpectralGolden {
            bool reuse;
            double ratio, rho;
            double x[3], y[3], z[3];
        };
        const SpectralGolden cases[] = {
            {false, 1.1, 0.052636194885267877,
             {-0.47898618629665624, 0.17961981986124598, 1.1972217523539226},
             {-0.54428289137693764, 0.20410608426635166, 1.1625887656092027},
             {0.56042010722688240, -0.21015754021008093, 0.29916320410754416}}, // adapted
            {true, 1.1, 0.059999999999999998,
             {-0.48434490284868631, 0.18162933856825736, 1.1970050174028970},
             {-0.54533835698073507, 0.20450188386777557, 1.1648432411271770},
             {0.55773508294445884, -0.20915065610417199, 0.29770543052344822}}, // warm reused and clamped
            {false, 1.2, 0.040000000000000001,
             {-0.47462045134213060, 0.17798266925329895, 1.1978108520801232},
             {-0.54361348872065940, 0.20385505827024725, 1.1611589209086106},
             {0.56262010889882930, -0.21098254083706100, 0.30037828404429162}}, // ratio rejection
        };
        ContactParams params;
        params.mu = 0.5;
        const MatrixXd A = 2.0 * MatrixXd::Identity(3, 3);
        const VectorXd v_free = Vector3d(0.8, -0.3, -0.6);
        for (const SpectralGolden& expected : cases)
        {
            ConstraintWorkspace cws;
            cws.resize_reduced(3, 1);
            cws.n_active = 1;
            auto& cc = cws.active_pool[0];
            cc.pair = 0;
            cc.normal = Vector3d::UnitZ();
            cc.depth0 = 0.0;
            cc.Jc.setIdentity();
            cc.Jcw.setZero();
            cws.ncp_rho_warm = 0.2;
            cws.ncp_p_warm = 0.9; // must not reset rho from a spectral exponent
            NcpAdmmOptions opt;
            opt.polish = false; // golden iterates pin the plain ADMM sequence
            opt.update_rule = NcpAdmmUpdateRule::Spectral;
            opt.rho0 = 0.04;
            opt.warmstart_rho = expected.reuse;
            opt.eta = 0.03;
            opt.tau_prox = 0.6;
            opt.tau = 0.7;
            opt.alpha = 2.0;
            opt.p_step = 0.1;
            opt.rho_min = 0.02;
            opt.rho_max = 0.06;
            opt.rho_min_update_frequency = 2;
            opt.rho_momentum = 0.5;
            opt.rho_update_ratio = expected.ratio;
            opt.max_iters = 8;
            opt.eps_abs = 1.0e-14;
            const auto st = solve_constraints_ncp_admm(params, 0.1, A, v_free, cws, opt);
            const Map<const Vector3d> x(expected.x), y(expected.y), z(expected.z);
            REQUIRE((cws.ncp_f.head<3>() - x).norm() < 2.0e-11 &&
                    (cws.ncp_y.head<3>() - y).norm() < 2.0e-11 &&
                    (cws.ncp_z.head<3>() - z).norm() < 2.0e-11,
                    "NCP spectral controls differ from pinned golden iterates");
            REQUIRE(std::abs(cws.ncp_rho_warm - expected.rho) < 2.0e-11,
                    "NCP spectral rho reuse/adaptation differs from the reference");
            REQUIRE(st.iters == 8 && !st.converged,
                    "NCP spectral golden case did not honor the update budget");
        }
        std::printf("NCP spectral golden controls: 3 cases\n");
    }


    // Invalid public solver settings fail before changing cached warm state,
    // including on the contact-free path.
    for (int invalid_case : {0, 1, 2})
    {
        ConstraintWorkspace cws;
        cws.resize_reduced(3, 1);
        cws.ncp_rho_warm = 0.6;
        const Vector3d history(0.1, 0.2, 0.3);
        seed_ncp_prev_point(cws, 0, 0, Vector3d::Zero(), history);
        NcpAdmmOptions opt;
        if (invalid_case == 0) { opt.rho_min = 0.2; opt.rho_max = 0.1; }
        if (invalid_case == 1) opt.tau = 0.0;
        if (invalid_case == 2) opt.alpha = 1.0; // primal/dual ratio must be > 1
        bool rejected = false;
        try
        {
            solve_constraints_ncp_admm(ContactParams{}, 0.1, MatrixXd::Identity(3, 3),
                                VectorXd::Zero(3), cws, opt);
        }
        catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected, "NCP accepted an invalid penalty-option domain");
        REQUIRE(cws.ncp_rho_warm == 0.6 && cws.ncp_n_prev == 1 && (cws.ncp_prev_impulse[0] - history).isZero(0.0),
                "NCP invalid options mutated the warm-start history");
    }

    // The user-selected Lanczos iteration count must stay within the fixed
    // scratch capacity, including with more than 32 contact-space rows.
    for (int power_iters : {-3, 0, 1, ConstraintWorkspace::NCP_LANCZOS_CAP, 1000})
    {
        constexpr int n_contacts = 16;
        ConstraintWorkspace cws;
        cws.resize_reduced(n_contacts, n_contacts);
        cws.n_active = n_contacts;
        MatrixXd A = MatrixXd::Zero(n_contacts, n_contacts);
        for (int i = 0; i < n_contacts; ++i)
        {
            A(i, i) = 1.0 + i;
            auto& cc = cws.active_pool[i];
            cc.normal = Vector3d::UnitZ();
            cc.depth0 = 0.0;
            cc.Jc.setZero(); cc.Jc(2, i) = 1.0;
            cc.Jcw.setZero();
        }
        ContactParams p;
        p.mu = 0.0;
        NcpAdmmOptions opt;
        opt.update_rule = NcpAdmmUpdateRule::Spectral;
        opt.power_iters = power_iters;
        opt.max_iters = 500;
        opt.eps_abs = 1.0e-8;
        const auto st = solve_constraints_ncp_admm(p, 0.01, A, VectorXd::Constant(n_contacts, -0.1), cws, opt);
        REQUIRE(st.converged && cws.qd.allFinite() && cws.qd.norm() < 1.0e-6,
                "bounded Lanczos solve failed independent inelastic contacts");
    }

    // The IMEX predictor must preserve velocity commands from inputs(), with
    // position commands taking priority when supplied. Keep the ground far
    // away to isolate command handling from the contact constitutive law.
    {
        A1Quadruped scene = build_a1_quadruped(2.0);
        Linkage& S = scene.S;
        const auto& known = S.dof_partition.driven_dofs;
        LinkageData data(S);
        data.q.setZero(); data.qd.setZero();
        data.qdd.setZero(); data.u.setZero();
        CollisionData cd(scene.cm);
        ConstraintWorkspace cws;
        cws.resize(S, 4);
        ImexStepOptions opt;
        const double dt = 0.002;
        auto inputs = [&](double t, GeneralizedData& g) {
            g.u.setZero();
            for (int k : known) g.qd(k) = 0.1 + t;
        };
        for (int step = 1; step <= 3; ++step)
        {
            const VectorXd q_n = data.q, qd_n = data.qd;
            ConstraintSolveStats st;
            cws.qd_prev_valid = true;
            cws.reduced->qd_prev_valid = true;
            const bool ok = contact_step_with(S, scene.cm, data, cd, cws, dt, step * dt,
                                                q_n, qd_n, inputs, opt, &st);
            REQUIRE(ok && cws.active().empty(), "command regression needs a successful free step");
            for (int k : known)
                REQUIRE(std::abs(data.qd(k) - (0.1 + step * dt)) < 1.0e-12,
                        "contact predictor discarded a prescribed velocity");
            REQUIRE(st.converged, "empty contact solve should report convergence");
            REQUIRE(!cws.qd_prev_valid && !cws.reduced->qd_prev_valid,
                    "contact-free step retained a stale Newton warm start");
        }
        const VectorXd q_n = data.q, qd_n = data.qd;
        PositionCommandFunction command = [&](double, VectorXd& q) {
            for (int k : known) q(k) = q_n(k) + 0.0003;
        };
        REQUIRE(contact_step_with(S, scene.cm, data, cd, cws, dt, 4 * dt,
                                    q_n, qd_n, inputs, opt, nullptr, nullptr, command),
                "position-command regression failed its free solve");
        for (int k : known)
            REQUIRE(std::abs(data.q(k) - (q_n(k) + 0.0003)) < 1.0e-12,
                    "velocity input overrode a position command");
    }

    // ============ 2b: HC + KV normal law, n = 1 and n = 1.5 =============
    {
        const double dt = 0.01, h = 1.0e-7;
        const Vector3d n = Vector3d(0.2, -0.3, 1.0).normalized();

        struct Case { Vector3d vc; double depth0, gn0; };
        const Case cases[] = {
            {Vector3d(-0.30, 0.20, 0.15), 0.0020, 4.0},   // in contact, sliding
            {Vector3d(0.00, 0.00, 0.05), 0.0010, 2.0},    // in contact, vt ~ 0
            {Vector3d(-0.10, -0.10, -0.40), -0.0100, 0.0}, // separated (fn < 0)
            {Vector3d(0.05, -0.02, -0.001), 0.0005, 1.0}, // shallow, slow approach
        };

        struct Law { const char* label; ContactParams::NormalModel model; double n; };
        const Law laws[] = {
            {"HC   n=1  ", ContactParams::NormalModel::HuntCrossley, 1.0},
            {"HC   n=1.5", ContactParams::NormalModel::HuntCrossley, 1.5},
            {"KV   n=1  ", ContactParams::NormalModel::KelvinVoigt,  1.0},
            {"KV   n=1.5", ContactParams::NormalModel::KelvinVoigt,  1.5},
        };

        for (const Law& law : laws)
        {
            ContactParams p;
            p.normal_model = law.model;
            p.n = law.n;
            p.k = 1.0e4;
            p.d = 0.8; // H-C dissipation [s/m] (ignored by KV)
            p.c = 40.0; // KV damping [N*s/m] (ignored by HC)
            p.mu = 0.5;
            p.eps_s = 1.0e-4;

            double gerr = 0.0, symerr = 0.0, mineig = 1.0e9;
            for (const Case& c : cases)
            {
                Vector3d g0;
                Matrix3d G;
                lagged_contact_impulse(p, dt, c.vc, n, c.depth0, c.gn0, g0, &G);
                REQUIRE(g0.dot(n) >= -1.0e-10, "normal impulse on B points against the A-to-B normal");
                const Vector3d vt = c.vc - n * n.dot(c.vc);
                REQUIRE(g0.dot(vt) <= 1.0e-10, "tangential impulse on B adds slip energy");
                symerr = std::max(symerr, (G - G.transpose()).cwiseAbs().maxCoeff());
                SelfAdjointEigenSolver<Matrix3d> es(0.5 * (G + G.transpose()));
                mineig = std::min(mineig, es.eigenvalues().minCoeff());

                Matrix3d Gfd;
                for (int j = 0; j < 3; ++j)
                {
                    Vector3d vp = c.vc, vm = c.vc;
                    vp(j) += h;
                    vm(j) -= h;
                    Vector3d gp, gm;
                    lagged_contact_impulse(p, dt, vp, n, c.depth0, c.gn0, gp, nullptr);
                    lagged_contact_impulse(p, dt, vm, n, c.depth0, c.gn0, gm, nullptr);
                    Gfd.col(j) = -(gp - gm) / (2.0 * h); // G = -d(gamma)/d(vc)
                }
                gerr = std::max(gerr, (G - Gfd).cwiseAbs().maxCoeff());
            }
            std::printf("2b [%s] FD |G-(-dgamma/dvc)| = %.2e, |G-G^T| = %.2e, min eig = %.2e\n",
                        law.label, gerr, symerr, mineig);
            REQUIRE(gerr < 1.0e-4, "G != -d(gamma)/d(vc)");
            REQUIRE(symerr < 1.0e-10, "G not symmetric");
            REQUIRE(mineig > -1.0e-9, "G not PSD");
        }

        // HC(d=0, n=1) and KV(c=0, n=1) are the same linear spring: identical gamma.
        {
            ContactParams hc;
            hc.normal_model = ContactParams::NormalModel::HuntCrossley;
            hc.k = 1.0e4; hc.n = 1.0; hc.d = 0.0; hc.mu = 0.5;
            ContactParams kv = hc;
            kv.normal_model = ContactParams::NormalModel::KelvinVoigt;
            kv.c = 0.0;
            double dmax = 0.0;
            for (const Case& c : cases)
            {
                Vector3d ghc, gkv;
                lagged_contact_impulse(hc, dt, c.vc, n, c.depth0, c.gn0, ghc, nullptr);
                lagged_contact_impulse(kv, dt, c.vc, n, c.depth0, c.gn0, gkv, nullptr);
                dmax = std::max(dmax, (ghc - gkv).cwiseAbs().maxCoeff());
            }
            std::printf("2b HC(d=0,n=1) vs KV(c=0,n=1): max|dgamma| = %.2e\n", dmax);
            REQUIRE(dmax < 1.0e-14, "HC and KV linear-spring limit disagree");
        }
    }

    // ============ 2b': ICF-lagged rolling / spin moment ================
    {
        ContactParams p;
        p.mu_roll = 3.0e-3; // [m]
        p.mu_spin = 1.5e-3; // [m]
        p.eps_w   = 1.0e-3;
        const double h = 1.0e-7;
        const Vector3d n = Vector3d(0.2, -0.3, 1.0).normalized();

        struct Case { Vector3d omega; double gn0; };
        const Case cases[] = {
            {Vector3d(0.40, -0.25, 0.15), 4.0},   // rolling + spinning
            {Vector3d(0.00, 0.00, 0.00), 2.0},    // omega ~ 0 (regularized)
            {Vector3d(0.05, -0.03, 0.90), 1.0},   // mostly spin about ~n
            {Vector3d(0.30, 0.20, 0.00), 0.0},    // gn0 = 0 -> moment 0
        };

        double merr = 0.0, symerr = 0.0, mineig = 1.0e9;
        for (const Case& c : cases)
        {
            Vector3d m0;
            Matrix3d Gw;
            lagged_contact_moment_impulse(p, c.omega, n, c.gn0, m0, &Gw);
            symerr = std::max(symerr, (Gw - Gw.transpose()).cwiseAbs().maxCoeff());
            SelfAdjointEigenSolver<Matrix3d> es(0.5 * (Gw + Gw.transpose()));
            mineig = std::min(mineig, es.eigenvalues().minCoeff());

            Matrix3d Gfd;
            for (int j = 0; j < 3; ++j)
            {
                Vector3d wp = c.omega, wm = c.omega;
                wp(j) += h;
                wm(j) -= h;
                Vector3d mp, mm;
                lagged_contact_moment_impulse(p, wp, n, c.gn0, mp, nullptr);
                lagged_contact_moment_impulse(p, wm, n, c.gn0, mm, nullptr);
                Gfd.col(j) = -(mp - mm) / (2.0 * h); // Gw = -d(moment)/d(omega)
            }
            merr = std::max(merr, (Gw - Gfd).cwiseAbs().maxCoeff());
        }
        std::printf("2b' lagged_contact_moment_impulse: FD |Gw-(-dm/domega)| = %.2e, |Gw-Gw^T| = %.2e, min eig = %.2e\n",
                    merr, symerr, mineig);
        REQUIRE(merr < 1.0e-4, "Gw != -d(moment)/d(omega)");
        REQUIRE(symerr < 1.0e-10, "Gw not symmetric");
        REQUIRE(mineig > -1.0e-9, "Gw not PSD");
    }

    // ================= 2c: free path == plain IMEX rollout ================
    // Far from the ground the contact step must reduce to the bare IMEX free
    // predictor (no contacts admitted, qd = qd_free, q = q_n + dt*qd).
    {
        ContactScene far = build_contact_scene(/*ground_z=*/-5.0);
        const double dt = 0.005, T = 0.2;
        const int n_steps = static_cast<int>(std::lround(T / dt));

        LinkageData da(far.S);
        da.q.setZero();
        da.qd.setZero();
        da.qdd.setZero();
        da.u.setZero();
        Trajectory ta;
        StepOptions opt2c;
        opt2c.dt = dt;
        opt2c.integrator = Integrator::Imex; // a collision model: IMEX only
        rollout(far.S, &far.cm, da, T, {no_input}, opt2c, ta);

        LinkageData db(far.S);
        db.q.setZero();
        db.qd.setZero();
        db.qdd.setZero();
        db.u.setZero();
        ImexWorkspace imex_ws;
        imex_ws.resize(far.S);
        DAEKnownUnknown idx;
        idx.free_dofs = far.S.dof_partition.free_dofs;
        idx.driven_dofs = far.S.dof_partition.driven_dofs;
        idx.given_inputs = far.S.dof_partition.given_inputs;
        idx.solved_inputs = far.S.dof_partition.solved_inputs;
        MatrixXd Qb(far.S.dof(), n_steps + 1), Qd_b(far.S.dof(), n_steps + 1);
        Qb.col(0) = db.q;
        Qd_b.col(0) = db.qd;
        for (int step = 1; step <= n_steps; ++step)
        {
            const VectorXd q_n = db.q, qd_n = db.qd;
            db.u.setZero();
            compute_imex_step(far.S, db, dt, idx, q_n, qd_n, imex_ws);
            Qb.col(step) = db.q;
            Qd_b.col(step) = db.qd;
        }

        const double dq = (ta.Q - Qb).cwiseAbs().maxCoeff();
        const double dqd = (ta.Qd - Qd_b).cwiseAbs().maxCoeff();
        std::printf("2c no-contact vs plain IMEX: max|dQ| = %.2e, max|dQd| = %.2e\n", dq, dqd);
        REQUIRE(dq < 1.0e-9 && dqd < 1.0e-9, "free path diverges from the plain IMEX rollout");
    }

    // ================= 2a: contact Jacobian FD ============================
    {
        ContactScene sc = build_contact_scene(/*ground_z=*/-0.04);
        Linkage& S = sc.S;
        CollisionModel& cm = sc.cm;
        const int n_dof = S.dof();

        LinkageData d(S);
        d.q.setZero();
        d.qd.setZero();
        d.qdd.setZero();
        d.u.setZero();
        // the rest curvature already droops the rod through the plane -> contacts at q = 0.

        inverse_dynamics_forward_jacobian(S, d);
        CollisionData cd(cm);
        compute_collision_update(cm, d, cd);
        compute_broadphase(cm, cd, 0.05);
        compute_narrowphase(cm, cd);

        ConstraintWorkspace ws;
        ws.resize(S);
        assemble_contact_constraints(S, d, cm, cd, ws);
        REQUIRE(!ws.active().empty(), "no active contacts at the drooped rest config");
        std::printf("2a: %zu active contacts at rest\n", ws.active().size());

        VectorXd qd_t = VectorXd::Zero(n_dof);
        for (int j = 0; j < n_dof; ++j)
            qd_t(j) = 0.13 * std::sin(0.7 * j + 1.0);

        // Assembly must use the given start velocity even when
        // data already holds a different free predictor. Check merged rows too.
        d.qd = -2.0 * qd_t;
        assemble_contact_constraints(S, d, cm, cd, ws, &qd_t);
        for (const ContactConstraint& cc : ws.active())
        {
            const Vector3d vc0 = cc.Jc * qd_t;
            REQUIRE(std::abs(cc.vn0 - cc.normal.dot(vc0)) < 1.0e-12,
                    "assembly ignored explicit old-state velocity");
        }
        d.qd.setZero();

        const double h = 1.0e-6;
        LinkageData dp(S), dm(S);
        dp.generalized_data() = d.generalized_data();
        dm.generalized_data() = d.generalized_data();
        dp.q = d.q + h * qd_t;
        dm.q = d.q - h * qd_t;
        inverse_dynamics_forward_jacobian(S, dp);
        inverse_dynamics_forward_jacobian(S, dm);

        auto worldg = [&](const LinkageData& dd, int geometry) -> Matrix4d {
            const CollisionGeometry& px = cm.geometries[geometry];
            return (px.parent_joint < 0)
                       ? px.g_offset
                       : Matrix4d(dd.joints[px.parent_joint].global.g * px.g_offset);
        };
        auto apply = [](const Matrix4d& g, const Vector3d& x) {
            return Vector3d(g.block<3, 3>(0, 0) * x + g.block<3, 1>(0, 3));
        };

        double fdmax = 0.0;
        for (const ContactConstraint& cc : ws.active())
        {
            int ci = -1;
            for (size_t i = 0; i < cd.broadphase_active_pair_index.size(); ++i)
                if (cd.broadphase_active_pair_index[i] == cc.pair) { ci = static_cast<int>(i); break; }
            REQUIRE(ci >= 0, "broadphase_active_pair_index lookup failed");
            const ContactPair& pr = cd.broadphase_active_pairs[ci];
            const Vector3d xa = cd.contacts[ci].witness; // in geometry A's frame

            const Matrix4d ga0 = worldg(d, pr.A);
            const Matrix4d gb0 = worldg(d, pr.B);
            const Matrix4d grel_inv = inverse_SE3(inverse_SE3(ga0) * gb0); // a-frame -> b-frame
            const Vector3d xb = apply(grel_inv, xa);                     // same material point, B's frame

            const Vector3d rp = apply(worldg(dp, pr.B), xb) - apply(worldg(dp, pr.A), xa);
            const Vector3d rm = apply(worldg(dm, pr.B), xb) - apply(worldg(dm, pr.A), xa);
            const Vector3d vc_fd = ga0.block<3, 3>(0, 0).transpose() * ((rp - rm) / (2.0 * h));
            const Vector3d vc_an = cc.Jc * qd_t;
            fdmax = std::max(fdmax, (vc_fd - vc_an).cwiseAbs().maxCoeff());
        }
        std::printf("2a: FD |Jc*qd - d/dt(contact rel pos)| = %.2e\n", fdmax);
        REQUIRE(fdmax < 1.0e-5, "Jc disagrees with finite differences");
    }

    // Two moving geometries with rotated/translating offsets independently check
    // the B-relative-to-A sign, angular Jacobian, and force-on-B virtual power.
    {
        Linkage S;
        const Rod free_rod(std::vector<int>(6, 1), Vector6d::Zero(),
                          MatrixXd::Zero(6, 6), MatrixXd::Zero(6, 6));
        const int ra = S.add_rod(free_rod, Linkage::NO_PARENT);
        const int rb = S.add_rod(free_rod, Linkage::NO_PARENT);
        S.precompute_joints();
        auto pose = [](double angle, const Vector3d& axis, const Vector3d& p) {
            Matrix4d g = Matrix4d::Identity();
            g.topLeftCorner<3, 3>() = AngleAxisd(angle, axis.normalized()).toRotationMatrix();
            g.topRightCorner<3, 1>() = p;
            return g;
        };
        CollisionModel cm;
        cm.add_link_collision(S.rod_last_joint[ra], pose(0.4, Vector3d(1, 2, -1), Vector3d(0.2, -0.1, 0.3)),
                            coal::Sphere(0.2));
        cm.add_link_collision(S.rod_last_joint[rb], pose(-0.5, Vector3d(-1, 1, 2), Vector3d(-0.1, 0.4, 0.2)),
                            coal::Sphere(0.2));
        cm.pairs.push_back({0, 1});
        LinkageData d(S), dp(S), dm(S);
        for (int j = 0; j < S.dof(); ++j)
            d.q(j) = 0.2 * std::sin(0.4 * j + 0.3);
        d.qd.setZero(); d.qdd.setZero(); d.u.setZero();
        inverse_dynamics_forward_jacobian(S, d);
        CollisionData cd(cm);
        compute_collision_update(cm, d, cd);
        cd.broadphase_active_pairs = cm.pairs;
        cd.broadphase_active_pair_index.push_back(0);
        cd.contacts[0].in_contact = true;
        cd.contacts[0].witness = Vector3d(0.1, -0.2, 0.15);
        cd.contacts[0].normal = Vector3d(0.2, 0.7, -0.3).normalized();
        cd.contacts[0].gap = -0.001;
        ConstraintWorkspace ws;
        ws.resize(S);
        assemble_contact_constraints(S, d, cm, cd, ws);
        REQUIRE(ws.active().size() == 1, "two-geometry Jacobian test needs one contact");
        const ContactConstraint& cc = ws.active()[0];
        const Matrix4d ga = cd.world_g[0], gb = cd.world_g[1];
        const Matrix3d Ra = ga.topLeftCorner<3, 3>();
        auto apply = [](const Matrix4d& g, const Vector3d& x) {
            return Vector3d(g.topLeftCorner<3, 3>() * x + g.topRightCorner<3, 1>());
        };
        const Vector3d xa = cc.witness, xb = apply(inverse_SE3(gb) * ga, xa);
        const Vector3d force_world(1.3, -0.6, 0.8), moment_world(-0.4, 0.9, 0.2);
        const VectorXd tau = cc.Jc.transpose() * (Ra.transpose() * force_world)
                           + cc.Jcw.transpose() * (Ra.transpose() * moment_world);
        constexpr double h = 1.0e-6;
        double jerr = 0.0, werr = 0.0, perr = 0.0;
        for (int j = 0; j < S.dof(); ++j)
        {
            dp.generalized_data() = d.generalized_data();
            dm.generalized_data() = d.generalized_data();
            dp.q(j) += h;
            dm.q(j) -= h;
            inverse_dynamics_forward_jacobian(S, dp);
            inverse_dynamics_forward_jacobian(S, dm);
            const Matrix4d gap = dp.joints[S.rod_last_joint[ra]].global.g * cm.geometries[0].g_offset;
            const Matrix4d gam = dm.joints[S.rod_last_joint[ra]].global.g * cm.geometries[0].g_offset;
            const Matrix4d gbp = dp.joints[S.rod_last_joint[rb]].global.g * cm.geometries[1].g_offset;
            const Matrix4d gbm = dm.joints[S.rod_last_joint[rb]].global.g * cm.geometries[1].g_offset;
            const Vector3d va = (apply(gap, xa) - apply(gam, xa)) / (2 * h);
            const Vector3d vb = (apply(gbp, xb) - apply(gbm, xb)) / (2 * h);
            const Matrix3d Wa = ((gap.topLeftCorner<3, 3>() - gam.topLeftCorner<3, 3>()) / (2 * h))
                              * ga.topLeftCorner<3, 3>().transpose();
            const Matrix3d Wb = ((gbp.topLeftCorner<3, 3>() - gbm.topLeftCorner<3, 3>()) / (2 * h))
                              * gb.topLeftCorner<3, 3>().transpose();
            const Vector3d wa(Wa(2, 1), Wa(0, 2), Wa(1, 0));
            const Vector3d wb(Wb(2, 1), Wb(0, 2), Wb(1, 0));
            jerr = std::max(jerr, (cc.Jc.col(j) - Ra.transpose() * (vb - va)).norm());
            werr = std::max(werr, (cc.Jcw.col(j) - Ra.transpose() * (wb - wa)).norm());
            // Equal-and-opposite forces/couples: + on B, - on A.
            const double physical_power = force_world.dot(vb) - force_world.dot(va)
                                        + moment_world.dot(wb) - moment_world.dot(wa);
            perr = std::max(perr, std::abs(tau(j) - physical_power));
        }
        REQUIRE(jerr < 1.0e-8 && werr < 1.0e-8,
                "rotated moving-geometry contact Jacobians disagree with B-minus-A finite differences");
        REQUIRE(perr < 1.0e-8, "contact Jacobian transpose does not map force/couple on B by virtual power");
        std::printf("2a moving geometries: FD linear %.2e, angular %.2e, virtual power %.2e\n", jerr, werr, perr);
    }

    // ================= 2m: per-geometry / per-pair contact materials ==========
    {
        // combine rules: equal inputs come back unchanged; unequal ones use the
        // documented means.
        ContactParams x;
        x.k = 7.0e3; x.d = 30.0; x.mu = 0.37; x.mu_roll = 2.0e-3;
        const ContactParams xx = combine_contact_params(x, x);
        REQUIRE(xx.k == x.k && xx.d == x.d && xx.mu == x.mu && xx.mu_roll == x.mu_roll &&
                    xx.eps_s == x.eps_s && xx.c == x.c,
                "combine_contact_params(x, x) must return x exactly");
        ContactParams a, b;
        a.mu = 0.4; b.mu = 0.9;
        a.k = 1.0e4; b.k = 4.0e4;
        const ContactParams ab = combine_contact_params(a, b);
        REQUIRE(std::abs(ab.mu - 0.6) < 1e-15 && std::abs(ab.k - 1.6e4) < 1e-9,
                "combine_contact_params: geometric-mean friction / harmonic-mean stiffness");

        // Materials reach each contact: ground (geometry 0) gets its own material,
        // and one ground-rod pair is overridden outright.
        ContactScene sc = build_contact_scene(/*ground_z=*/-0.04);
        Linkage& S = sc.S;
        CollisionModel& cm = sc.cm;
        LinkageData d(S);
        d.q.setZero(); d.qd.setZero();
        d.qdd.setZero(); d.u.setZero();
        inverse_dynamics_forward_jacobian(S, d);
        backward_mass(S, d);
        CollisionData cd(cm);
        compute_collision_update(cm, d, cd);
        compute_broadphase(cm, cd, 0.05);
        compute_narrowphase(cm, cd);

        ContactParams fallback;          // the solver default
        fallback.k = 6.0e3; fallback.mu = 0.5;
        ContactParams ground;
        ground.k = 2.0e4; ground.mu = 0.2;
        cm.set_geometry_contact_params(0, ground);

        ConstraintWorkspace ws;
        ws.resize(S);
        assemble_contact_constraints(S, d, cm, cd, ws);
        REQUIRE(ws.active().size() >= 2, "2m needs at least two ground contacts");
        const int over_b = ws.active()[0].geometry_B;  // override the first contact's pair
        ContactParams over;
        over.k = 9.0e3; over.mu = 0.9;
        cm.set_pair_contact_params(0, over_b, over);
        assemble_contact_constraints(S, d, cm, cd, ws); // re-assemble to pick up the override

        const VectorXd qd_free = VectorXd::Zero(S.dof());
        solve_constraints(S, fallback, 0.002, d.M, qd_free, ws, {ConstraintSolver::IcfLagged, IcfOptions{}});
        const ContactParams combined = combine_contact_params(ground, fallback); // ground x rod (no material)
        int n_over = 0, n_comb = 0;
        for (const ContactConstraint& cc : ws.active())
        {
            const bool is_over = (cc.geometry_A == 0 && cc.geometry_B == over_b) || (cc.geometry_B == 0 && cc.geometry_A == over_b);
            const ContactParams& want = is_over ? over : combined;
            REQUIRE(cc.params.mu == want.mu && cc.params.k == want.k,
                    "a contact did not get its pair-override / combined material");
            (is_over ? n_over : n_comb)++;
        }
        REQUIRE(n_over > 0 && n_comb > 0, "2m should exercise both an overridden and a combined pair");

        // Clearing the override returns that pair to the combined material.
        cm.clear_pair_contact_params(over_b, 0);
        assemble_contact_constraints(S, d, cm, cd, ws);
        solve_constraints(S, fallback, 0.002, d.M, qd_free, ws, {ConstraintSolver::IcfLagged, IcfOptions{}});
        for (const ContactConstraint& cc : ws.active())
            REQUIRE(cc.params.mu == combined.mu && cc.params.k == combined.k,
                    "clear_pair_contact_params did not restore the combined material");
        std::printf("2m: materials -- %d contacts on the overridden pair (mu=%.2f), %d combined (mu=%.3f, k=%.0f)\n",
                    n_over, over.mu, n_comb, combined.mu, combined.k);
    }

    // ================= 2d: convex solve -- balance + drop settles =========
    {
        // ground_z = -0.15: the rod's stress-free tip (constant curvature
        // kappa=3 over L=0.3 -> ~0.126 m below the base) starts just ABOVE the
        // plane, so gravity flexes it into a gentle sustained contact over the
        // first few steps.
        ContactScene sc = build_contact_scene(/*ground_z=*/-0.15);
        Linkage& S = sc.S;
        CollisionModel& cm = sc.cm;
        const int n_dof = S.dof();
        std::printf("2d scene: n_dof=%d, %zu geometries, %zu pairs\n", n_dof, cm.geometries.size(), cm.pairs.size());

        LinkageData d(S);
        d.q.setZero();
        d.qd.setZero();
        d.qdd.setZero();
        d.u.setZero();
        CollisionData cd(cm);
        ConstraintWorkspace cws;
        cws.resize(S);

        ImexStepOptions opt;
        opt.contact.normal_model = ContactParams::NormalModel::KelvinVoigt; // exercise the KV path
        opt.contact.k = 3.0e3;
        opt.contact.c = 12.0; // KV normal damping coefficient [N*s/m]
        opt.contact.mu = 0.4;
        opt.solver.icf.newton_tol = 1.0e-8;
        opt.broadphase_margin = 0.03;

        // The rod starts just clear of the plane and takes ~11 steps to flex
        // into contact; exclude that free-fall/flex phase from the peak-velocity
        // guard (the peak there is the approach speed, not a solver artifact).
        const int SETTLE_IN = 15;

        const double dt = 0.004;
        const int NS = 500; // 2.0 s -- long enough to settle
        int steps_with_contact = 0, nonconv = 0;
        double worst_resid = 0.0, max_pen = 0.0, max_qd = 0.0, no_contact_dqd_err = 0.0;
        double t = 0.0;
        std::vector<ContactForceSample> frame_forces;
        frame_forces.reserve(opt.max_contacts);
        bool saw_support_force = false;

        for (int s = 1; s <= NS; ++s)
        {
            t += dt;
            const VectorXd q_n = d.q;
            const VectorXd qd_n = d.qd;

            ConstraintSolveStats cs;
            const bool ok = contact_step_with(S, cm, d, cd, cws, dt, t, q_n, qd_n, no_input, opt, &cs, &frame_forces);
            REQUIRE(ok, "free Newton solve failed");
            REQUIRE(d.q.allFinite() && d.qd.allFinite(), "state went non-finite");
            REQUIRE(frame_forces.size() == cws.active().size(), "force log omitted an active contact");
            for (size_t i = 0; i < frame_forces.size(); ++i)
                if (cws.active()[i].geometry_A == 0) // ground A, rod B
                {
                    REQUIRE(frame_forces[i].normal.z() > 0.99 && frame_forces[i].force.z() >= -1.0e-9,
                            "exported contact force on rod B must push upward away from ground A");
                    saw_support_force = saw_support_force || frame_forces[i].force.z() > 1.0e-6;
                }

            double pen = 0.0;
            for (size_t i = 0; i < cd.broadphase_active_pairs.size(); ++i)
                if (cd.contacts[i].in_contact)
                    pen = std::max(pen, -cd.contacts[i].gap);
            max_pen = std::max(max_pen, pen);
            if (s > SETTLE_IN)
                max_qd = std::max(max_qd, d.qd.norm());

            if (cws.active().empty())
                no_contact_dqd_err = std::max(no_contact_dqd_err,
                                              ((d.q - q_n) / dt - d.qd).cwiseAbs().maxCoeff());
            else
            {
                ++steps_with_contact;
                if (!cs.converged)
                    ++nonconv;
                else
                    worst_resid = std::max(worst_resid, cs.residual);
            }
        }
        std::printf("2d: %d/%d steps had contact, %d non-converged, worst converged residual = %.2e\n",
                    steps_with_contact, NS, nonconv, worst_resid);
        std::printf("2d: max penetration (transient) = %.4f m, max |qd| (after step %d) = %.2f, final |qd| = %.4f\n",
                    max_pen, SETTLE_IN, max_qd, d.qd.norm());

        REQUIRE(steps_with_contact > 100, "rod never established sustained contact");
        REQUIRE(saw_support_force, "force export never reported ground support on rod B");
        REQUIRE(nonconv == 0, "convex Newton failed to converge on some contact step");
        REQUIRE(worst_resid < 1.0e-6, "A(qd - qd_free) != sum Jc^T gamma");
        REQUIRE(no_contact_dqd_err < 1.0e-12, "non-symplectic q update on free steps");
        REQUIRE(max_pen < 5.0e-3, "contact tunnelling / excessive penetration");
        REQUIRE(std::isfinite(max_qd) && max_qd < 15.0, "velocity blew up");
        REQUIRE(d.qd.norm() < 0.05, "rod did not settle");
    }

    // ====== 2e: motion-controlled qd stays exact under contact ========
    {
        // With q=0 every leg is fully extended straight down (thigh + calf
        // offsets are both pure -Z, 0.2 m each -- no rotation anywhere in
        // the chain), so the foot lands exactly 0.4 m below the trunk. Pick
        // the trunk height so that lands a few mm into the z=0 plane --
        // deliberate, gentle initial contact, no IK needed.
        A1Quadruped q = build_a1_quadruped(0.395);
        Linkage& S = q.S;
        const int n_dof = S.dof();
        const std::vector<int>& kq = S.dof_partition.driven_dofs;
        REQUIRE(kq.size() == 12, "a1: expected 12 motion-controlled leg dof");

        LinkageData d(S);
        d.q.setZero();
        d.qd.setZero();
        d.qdd.setZero();
        d.u.setZero();

        CollisionData cd(q.cm);
        ConstraintWorkspace cws;
        cws.resize(S);

        ImexStepOptions opt;
        opt.contact.normal_model = ContactParams::NormalModel::KelvinVoigt;
        opt.contact.k = 5.0e4;
        opt.contact.c = 200.0;
        opt.contact.mu = 0.8;
        opt.solver.icf.newton_tol = 1.0e-9;
        opt.broadphase_margin = 0.03;
        // IMEX (ImexStepOptions's own default) is a genuinely
        // different free-solve scheme from Implicit and was masking this
        // test's actual check (qd[known] exactness) behind an unrelated
        // integrator-choice difference; pin Implicit so a real regression
        // here isn't confused with that.

        // Prescribe a fixed, nonzero velocity on every leg dof.
        const double qd_cmd = 0.25;
        auto inputs = [&](double, GeneralizedData& g) {
            g.u.setZero();
            for (int k : kq) g.qd(k) = qd_cmd;
        };

        const double dt = 0.002;
        const int n_steps = 300; // 60 was too short a window to outlast the
                                 // initial drop-from-rest settle transient --
                                 // the a1 scene's own 8s/4000-step walk
                                 // has the same k/c and settles fine, just
                                 // over a much longer window than 0.12s.
        double worst_qd_err = 0.0, worst_resid = 0.0;
        int steps_with_contact = 0, nonconv = 0;
        double t = 0.0;
        for (int s = 1; s <= n_steps; ++s)
        {
            t += dt;
            const VectorXd q_n = d.q;
            const VectorXd qd_n = d.qd;
            ConstraintSolveStats cs;
            const bool ok = contact_step_with(S, q.cm, d, cd, cws, dt, t, q_n, qd_n, inputs, opt, &cs);
            REQUIRE(ok, "2e: free solve failed");
            REQUIRE(d.q.allFinite() && d.qd.allFinite(), "2e: state non-finite");
            for (int k : kq)
                worst_qd_err = std::max(worst_qd_err, std::abs(d.qd(k) - qd_cmd));
            if (!cws.active().empty())
            {
                ++steps_with_contact;
                if (!cs.converged) ++nonconv;
                else worst_resid = std::max(worst_resid, cs.residual);
            }
        }
        std::printf("2e: %d/%d steps had contact, %d non-converged, worst KKT residual = %.2e, "
                    "max|qd[known]-cmd| = %.2e\n",
                    steps_with_contact, n_steps, nonconv, worst_resid, worst_qd_err);
        REQUIRE(steps_with_contact > n_steps / 3, "2e: feet never contacted the plane");
        REQUIRE(nonconv <= steps_with_contact / 8, "2e: equality-constrained Newton fails on most steps");
        // ICF converges on the gradient OR on the predicted velocity error (the
        // step-size test), so the relative gradient can stay above eps when the
        // velocity has converged (stiff contact amplifies a tiny velocity error).
        REQUIRE(worst_resid < 1.0e-3, "2e: KKT stationarity not met");
        REQUIRE(worst_qd_err < 1.0e-8, "2e: contact perturbed a motion-controlled qd");
    }

    // === 2e': position-primary command -- q[known] tracks q_cmd exactly ===
    {
        // Same setup as 2e: q=0 legs land the foot 0.4m below the trunk (no
        // rotation anywhere in the straight-leg chain), so pick the trunk
        // height for a few mm of deliberate penetration.
        A1Quadruped q = build_a1_quadruped(0.395);
        Linkage& S = q.S;
        const std::vector<int>& kq = S.dof_partition.driven_dofs;

        LinkageData d(S);
        d.q.setZero();
        d.qd.setZero();
        d.qdd.setZero();
        d.u.setZero();

        CollisionData cd(q.cm);
        ConstraintWorkspace cws;
        cws.resize(S);

        ImexStepOptions opt;
        opt.contact.normal_model = ContactParams::NormalModel::KelvinVoigt;
        opt.contact.k = 5.0e4;
        opt.contact.c = 200.0;
        opt.solver.icf.newton_tol = 1.0e-9;
        opt.broadphase_margin = 0.03;
        // Same reasoning as 2e: pin Implicit, don't let IMEX (the default)
        // confound this test's actual check (q[known] exactness).

        // A real position trajectory (nonzero acceleration) on every leg dof.
        auto q_of = [](double t) { return 0.20 * std::sin(2.0 * t); };
        // inputs still supplies a qd guess (position-primary overrides it exactly).
        auto inputs = [&](double t, GeneralizedData& g) {
            g.u.setZero();
            for (int k : kq) g.qd(k) = 0.40 * std::cos(2.0 * t);
        };
        PositionCommandFunction q_cmd = [&](double t, VectorXd& qc) {
            for (int k : kq) qc(k) = q_of(t);
        };

        const double dt = 0.002;
        const int n_steps = 300; // see 2e's own note on why 60 was too short
        double worst_q_err = 0.0;
        int steps_with_contact = 0;
        double t = 0.0;
        for (int s = 1; s <= n_steps; ++s)
        {
            t += dt;
            const VectorXd q_n = d.q;
            const VectorXd qd_n = d.qd;
            ConstraintSolveStats cs;
            const bool ok = contact_step_with(S, q.cm, d, cd, cws, dt, t, q_n, qd_n,
                                                inputs, opt, &cs, nullptr, q_cmd);
            REQUIRE(ok, "2e': free solve failed");
            REQUIRE(d.q.allFinite(), "2e': state non-finite");
            for (int k : kq)
                worst_q_err = std::max(worst_q_err, std::abs(d.q(k) - q_of(t)));
            if (!cws.active().empty()) ++steps_with_contact;
        }
        std::printf("2e': %d/%d steps had contact, max|q[known]-q_cmd(t)| = %.2e\n",
                    steps_with_contact, n_steps, worst_q_err);
        REQUIRE(steps_with_contact > n_steps / 3, "2e': feet never contacted the plane");
        REQUIRE(worst_q_err < 1.0e-9, "2e': q[known] drifted from the position command");
    }

    // ============ 2f: NCP-ADMM alternative solver (fixed-base regime) ======
    // Carpentier/Le Lidec/Montaut 2024 -- exercised on the anchored fixed-base
    // rod-on-plane scene (high effective inertia at the contact, the regime
    // the paper's own convergence analysis targets), NOT the free-floating
    // scenes (box / soft-rod / triple_drop): additive, standalone, not wired
    // into imex_step / any demo.
    {
        ContactScene sc = build_contact_scene(/*ground_z=*/-0.15);
        Linkage& S = sc.S;
        CollisionModel& cm = sc.cm;
        const int n_dof = S.dof();

        LinkageData d(S);
        d.q.setZero();
        d.qd.setZero();
        d.qdd.setZero();
        d.u.setZero();
        CollisionData cd(cm);
        ConstraintWorkspace cws;
        cws.resize(S);

        ImexStepOptions opt;
        opt.contact.normal_model = ContactParams::NormalModel::KelvinVoigt;
        opt.contact.k = 3.0e3;
        opt.contact.c = 12.0;
        opt.contact.mu = 0.4;
        opt.solver.icf.newton_tol = 1.0e-8;
        opt.broadphase_margin = 0.03;

        const double dt = 0.004;
        double t = 0.0;
        int steps_with_contact = 0;
        for (int s = 1; s <= 60; ++s) // ~15 steps to first touch (see 2d), run a bit past it
        {
            t += dt;
            const VectorXd q_n = d.q;
            const VectorXd qd_n = d.qd;
            const bool ok = contact_step_with(S, cm, d, cd, cws, dt, t, q_n, qd_n, no_input, opt, nullptr);
            REQUIRE(ok, "2f: free Newton solve failed");
            if (!cws.active().empty())
                ++steps_with_contact;
        }
        REQUIRE(steps_with_contact > 10, "2f: rod never reached the plane");
        REQUIRE(!cws.active().empty(), "2f: no active contact at the probe step");

        // Same assembled contact set + qd_free + M the last imex_step
        // call left in cws / data.M -- feed both solvers the
        // identical problem for an apples-to-apples comparison.
        const VectorXd qd_free = cws.qd_free;
        // solve_constraints_ncp_admm's contract is A = M + dt*D + dt^2*K (the same
        // Hessian solve_constraints builds internally) -- NOT the raw mass matrix.
        MatrixXd A = d.M;
        if (S.is_damped)
            A.noalias() += dt * S.D;
        A.noalias() += (dt * dt) * S.K;
        const size_t n_contacts = cws.active().size();

        for (bool rigid : {true, false})
        {
            NcpAdmmOptions nopt;
            nopt.rigid = rigid;
            nopt.max_iters = 300;
            nopt.eps_abs = 1.0e-6;
            const NcpAdmmStats nst = solve_constraints_ncp_admm(opt.contact, dt, A, qd_free, cws, nopt);
            std::printf("2f (%s): %d iters, r_dual=%.2e, r_comp=%.2e, converged=%d\n",
                        rigid ? "rigid" : "compliant", nst.iters, nst.r_dual, nst.r_comp, nst.converged);

            REQUIRE(nst.converged, rigid ? "2f: NCP-ADMM (rigid) failed to converge"
                                        : "2f: NCP-ADMM (compliant) failed to converge");
            REQUIRE(cws.qd.allFinite(), "2f: NCP-ADMM produced a non-finite velocity");
            REQUIRE(static_cast<size_t>(cws.active().size()) == n_contacts, "2f: active set changed under the solver");

            // Physical sanity, independent of the ADMM's own residuals: recover
            // the local-frame normal impulse (>= 0 by the cone) and check the
            // first-order Signorini condition it should have enforced.
            double worst_pen_after = -1.0e9, min_gamma_n = 1.0e9;
            for (const ContactConstraint& cc : cws.active())
            {
                const double gamma_n = cc.impulse.dot(cc.normal); // == y_N, impulse on B
                const double vn = (cc.Jc * cws.qd).dot(cc.normal); // separating > 0
                const double gap_rate = cc.depth0 - dt * vn;       // predicted next-step penetration
                min_gamma_n = std::min(min_gamma_n, gamma_n);
                if (gamma_n > 1.0e-9) // only meaningful where the contact is actually pushing
                    worst_pen_after = std::max(worst_pen_after, gap_rate);
            }
            REQUIRE(min_gamma_n > -1.0e-8, "2f: NCP-ADMM produced a tensile (pulling) normal impulse");
            if (rigid)
                REQUIRE(worst_pen_after < 1.0e-3, "2f: NCP-ADMM (rigid) left a contact penetrating");
        }
    }

    // === 2g: NCP-ADMM rolling/spin resistance -- closed-form check =========
    // Rolling/spin resistance is part of the ADMM cone (see
    // solve_constraints_ncp_admm): ||m_roll|| <= mu_roll*y_N, |m_spin| <= mu_spin*y_N
    // next to the Coulomb cone. Closed-form invariants: a slow rotation
    // (stopping moment inside the bounds) stops exactly, with no reversal; a
    // fast roll saturates exactly at mu_roll*y_N against the roll while a spin
    // still inside its bound stops.
    //
    // Setup engineered so the LINEAR (normal + tangential) impulse alone
    // cannot change omega -- mu = 0 (no tangential impulse at all) and the
    // contact point r is parallel to the normal, so torque = r x F_normal =
    // 0 -- meaning the omega of B (floor) relative to A (body) is exactly
    // minus qd_free's angular part, hand-predictable without needing to peek
    // at the solver's intermediate (pre-moment-correction) state.
    {
        Linkage S;
        Link link;
        link.is_soft = false;
        link.geometry.type = CrossSectionType::Rectangular;
        link.geometry.L = 0.1;
        link.geometry.h = constant(0.1);
        link.geometry.w = constant(0.1);
        link.material.rho = 1000.0;
        link.validate();
        const double m = 1.0, I = 1.0e-3; // simple symmetric inertia -- exact values don't matter here
        link.M.diagonal() << I, I, I, m, m, m;
        link.g_inertia = Matrix4d::Identity();
        const int inst = S.add_link(link);
        S.set_gravity_vector(Vector3d::Zero());
        const Rod free_rod(std::vector<int>(6, 1), Vector6d::Zero(),
                          MatrixXd::Zero(6, 6), MatrixXd::Zero(6, 6));
        S.add_rod(free_rod, Linkage::NO_PARENT, Matrix4d::Identity(), {inst});
        S.precompute_joints();

        CollisionModel cm; // empty -- no geometries/pairs needed; the contact is hand-filled below
        ConstraintWorkspace cws;
        cws.resize(S, /*max_contacts=*/4, /*ncp_block_width=*/6); // rolling/spin rows

        const double R = 0.05;
        const Vector3d r(0.0, 0.0, -R);       // contact point, parallel to the normal below
        const Matrix3d rtilde = skew(r);
        ContactConstraint& cc0 = cws.active_pool[0];
        cc0.normal = Vector3d(0.0, 0.0, -1.0); // a (this body) -> b (floor below): points down
        cc0.depth0 = 1.0e-3;
        cc0.Jc.leftCols<3>() = rtilde;               // floor relative to body: vc = tilde(r)*omega - v
        cc0.Jc.rightCols<3>() = -Matrix3d::Identity();
        cc0.Jcw.leftCols<3>()  = -Matrix3d::Identity(); // floor relative angular velocity
        cc0.Jcw.rightCols<3>().setZero();
        cws.n_active = 1;

        // Slow: roll about x, spin about z; stopping them takes I*omega =
        // (2e-3, 0, 1.5e-3), inside the bounds (7e-3, 3.5e-3 at y_N = 0.35).
        const Vector3d omega_free(2.0, 0.0, 1.5);
        VectorXd qd_free(6);
        qd_free << omega_free, 0.0, 0.0, -0.3;     // approaching (moving down)

        MatrixXd A = MatrixXd::Zero(6, 6);
        A.diagonal() << I, I, I, m, m, m;

        ContactParams params;
        params.mu      = 0.0; // no tangential impulse -- see setup note above
        params.mu_roll = 0.02;
        params.mu_spin = 0.01;
        params.k       = 1.0e4;

        NcpAdmmOptions nopt;
        nopt.max_iters = 300;
        nopt.eps_abs   = 1.0e-9;
        nopt.roll_spin_friction = true; // 2g tests the opt-in rolling/spin extension

        const double dt = 0.004;
        const NcpAdmmStats nst = solve_constraints_ncp_admm(params, dt, A, qd_free, cws, nopt);
        REQUIRE(nst.converged, "2g: NCP-ADMM failed to converge");

        const ContactConstraint& res = cws.active_pool[0];
        const double y_N = res.impulse.dot(res.normal); // == y_N, impulse on B (floor)
        REQUIRE(y_N > 0.0, "2g: expected a repulsive normal impulse");
        REQUIRE(std::abs(res.impulse.dot(Vector3d(1, 0, 0))) < 1.0e-9 &&
                std::abs(res.impulse.dot(Vector3d(0, 1, 0))) < 1.0e-9,
                "2g: mu=0 should give zero tangential impulse");

        // Slow: the rotation stops exactly. omega of B rel A is -omega_free
        // (the linear impulse has no torque here), so the impulse on B is
        // I*omega_free and A keeps the opposite couple.
        REQUIRE((res.moment_impulse - I * omega_free).norm() < 1.0e-9,
                "2g: slow rotation: moment_impulse should be the stopping impulse");
        REQUIRE(cws.qd.head<3>().norm() < 1.0e-9 / I, // the moment's tolerance, through 1/I
                "2g: slow rotation should stop exactly, not reverse");
        REQUIRE((I * (cws.qd.head<3>() - omega_free) + res.moment_impulse).norm() < 1.0e-9,
                "2g: body A angular momentum must receive the opposite of the couple on B");
        REQUIRE(res.moment_impulse.head<2>().norm() <= params.mu_roll * y_N + 1.0e-12 &&
                std::abs(res.moment_impulse(2)) <= params.mu_spin * y_N + 1.0e-12,
                "2g: slow rotation: moment_impulse must stay inside its bounds");

        const Vector3d moment_impulse_1st = res.moment_impulse; // capture before the next solves reuse this slot

        // Fast roll: stopping it takes 2e-2 > the roll bound 7e-3, so the roll
        // moment saturates at mu_roll*y_N against the roll and the roll only
        // slows; stopping the spin takes 1.5e-3 < its bound 3.5e-3, so the
        // spin stops exactly (each part of the cone on its own, A being
        // diagonal here).
        const Vector3d omega_fast(20.0, 0.0, 1.5);
        VectorXd qd_fast(6);
        qd_fast << omega_fast, 0.0, 0.0, -0.3;
        cws.n_active = 1;
        cws.active_pool[0] = cc0;
        const NcpAdmmStats nst_fast = solve_constraints_ncp_admm(params, dt, A, qd_fast, cws, nopt);
        std::printf("2g: fast rotation: %d iterations, r_prim %.2e r_dual %.2e r_comp %.2e\n",
                    nst_fast.iters, nst_fast.r_prim, nst_fast.r_dual, nst_fast.r_comp);
        REQUIRE(nst_fast.converged, "2g: NCP-ADMM (fast rotation) failed to converge");
        const ContactConstraint& rf = cws.active_pool[0];
        const double y_N_fast = rf.impulse.dot(rf.normal);
        REQUIRE(std::abs(rf.moment_impulse(0) - params.mu_roll * y_N_fast) < 1.0e-8
                    && std::abs(rf.moment_impulse(1)) < 1.0e-8,
                "2g: fast rotation: rolling resistance should saturate exactly at mu_roll*y_N, against the roll");
        REQUIRE(std::abs(rf.moment_impulse(2) - I * omega_fast(2)) < 1.0e-8 && std::abs(cws.qd(2)) < 1.0e-5,
                "2g: fast rotation: the spin should stop exactly");
        REQUIRE(cws.qd(0) > 0.0 && cws.qd(0) < omega_fast(0),
                "2g: fast rotation: the roll should slow down without reversing");

        // mu_roll = mu_spin = 0 must give exactly zero moment impulse (no-op path).
        ContactParams params_no_moment = params;
        params_no_moment.mu_roll = 0.0;
        params_no_moment.mu_spin = 0.0;
        cws.n_active = 1;
        cws.active_pool[0] = cc0; // reset (previous call mutated impulse/moment_impulse)
        const NcpAdmmStats nst2 = solve_constraints_ncp_admm(params_no_moment, dt, A, qd_free, cws, nopt);
        REQUIRE(nst2.converged, "2g: NCP-ADMM (no rolling/spin) failed to converge");
        REQUIRE(cws.active_pool[0].moment_impulse.norm() == 0.0,
                "2g: mu_roll=mu_spin=0 should give exactly zero moment_impulse");

        std::printf("2g: y_N=%.4f, slow moment_impulse=(%.4e, %.4e, %.4e) (bounds %.4e, %.4e)\n",
                    y_N, moment_impulse_1st(0), moment_impulse_1st(1), moment_impulse_1st(2),
                    params.mu_roll * y_N, params.mu_spin * y_N);
    }

    // === 2h: NCP-ADMM single isolated collision -- Newton's restitution law
    // exactly ============================================================
    // The cleanest possible ground truth, no tricks: a point mass falling
    // straight down (no rotation, no friction, contact point AT the COM so
    // there is zero lever-arm coupling at all -- a genuine 1-DOF collision)
    // hits a plane with ZERO pre-existing penetration (depth0=0, so the
    // Baumgarte position-correction bias contributes exactly zero and the
    // ONLY thing driving the resolve is the restitution term). Newton's
    // restitution law says the outgoing normal speed must be EXACTLY
    // e * incoming normal speed, in rigid (R=0) mode where nothing else can
    // smear the answer. If solve_constraints_ncp_admm doesn't reproduce this to
    // near machine precision for a battery of speeds/restitution
    // coefficients, that is a real bug in the core linear+tangential ADMM
    // solve, independent of anything integration-related.
    {
        Linkage S;
        Link link;
        link.is_soft = false;
        link.geometry.type = CrossSectionType::Rectangular;
        link.geometry.L = 0.1;
        link.geometry.h = constant(0.1);
        link.geometry.w = constant(0.1);
        link.material.rho = 1000.0;
        link.validate();
        const double m = 1.0, I = 1.0e-3;
        link.M.diagonal() << I, I, I, m, m, m;
        link.g_inertia = Matrix4d::Identity();
        const int inst = S.add_link(link);
        S.set_gravity_vector(Vector3d::Zero());
        const Rod free_rod(std::vector<int>(6, 1), Vector6d::Zero(),
                          MatrixXd::Zero(6, 6), MatrixXd::Zero(6, 6));
        S.add_rod(free_rod, Linkage::NO_PARENT, Matrix4d::Identity(), {inst});
        S.precompute_joints();

        CollisionModel cm;
        ConstraintWorkspace cws;
        cws.resize(S, /*max_contacts=*/4);

        // Contact point AT the COM (r=0): zero lever arm, so this is a pure
        // 1-DOF translational collision along the normal, no rotational
        // coupling whatsoever.
        ContactConstraint& cc0 = cws.active_pool[0];
        cc0.normal = Vector3d(0.0, 0.0, -1.0); // points down, toward the floor
        cc0.depth0 = 0.0;                      // freshly touching, no penetration
        cc0.Jc.leftCols<3>().setZero();
        cc0.Jc.rightCols<3>() = -Matrix3d::Identity(); // B (floor) relative to A (body)
        cc0.Jcw.setZero();

        MatrixXd A = MatrixXd::Zero(6, 6);
        A.diagonal() << I, I, I, m, m, m;

        ContactParams params;
        params.mu = params.mu_roll = params.mu_spin = 0.0; // pure normal collision, no friction at all
        params.k  = 1.0e4;

        const double dt = 0.004;
        // Also exercised WITH the dual-momentum refinement
        // enabled: it only changes how fast the ADMM reaches its fixed
        // point, never what that fixed point is, so Newton's law must still
        // hold exactly either way. (Anderson acceleration was tried and
        // removed -- see NcpAdmmOptions::dual_momentum's doc comment.)
        for (bool refinements : {false, true})
        {
            double worst_err = 0.0;
            long long total_iters = 0, n_cases = 0;
            for (double v : {0.05, 0.3, 1.0, 3.0, 10.0}) // incoming speed, m/s
            {
                for (double e : {0.0, 0.2, 0.5, 0.8, 0.99})
                {
                    cws.n_active = 1;
                    cws.active_pool[0] = cc0;
                    VectorXd qd_free(6);
                    qd_free << 0, 0, 0, 0, 0, -v; // falling straight down
                    cws.active_pool[0].vn0 = -v;  // no forces: the start-of-step velocity is qd_free

                    NcpAdmmOptions nopt;
                    nopt.rigid = true;       // R = 0 -- nothing else can smear the answer
                    nopt.restitution = e;
                    nopt.baumgarte = 1.0;    // irrelevant here (depth0 = 0), kept explicit
                    nopt.max_iters = 300;
                    nopt.eps_abs = 1.0e-10;
                    if (refinements)
                        nopt.dual_momentum = 0.1;

                    const NcpAdmmStats nst = solve_constraints_ncp_admm(params, dt, A, qd_free, cws, nopt);
                    REQUIRE(nst.converged, refinements
                                              ? "2h: NCP-ADMM (+momentum) failed to converge"
                                              : "2h: NCP-ADMM failed to converge on a trivial 1-DOF collision");
                    total_iters += nst.iters;
                    ++n_cases;

                    const double vn_after = (cws.active_pool[0].Jc * cws.qd).dot(cws.active_pool[0].normal);
                    const double expected = e * v; // separating-positive Newton restitution
                    const double err = std::abs(vn_after - expected);
                    worst_err = std::max(worst_err, err);
                    if (err > 1.0e-6)
                        std::printf("2h%s: v=%.3f e=%.2f -> vn_after=%.6f expected=%.6f err=%.3e\n",
                                   refinements ? " [+momentum]" : "", v, e, vn_after, expected, err);
                }
            }
            REQUIRE(worst_err < 1.0e-6, refinements
                                          ? "2h: NCP-ADMM (+momentum) does not reproduce Newton's restitution law"
                                          : "2h: NCP-ADMM does not reproduce Newton's restitution law on a trivial isolated collision");
            std::printf("2h%s: worst |vn_after-e*v| = %.3e, avg iters = %.1f\n",
                        refinements ? " [+momentum]" : "", worst_err,
                        static_cast<double>(total_iters) / n_cases);
        }
    }

    // Restart: a workspace that has stepped through contact, restarted
    // (StepWorkspace::restart) and run again from the initial state, gives
    // bit-identical steps to a freshly sized workspace. NCP (polish budget,
    // penalty warm start, impulses) and ICF, with the collision warm starts on.
    {
        LoadedWorld world = load_world(std::string(ROOT_DIR) + "/models/worlds/soft_rod_drop.world");
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
        {
            StepOptions opt;
            opt.integrator = Integrator::Imex;
            if (world.physics.timestep) opt.dt = *world.physics.timestep;
            opt.imex.contact = world.contact;
            opt.imex.solver.method = method;
            const char* tag = method == ConstraintSolver::NcpAdmm ? "NCP" : "ICF";

            LinkageData d0(world.linkage);
            const VectorXd q0 = d0.q, qd0 = d0.qd;
            auto run = [&](StepWorkspace& ws, int n, LinkageData& d, int& contact_steps) {
                d.q = q0;
                d.qd = qd0;
                d.qdd.setZero();
                contact_steps = 0;
                bool ok = true;
                for (int k = 0; k < n && ok; ++k)
                {
                    ok = step(world.linkage, &world.collision, d, ws, k * opt.dt, {}, opt);
                    contact_steps += ws.contact.n_active > 0 ? 1 : 0;
                }
                return ok;
            };
            const int n = 1500;
            int c_used = 0, c_restart = 0, c_fresh = 0;
            LinkageData d_used(world.linkage), d_restart(world.linkage), d_fresh(world.linkage);
            StepWorkspace used(world.linkage, &world.collision, opt);
            REQUIRE(run(used, n, d_used, c_used), "restart: first run");
            REQUIRE(c_used > 0, "restart: the first run reaches contact");
            used.restart();
            REQUIRE(run(used, n, d_restart, c_restart), "restart: run after restart");
            StepWorkspace fresh(world.linkage, &world.collision, opt);
            REQUIRE(run(fresh, n, d_fresh, c_fresh), "restart: run on a fresh workspace");
            const double dq = (d_restart.q - d_fresh.q).cwiseAbs().maxCoeff();
            const double dqd = (d_restart.qd - d_fresh.qd).cwiseAbs().maxCoeff();
            std::printf("restart (%s, %d contact steps): |dq| %.3e, |dqd| %.3e vs a fresh workspace\n",
                        tag, c_fresh, dq, dqd);
            REQUIRE(c_restart == c_fresh && dq == 0.0 && dqd == 0.0,
                    "restart: a restarted workspace differs from a fresh one");
        }
    }

    std::printf(g_fail ? "test_contact_dynamics: FAIL\n" : "test_contact_dynamics: PASS\n");
    return g_fail;
}
