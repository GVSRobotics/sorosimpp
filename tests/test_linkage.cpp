#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "sorosimpp/robot/RigidInertia.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
// Hand-assembled fixture: this test checks the C++ assembly API itself
// (add_link/add_rod/precompute_joints bookkeeping), so it builds the branched
// manipulator by hand rather than loading models/robots/branched_manipulator/branched_manipulator.urdf.
//
//   revolute (rod 0) -- rigid_link (0.4m) -- spherical (rod 1) -- soft_body_rod (rod 2)
//       `-- branch_soft_rod (rod 3), rigidly attached at rigid_link's own midpoint
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/RoutedActuator.hpp"

#include <cmath>
#include <memory>
#include <vector>

namespace sorosimpp
{
    inline Matrix4d demo_translated(double x, double y, double z)
    {
        Matrix4d g = Matrix4d::Identity();
        g(0, 3) = x;
        g(1, 3) = y;
        g(2, 3) = z;
        return g;
    }

    inline Rod demo_rigid_joint_rod(const std::vector<int>& active_strains, JointControl control)
    {
        int n_dof = 0;
        for (int active : active_strains) n_dof += (active != 0);
        return Rod(active_strains, Vector6d::Zero(),
                   MatrixXd::Zero(n_dof, n_dof), MatrixXd::Zero(n_dof, n_dof),
                   control);
    }

    struct DemoLinkage
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Linkage S;
        Link rigid_link;
        Link soft_link;
        int rigid_instance = Linkage::NO_LINK;  // add_link instance index, not a rod
        int soft_instance = Linkage::NO_LINK;
        int branch_instance = Linkage::NO_LINK; // second soft_link instance, rigidly off revolute_rod's midpoint
        int revolute_rod = Linkage::NO_PARENT;
        int spherical_rod = Linkage::NO_PARENT;
        int soft_body_rod = Linkage::NO_PARENT;
        int branch_soft_rod = Linkage::NO_PARENT;

        // Heap-allocated (not inline members): their addresses must stay
        // stable even if this struct itself is moved/relocated, since
        // branch_soft_rod's RoutedActuation (when with_cable_actuation)
        // captures raw pointers to them that must stay valid for as long
        // as S does. A unique_ptr's move just transfers the same heap
        // address -- the pointee itself never relocates.
        std::unique_ptr<ConstantRoutedActuator> cable_A;
        std::unique_ptr<ConstantRoutedActuator> cable_B;
    };

    // Builds the shared demo topology:
    //
    //   revolute (rod 0) -- rigid_link (0.4m) -- spherical (rod 1) -- soft_body_rod (rod 2)
    //       \
    //        `-- branch_soft_rod (rod 3), rigidly attached at rigid_link's own midpoint
    //
    // revolute: Euclidean, effort-controlled. spherical: not Euclidean,
    // motion-controlled. soft_body_rod/branch_soft_rod: LegendrePolynomial,
    // order 1 per component, n_G=5 -> dof=12, n_ip=7 -> 6 joints each.
    // No 0-dof joint anywhere: branch_soft_rod parents directly onto
    // revolute_rod (g_offset = half of rigid_link's length from revolute's
    // own frame, same orientation) -- rod 0 (revolute) is deliberately
    // given *two* children (spherical_rod and branch_soft_rod) so the demo
    // actually exercises branching, not just a longer chain.
    //
    // revolute_rod's child_links = {rigid_instance, branch_instance} (the
    // 0.4m rigid connecting body, plus branch_soft_rod's own declared
    // attachment point) -- its own M ends up being rigid_link's inertia
    // *plus* branch_soft_rod's own boundary contribution (Mbar[0]*Ws[0],
    // found by Linkage::precompute_joints() via topology -- parent_rod, not
    // child_links -- see Linkage::children_tip_inertia). That second term
    // happens to be exactly Zero() under the current Gauss-Legendre
    // endpoint-zero-weight scheme (Ws[0] is always 0), so revolute_rod's M
    // is numerically just rigid_link's own contribution -- expected, not a
    // bug. spherical_rod's own child_links = {soft_instance}: its only
    // child (soft_body_rod) is elastic and its M is found the same way.
    //
    // child_links/link_instance reference add_link's own declared instance
    // tree (rigid_instance/soft_instance/branch_instance below), not raw
    // Link objects. Every declared instance ends up ATTACHED exactly once
    // (rigid_instance via revolute_rod's child_links, soft_instance via
    // spherical_rod's child_links, branch_instance via revolute_rod's
    // child_links) and, since soft_instance/branch_instance are soft, also
    // EMBODIED exactly once (via soft_body_rod's/branch_soft_rod's own
    // link_instance) -- so the Linkage is fully assembled. See
    // Linkage::is_fully_assembled/add_rod for why attached and embodied are
    // independent facts, and Linkage::precompute_joints() for where they're
    // cross-checked against each other.
    //
    // Does NOT call precompute_joints() -- callers that need
    // pre/post-precompute behavior call it themselves.
    //
    // with_cable_actuation adds two straight (ConstantRoutedActuator, not
    // helicoidal) cables to branch_soft_rod only -- the rod rigidly fixed
    // onto revolute_rod's own rigid link, NOT the one behind the spherical
    // joint -- cable_A offset along the rod's local Y axis (phase 0),
    // cable_B along local Z (phase pi/2), a fixed offset for the rod's
    // whole length rather than winding around it. soft_body_rod (behind
    // the spherical joint) is always unactuated/passive, regardless of
    // spherical_active below -- actuating the fixed rod instead of the
    // one whose base joint can itself move freely keeps cable tension from
    // fighting an already-compliant joint. Off by default, so
    // num_actuators()/dof_partition stay exactly what a caller not opting in
    // would expect.
    //
    // spherical_active/revolute_wrench_ctrl default to the topology
    // described above (spherical: active + motion-controlled;
    // revolute: active + effort-controlled) -- pass spherical_active=false
    // for a fully passive (unforced, un-actuated, not part of
    // dof_partition at all) spherical joint, or revolute_wrench_ctrl=false
    // to make the revolute joint motion-controlled instead (q known,
    // u the unknown reaction torque) -- e.g. for exercising
    // Linkage::dof_partition's DAE split in an implicit-Euler integration
    // test.
    inline DemoLinkage build_demo_linkage(bool with_cable_actuation = false,
                                        bool spherical_active = true,
                                        bool revolute_wrench_ctrl = true,
                                        int n_G = 5)
    {
        DemoLinkage demo;

        demo.rigid_link.is_soft = false;
        demo.rigid_link.geometry.L = 0.4;
        demo.rigid_link.geometry.type = CrossSectionType::Circular;
        demo.rigid_link.geometry.r = constant(0.02);
        demo.rigid_link.material.rho = 7800.0;
        demo.rigid_link.validate();

        demo.soft_link.is_soft = true;
        demo.soft_link.geometry.L = 0.3;
        demo.soft_link.geometry.type = CrossSectionType::Rectangular;
        demo.soft_link.geometry.h = linear(0.03, 0.015);
        demo.soft_link.geometry.w = linear(0.02, 0.01);
        demo.soft_link.material.rho = 1100.0;
        demo.soft_link.material.E = 1.0e6;
        demo.soft_link.material.nu = 0.45;
        demo.soft_link.material.eta = 1.0e3;
        demo.soft_link.validate();

        demo.rigid_instance = demo.S.add_link(demo.rigid_link);
        const std::vector<int> soft_instances = demo.S.add_link(demo.soft_link, 2); // soft_instance + branch_instance
        demo.soft_instance = soft_instances[0];
        demo.branch_instance = soft_instances[1]; // second soft_link instance, also off rigid_link
        demo.S.set_gravity_vector(Vector3d(0, 0, -9.81));

        const Rod revolute_joint = demo_rigid_joint_rod({0, 0, 1, 0, 0, 0}, revolute_wrench_ctrl ? JointControl::Effort : JointControl::Motion);
        const Rod spherical_joint = demo_rigid_joint_rod({1, 1, 1, 0, 0, 0}, spherical_active ? JointControl::Motion : JointControl::Passive);

        // soft_body_rod (behind the spherical joint) always stays
        // unactuated/passive -- see the with_cable_actuation doc above.
        const RoutedActuation soft_no_actuation({});
        const Rod soft_rod(demo.soft_link,
                           BasisType::LegendrePolynomial,
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1, 1, 1, 1},
                           n_G,
                           Rod::default_rest_strain_fn(),
                           soft_no_actuation);

        demo.revolute_rod = demo.S.add_rod(revolute_joint, Linkage::NO_PARENT,
                                          demo_translated(0, 0, 0), {demo.rigid_instance, demo.branch_instance});
        demo.spherical_rod = demo.S.add_rod(spherical_joint, demo.revolute_rod,
                                           demo_translated(0, 0, demo.rigid_link.geometry.L), {demo.soft_instance});
        demo.soft_body_rod = demo.S.add_rod(soft_rod, demo.spherical_rod, Matrix4d::Identity(),
                                           {}, demo.soft_instance);

        // Branch: a second soft rod rigidly attached at rigid_link's own
        // midpoint, parented directly to revolute_rod -- no intermediate
        // joint needed, since a "child" is just a Link rigidly attached at
        // X=1, and an elastic rod's own Link is found automatically via
        // topology the moment it shares a parent_rod. This is the rod that
        // carries the (optional) cable actuation -- see the
        // with_cable_actuation doc above for why it's this one, not soft_rod.
        RoutedActuation branch_actuation({});
        if (with_cable_actuation)
        {
            demo.cable_A = std::unique_ptr<ConstantRoutedActuator>(
                new ConstantRoutedActuator(0.012, 0.0));        // straight, offset along local Y
            demo.cable_B = std::unique_ptr<ConstantRoutedActuator>(
                new ConstantRoutedActuator(0.012, M_PI / 2.0)); // straight, offset along local Z
            branch_actuation = RoutedActuation({demo.cable_A.get(), demo.cable_B.get()});
        }
        const Rod branch_rod(demo.soft_link,
                             BasisType::LegendrePolynomial,
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             n_G,
                             Rod::default_rest_strain_fn(),
                             branch_actuation);

        demo.branch_soft_rod = demo.S.add_rod(branch_rod, demo.revolute_rod,
                                             demo_translated(0, 0, 0.5 * demo.rigid_link.geometry.L),
                                             {}, demo.branch_instance);

        return demo;
    }
}


#include <cassert>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <tuple>

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    void check_rigid_rod_actuation()
    {
        const std::vector<int> active_strains = {1, 0, 1, 0, 0, 0};
        const int n_dof = 2;
        const MatrixXd K = (Vector2d(10.0, 20.0)).asDiagonal();
        const MatrixXd D = MatrixXd::Zero(n_dof, n_dof);
        const VectorXd q = VectorXd::Zero(n_dof);

        const Rod default_passive(active_strains);
        assert(default_passive.num_actuators() == 0);
        assert(!default_passive.is_active());
        assert(default_passive.xi_star()[0].isZero());
        assert(default_passive.stiffness().isZero());
        assert(default_passive.damping().isZero());

        const Rod inactive(active_strains, Vector6d::Zero(), K, D, JointControl::Passive);
        assert(inactive.num_actuators() == 0);
        assert(inactive.actuation_matrix(q).cols() == 0);
        const Rod::ActuationResult inactive_act = inactive.actuation_jacobian(q, VectorXd::Zero(0));
        assert(inactive_act.tau_a.isZero());
        assert(inactive_act.dtau_a_dq.isZero());

        const Rod effort_controlled(active_strains, Vector6d::Zero(), K, D, JointControl::Effort);
        assert(effort_controlled.num_actuators() == n_dof);
        assert(effort_controlled.actuation_matrix(q).isApprox(MatrixXd::Identity(n_dof, n_dof)));
        const VectorXd u = Vector2d(3.0, 4.0);
        const Rod::ActuationResult effort_act = effort_controlled.actuation_jacobian(q, u);
        assert(effort_act.tau_a.isApprox(u));
        assert(effort_act.dtau_a_dq.isZero());

        const Rod motion_controlled(active_strains, Vector6d::Zero(), K, D, JointControl::Motion);
        assert(motion_controlled.num_actuators() == n_dof);
        assert(motion_controlled.actuation_matrix(q).isApprox(MatrixXd::Identity(n_dof, n_dof)));
        const Rod::ActuationResult motion_act = motion_controlled.actuation_jacobian(q, u);
        assert(motion_act.tau_a.isApprox(u));
        assert(motion_act.dtau_a_dq.isZero());

        Rod rebuilt(active_strains);
        rebuilt.joint_stiffness = K;
        rebuilt.joint_damping = D;
        rebuilt.rebuild();
        assert(rebuilt.stiffness().isApprox(K));
    }

    void check_default_elastic_rod(const Link& soft_link)
    {
        const Rod rod(soft_link);
        assert(!rod.is_rigid_joint);
        assert(!rod.is_active());
        assert(rod.num_actuators() == 0);
        assert(rod.basis_type == BasisType::LegendrePolynomial);
        assert(rod.active_strains == std::vector<int>({1, 1, 1, 1, 1, 1}));
        assert(rod.xi_order == std::vector<int>({2, 2, 2, 2, 2, 2}));
        assert(rod.n_G == 5);
        assert(rod.n_ele == 0);
        assert(rod.n_G_ele == 0);
        assert(rod.dof() == 18);
        Vector6d xi_eval;
        rod.rest_strain(0.5, xi_eval);
        assert(xi_eval.isApprox(rod.rest_strain(0.5)));

        const Rod global_rod(soft_link,
                             BasisType::LegendrePolynomial,
                             {1, 1, 1, 1, 1, 1},
                             {2, 2, 2, 2, 2, 2},
                             7);
        assert(global_rod.n_G == 7);
        assert(global_rod.n_ele == 0);
        assert(global_rod.n_G_ele == 0);

        Rod rebuilt_global(soft_link);
        rebuilt_global.n_G = 7;
        rebuilt_global.rebuild();
        assert(rebuilt_global.n_G == 7);
        assert(rebuilt_global.num_integration_points() == 9);

        Rod nodal_rod(soft_link,
                      BasisType::FEMLinear,
                      {1, 1, 1, 1, 1, 1},
                      3);
        assert(nodal_rod.n_G == 0);
        assert(nodal_rod.n_ele == 3);
        assert(nodal_rod.n_G_ele == 2);
        assert(nodal_rod.dof() == 24);
        nodal_rod.n_G_ele = 4;
        nodal_rod.rebuild();
        assert(nodal_rod.n_G_ele == 4);
        assert(nodal_rod.num_integration_points() == 16);

        const Rod quadratic_rod(soft_link, BasisType::FEMQuadratic, {1, 1, 1, 1, 1, 1}, 3);
        assert(quadratic_rod.n_G_ele == 3);

        const Rod cubic_rod(soft_link, BasisType::FEMCubic, {1, 1, 1, 1, 1, 1}, 3, 6);
        assert(cubic_rod.n_G_ele == 6);
        assert(cubic_rod.dof() == 60);

        const Rod hermite_rod(soft_link, BasisType::HermiteSpline, {1, 1, 1, 1, 1, 1}, 5);
        assert(hermite_rod.n_G_ele == 4);
        assert(hermite_rod.n_ele == 5);
        assert(hermite_rod.dof() == 72);

        ConstantRoutedActuator route(0.01, 0.0);
        const RoutedActuation routed_actuation({&route});
        const Rod actuated_rod(soft_link,
                               BasisType::LegendrePolynomial,
                               {1, 1, 1, 1, 1, 1},
                               {1, 1, 1, 1, 1, 1},
                               5,
                               Rod::default_rest_strain_fn(),
                               routed_actuation);
        const VectorXd q = VectorXd::Zero(actuated_rod.dof());
        const VectorXd u = VectorXd::Ones(actuated_rod.num_actuators());
        const Rod::ActuationResult act = actuated_rod.actuation_jacobian(q, u);
        assert(act.tau_a.isApprox(actuated_rod.actuation_matrix(q)*u));
        MatrixXd dtau_a_dq(actuated_rod.dof(), actuated_rod.dof());
        MatrixXd B_buf(actuated_rod.dof(), actuated_rod.num_actuators());
        actuated_rod.actuation_jacobian(q, u, dtau_a_dq, B_buf);
        assert(act.dtau_a_dq.isApprox(dtau_a_dq));
        assert(act.B.isApprox(B_buf));
    }
}

int main()
{
    check_rigid_rod_actuation();

    // A fresh, unbuilt Linkage's initial state -- decoupled from
    // build_demo_linkage() below, which returns one already fully assembled.
    {
        Linkage empty;
        assert(empty.num_links() == 0);
        assert(empty.num_rods() == 0);
        assert(empty.num_joints() == 0);
        assert(empty.dof() == 0);
        assert(empty.num_actuators() == 0);
    }

    // add_rod robustness: child_links (rigid OR soft instance indices)
    // declares ATTACHMENT; a soft instance must additionally be EMBODIED,
    // exactly once, via some Rod's own link_instance -- two independent
    // facts, not one (see add_rod's own doc). Double-attaching, double-
    // embodying, or over-building past a fully-assembled Linkage all
    // throw. Self-contained, fresh Linkage -- decoupled from
    // build_demo_linkage() below.
    {
        Linkage L;
        Link rigid;
        rigid.is_soft = false;
        rigid.geometry.L = 0.1;
        rigid.geometry.type = CrossSectionType::Circular;
        rigid.geometry.r = constant(0.01);
        rigid.validate();

        Link soft;
        soft.is_soft = true;
        soft.geometry.L = 0.2;
        soft.geometry.type = CrossSectionType::Circular;
        soft.geometry.r = constant(0.01);
        soft.validate();

        const int rigid_instance = L.add_link(rigid); // links 0
        const int soft_instance = L.add_link(soft);   // links 1
        assert(!L.is_fully_assembled());

        const Rod joint = demo_rigid_joint_rod({1, 0, 0, 0, 0, 0}, JointControl::Passive);
        const Rod elastic(soft);
        bool robustness_threw = false;

        // Wrong mechanism: a rigid instance can't be a link_instance (it
        // never gets a Rod of its own).
        robustness_threw = false;
        try { L.add_rod(elastic, Linkage::NO_PARENT, Matrix4d::Identity(), {}, rigid_instance); }
        catch(const std::invalid_argument&) { robustness_threw = true; }
        assert(robustness_threw);

        // A rigid-joint Rod has no physical Link of its own.
        robustness_threw = false;
        try { L.add_rod(joint, Linkage::NO_PARENT, Matrix4d::Identity(), {}, soft_instance); }
        catch(const std::invalid_argument&) { robustness_threw = true; }
        assert(robustness_threw);

        // Out-of-range instance index.
        robustness_threw = false;
        try { L.add_rod(joint, Linkage::NO_PARENT, Matrix4d::Identity(), {5}); }
        catch(const std::out_of_range&) { robustness_threw = true; }
        assert(robustness_threw);

        // child_links accepts BOTH rigid and soft instances: attach both
        // here, even though soft_instance's own Rod doesn't exist yet.
        const int joint_rod = L.add_rod(joint, Linkage::NO_PARENT, Matrix4d::Identity(),
                                       {rigid_instance, soft_instance});
        assert(!L.is_fully_assembled()); // soft_instance attached but not yet embodied
        assert(L.consuming_rod(rigid_instance) == joint_rod);
        assert(L.consuming_rod(soft_instance) == joint_rod);
        assert(L.embodying_rod(soft_instance) == Linkage::NO_ROD);

        // Double attachment: rigid_instance is already spoken for.
        robustness_threw = false;
        try { L.add_rod(joint, joint_rod, Matrix4d::Identity(), {rigid_instance}); }
        catch(const std::logic_error&) { robustness_threw = true; }
        assert(robustness_threw);

        const int elastic_rod = L.add_rod(elastic, joint_rod, Matrix4d::Identity(), {}, soft_instance);
        assert(L.is_fully_assembled());
        assert(L.embodying_rod(soft_instance) == elastic_rod);

        // Double embodiment: soft_instance already has its own Rod.
        robustness_threw = false;
        try { L.add_rod(elastic, elastic_rod, Matrix4d::Identity(), {}, soft_instance); }
        catch(const std::logic_error&) { robustness_threw = true; }
        assert(robustness_threw);

        // Fully assembled -- no further add_rod call is legitimate, even one
        // that would consume nothing at all.
        robustness_threw = false;
        try { L.add_rod(demo_rigid_joint_rod({0, 1, 0, 0, 0, 0}, JointControl::Passive)); }
        catch(const std::logic_error&) { robustness_threw = true; }
        assert(robustness_threw);
    }

    // precompute_joints() cross-checks a soft instance's declared attachment
    // (child_links) against its own embodying Rod's actual parent_rod --
    // "finally, when all rods are defined, we compute the rod
    // corresponding to every soft link". Attached at rod_A, but embodied
    // with parent_rod = rod_B: inconsistent, must throw.
    {
        Linkage L;
        Link rigid;
        rigid.is_soft = false;
        rigid.geometry.type = CrossSectionType::Circular;
        rigid.geometry.r = constant(0.01);
        rigid.validate();

        Link soft;
        soft.is_soft = true;
        soft.geometry.type = CrossSectionType::Circular;
        soft.geometry.r = constant(0.01);
        soft.validate();

        const std::vector<int> rigid_instances = L.add_link(rigid, 2);
        const int r1 = rigid_instances[0];
        const int r2 = rigid_instances[1]; // a second, unrelated rigid instance
        const int s = L.add_link(soft);

        const int rod_A = L.add_rod(demo_rigid_joint_rod({1, 0, 0, 0, 0, 0}, JointControl::Passive),
                                  Linkage::NO_PARENT, Matrix4d::Identity(), {r1, s});
        const int rod_B = L.add_rod(demo_rigid_joint_rod({0, 1, 0, 0, 0, 0}, JointControl::Passive),
                                  rod_A, Matrix4d::Identity(), {r2});
        L.add_rod(Rod(soft), rod_B, Matrix4d::Identity(), {}, s); // parent_rod = rod_B, not rod_A

        bool cross_check_threw = false;
        try { L.precompute_joints(); }
        catch(const std::logic_error&) { cross_check_threw = true; }
        assert(cross_check_threw);
    }

    // The fixture above, without the cables (this test doesn't need them).
    DemoLinkage demo = build_demo_linkage();
    Linkage& model = demo.S;
    const Link& rigid_link = demo.rigid_link;
    const Link& soft_link = demo.soft_link;
    const int rigid_instance = demo.rigid_instance;
    const int soft_instance = demo.soft_instance;
    const int branch_instance = demo.branch_instance;
    const int revolute_rod = demo.revolute_rod;
    const int spherical_rod = demo.spherical_rod;
    const int soft_body_rod = demo.soft_body_rod;
    const int branch_soft_rod = demo.branch_soft_rod;
    bool threw = false;

    check_default_elastic_rod(soft_link);

    assert(revolute_rod == 0);
    assert(spherical_rod == 1);
    assert(soft_body_rod == 2);
    assert(branch_soft_rod == 3);
    assert(model.num_rods() == 4);

    // build_demo_linkage() calls add_link(rigid_link) (1 instance) then
    // add_link(soft_link, 2) (soft_instance + branch_instance) -- exposed on
    // DemoLinkage as rigid_instance/soft_instance/branch_instance, bound
    // above. links stays at 2: 3 *instances*, but still only 2 unique
    // Link *definitions*.
    assert(model.links.size() == 2);
    assert(model.num_links() == 3);
    assert(model.link_index[0] == 0);
    assert(model.link_index[1] == 1);
    assert(model.link_index[2] == 1);

    assert(model.rods[revolute_rod].parent_rod == Linkage::NO_PARENT);
    assert(model.rods[spherical_rod].parent_rod == revolute_rod);
    assert(model.rods[soft_body_rod].parent_rod == spherical_rod);
    // branch_soft_rod is revolute_rod's *second* child (spherical_rod is
    // its first) -- a genuine branch, not a longer chain. No intermediate
    // 0-dof joint: it parents straight onto revolute_rod.
    assert(model.rods[branch_soft_rod].parent_rod == revolute_rod);
    // n_children == child_links.size(): rigid_instance + branch_instance --
    // 2, the actual proof revolute_rod branches (both attached here, even
    // though branch_instance's own Rod is a separate, later add_rod call).
    assert(model.rods[revolute_rod].n_children == 2);
    assert(model.rods[revolute_rod].child_links == std::vector<int>({rigid_instance, branch_instance}));
    // spherical_rod: only soft_instance (soft_body_rod's own attachment).
    assert(model.rods[spherical_rod].n_children == 1);
    assert(model.rods[spherical_rod].child_links == std::vector<int>({soft_instance}));
    // Neither soft rod has anything attached at its own tip.
    assert(model.rods[soft_body_rod].n_children == 0);
    assert(model.rods[branch_soft_rod].n_children == 0);
    assert(model.rods[revolute_rod].q_start == 0);
    assert(model.rods[revolute_rod].n_dof == 1);
    assert(model.rods[spherical_rod].q_start == 1);
    assert(model.rods[spherical_rod].n_dof == 3);
    assert(model.rods[soft_body_rod].q_start == 4);
    assert(model.rods[soft_body_rod].n_dof == 12);
    assert(static_cast<int>(model.rods[soft_body_rod].rod.Mbar().size()) == model.rods[soft_body_rod].rod.num_integration_points());
    assert(static_cast<int>(model.rods[soft_body_rod].rod.Sigma().size()) == model.rods[soft_body_rod].rod.num_integration_points());
    assert(static_cast<int>(model.rods[soft_body_rod].rod.Upsilon().size()) == model.rods[soft_body_rod].rod.num_integration_points());
    assert(model.rods[branch_soft_rod].q_start == 16);
    assert(model.rods[branch_soft_rod].n_dof == 12);
    assert(model.dof() == 28);
    assert(model.num_actuators() == 4);
    assert(model.rods[spherical_rod].is_offset);
    assert(model.rods[spherical_rod].g_offset.isApprox(demo_translated(0.0, 0.0, rigid_link.geometry.L)));
    assert(model.K.rows() == model.dof());
    assert(model.K.cols() == model.dof());
    assert(model.D.rows() == model.dof());
    assert(model.D.cols() == model.dof());

    model.precompute_joints();

    {
        // revolute_rod's own M sums two things rigidly attached at its own
        // X=1: rigid_link (explicit child_links) and branch_soft_rod (an
        // elastic rod parented directly to it, found via topology, no
        // explicit entry needed). branch_soft_rod's own contribution
        // (Mbar[0]*Ws[0]) is exactly Zero() under the current
        // Gauss-Legendre endpoint-zero-weight scheme, so the sum is
        // numerically just rigid_link's own contribution -- expected, not
        // a bug (see Linkage::children_tip_inertia doc).
        Matrix6d M_link; Matrix4d g_inertia;
        std::tie(M_link, g_inertia) = rigid_inertia(rigid_link);
        const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(g_inertia));
        const Matrix6d expected_M = co_Adjoint_SE3(g_inertia) * M_link * Adginv;
        assert(!expected_M.isZero());
        assert(model.joints[0].M.isApprox(expected_M));
    }

    // spherical_rod has no explicit child_links; its only child
    // (soft_body_rod) is elastic and found automatically -- its own
    // Mbar[0]*Ws[0] is Zero() for the same endpoint-weight reason.
    assert(model.joints[1].M.isZero());

    const int soft_n_ip = 7;
    const int soft_n_joints = soft_n_ip - 1;
    assert(model.num_joints() == 1 + 1 + soft_n_joints + soft_n_joints);
    assert(model.rod_first_joint[revolute_rod] == 0);
    assert(model.rod_last_joint[revolute_rod] == 0);
    assert(model.rod_first_joint[spherical_rod] == 1);
    assert(model.rod_last_joint[spherical_rod] == 1);
    assert(model.rod_first_joint[soft_body_rod] == 2);
    assert(model.rod_last_joint[soft_body_rod] == 2 + soft_n_joints - 1);
    // branch_soft_rod: another soft_n_joints, right after soft_body_rod's
    // own joints (it's a *sibling* rod, not nested under it).
    assert(model.rod_first_joint[branch_soft_rod] == model.rod_last_joint[soft_body_rod] + 1);
    assert(model.rod_last_joint[branch_soft_rod] == model.rod_first_joint[branch_soft_rod] + soft_n_joints - 1);
    assert(model.rod_last_joint[branch_soft_rod] == model.num_joints() - 1);

    assert(model.joints[0].source_rod == revolute_rod);
    assert(model.joints[1].source_rod == spherical_rod);
    for(int j = model.rod_first_joint[soft_body_rod]; j <= model.rod_last_joint[soft_body_rod]; ++j)
        assert(model.joints[j].source_rod == soft_body_rod);
    for(int j = model.rod_first_joint[branch_soft_rod]; j <= model.rod_last_joint[branch_soft_rod]; ++j)
        assert(model.joints[j].source_rod == branch_soft_rod);

    // Only a rod's own first derived joint carries its g_offset and chains
    // onto the parent rod's last joint; later segments of the same rod
    // chain directly onto one another (no gap between them).
    assert(model.joints[0].parent_joint == Linkage::NO_PARENT);
    assert(model.joints[1].parent_joint == 0);
    assert(model.joints[model.rod_first_joint[soft_body_rod]].parent_joint == model.rod_last_joint[spherical_rod]);
    for(int j = model.rod_first_joint[soft_body_rod] + 1; j <= model.rod_last_joint[soft_body_rod]; ++j)
        assert(model.joints[j].parent_joint == j - 1);
    // The branch: chains onto revolute_rod's own joint (0), the *same*
    // parent spherical_rod's joint (1) also chains onto: a real branch (two
    // joints sharing one parent_joint), with no 0-dof joint between.
    assert(model.joints[model.rod_first_joint[branch_soft_rod]].parent_joint == model.rod_last_joint[revolute_rod]);
    assert(model.joints[model.rod_first_joint[branch_soft_rod]].parent_joint == model.joints[1].parent_joint);
    for(int j = model.rod_first_joint[branch_soft_rod] + 1; j <= model.rod_last_joint[branch_soft_rod]; ++j)
        assert(model.joints[j].parent_joint == j - 1);

    // col_end: one past the last column a joint's tip Jacobian can use (its own and
    // its ancestors' q). The branch's dof (16..27) come after the sibling soft
    // rod's (4..15), so its range spans columns it does not depend on.
    {
        auto require = [](bool ok, const char* what) {
            if (!ok) { std::cerr << "FAIL: " << what << "\n"; std::exit(1); }
        };
        require(model.joints[0].col_end == 1, "col_end of the revolute joint");
        require(model.joints[1].col_end == 4, "col_end of the spherical joint");
        for (int j = model.rod_first_joint[soft_body_rod]; j <= model.rod_last_joint[soft_body_rod]; ++j)
            require(model.joints[j].col_end == 16, "col_end of the nested soft rod");
        for (int j = model.rod_first_joint[branch_soft_rod]; j <= model.rod_last_joint[branch_soft_rod]; ++j)
            require(model.joints[j].col_end == 28, "col_end of the branch");

        // The mass tiers (J and the mass recursion on [0, col_end), lower triangle
        // mirrored) against the full Jacobian tier, at a generic state.
        LinkageData full(model), mass(model), mass_only(model);
        std::srand(7);
        for (LinkageData* d : {&full, &mass, &mass_only})
        {
            std::srand(7);
            d->q = VectorXd::Random(model.dof()) * 0.3;
            d->qd = VectorXd::Random(model.dof());
            d->qdd = VectorXd::Random(model.dof());
        }
        inverse_dynamics_forward_jacobian(model, full);
        inverse_dynamics_backward_jacobian(model, full);
        inverse_dynamics_forward_mass(model, mass);
        inverse_dynamics_backward_mass(model, mass);
        inverse_dynamics_forward_mass(model, mass_only);
        backward_mass(model, mass_only);
        const double scale = full.M.cwiseAbs().maxCoeff();
        const double e_M = (mass.M - full.M).cwiseAbs().maxCoeff() / scale;
        const double e_M2 = (mass_only.M - full.M).cwiseAbs().maxCoeff() / scale;
        const double e_ID = (mass.ID - full.ID).cwiseAbs().maxCoeff()
                         / std::max(1.0, full.ID.cwiseAbs().maxCoeff());
        const double e_sym = (mass.M - mass.M.transpose()).cwiseAbs().maxCoeff() / scale;
        std::cout << "mass tiers vs Jacobian tier (branched): |dM| " << e_M << ", |dM| (backward_mass) " << e_M2
                  << ", |dID| " << e_ID << ", asymmetry " << e_sym << "\n";
        require(e_M < 1e-12 && e_M2 < 1e-12, "inverse_dynamics_backward_mass / backward_mass M differs from inverse_dynamics_backward_jacobian");
        require(e_ID < 1e-12, "inverse_dynamics_backward_mass ID differs from inverse_dynamics_backward_jacobian");
        require(e_sym == 0.0, "M not symmetric");
    }

    // Every joint derived from the same rod shares that rod's q_start/dof
    // -- they're different Zanna-collocated views of the same q.
    assert(model.joints[0].q_start == 0);
    assert(model.joints[1].q_start == 1);
    assert(model.joints[0].n_dof == 1);
    assert(model.joints[1].n_dof == 3);
    for(int j = model.rod_first_joint[soft_body_rod]; j <= model.rod_last_joint[soft_body_rod]; ++j)
    {
        assert(model.joints[j].q_start == 4);
        assert(model.joints[j].n_dof == 12);
    }
    for(int j = model.rod_first_joint[branch_soft_rod]; j <= model.rod_last_joint[branch_soft_rod]; ++j)
    {
        assert(model.joints[j].q_start == 16);
        assert(model.joints[j].n_dof == 12);
    }

    // Elastic-segment M is auto-derived (Mbar[k+1]*Ws[k+1]); the last
    // segment lands on the endpoint-padded, zero-weight Xs[n_ip-1], so its
    // M is legitimately Zero() under the current Gauss-Legendre scheme --
    // expected, not a bug (see Rod::build_joints doc). Neither soft_body_rod
    // nor branch_soft_rod has any children of its own, so their own last
    // segments get nothing summed in either.
    assert(model.joints[model.rod_last_joint[soft_body_rod]].M.isZero());
    assert(!model.joints[model.rod_first_joint[soft_body_rod]].M.isZero());
    assert(model.joints[model.rod_last_joint[branch_soft_rod]].M.isZero());
    assert(!model.joints[model.rod_first_joint[branch_soft_rod]].M.isZero());

    LinkageData data(model);
    assert(data.q.size() == model.dof());
    assert(data.qd.size() == model.dof());
    assert(data.qdd.size() == model.dof());
    assert(data.M.rows() == model.dof());
    assert(data.M.cols() == model.dof());
    assert(data.B.rows() == model.dof());
    assert(data.B.cols() == model.num_actuators());
    assert(static_cast<int>(data.rods.size()) == model.num_rods());
    assert(static_cast<int>(data.joints.size()) == model.num_joints());

    for(int r = 0; r < model.num_rods(); ++r)
    {
        assert(data.rods[r].B.rows() == model.rods[r].n_dof);
        assert(data.rods[r].B.cols() == model.rods[r].n_act);
        assert(data.rods[r].tau_act.size() == model.rods[r].n_dof);
        assert(data.rods[r].dtau_act_dq.rows() == model.rods[r].n_dof);
        assert(data.rods[r].dtau_act_dq.cols() == model.rods[r].n_dof);
    }

    for(int j = 0; j < model.num_joints(); ++j)
    {
        assert(data.joints[j].local.S.rows() == 6);
        assert(data.joints[j].local.S.cols() == model.joints[j].n_dof);
        assert(data.joints[j].global.J.rows() == 6);
        assert(data.joints[j].global.J.cols() == model.dof());
        assert(data.joints[j].local.g.isIdentity());
        assert(data.joints[j].local.Adginv.isIdentity());
        assert(data.joints[j].global.g.isIdentity());
        assert(data.joints[j].local.Omega.isZero());
    }

    // add_loop_closure/add_point_wrench take joint indices, not rod indices: a
    // rod's tip is model.rod_last_joint[rod].
    const int revolute_tip_joint = model.rod_last_joint[revolute_rod];
    const int soft_body_tip_joint = model.rod_last_joint[soft_body_rod];

    const int loop_index = model.add_loop_closure(revolute_tip_joint, soft_body_tip_joint);
    assert(loop_index == 0);
    assert(model.num_loop_closures() == 1);
    assert(model.loop_closures[0].joint_A == revolute_tip_joint);
    assert(model.loop_closures[0].joint_B == soft_body_tip_joint);

    Vector6d wrench;
    wrench << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    const int point_wrench_index = model.add_point_wrench(soft_body_tip_joint,
                                                        Matrix4d::Identity(),
                                                        wrench,
                                                        true);
    assert(point_wrench_index == 0);
    assert(model.has_point_wrench);
    assert(model.point_wrenches[0].joint == soft_body_tip_joint);
    assert(model.point_wrenches[0].is_local_wrench);

    // Actuation and generalized force (Actuation.hpp, GeneralizedInternalForce.hpp)
    // at a non-zero q/qd/u: at zero tau would be zero whatever B, K and D are.
    for (int i = 0; i < data.q.size(); ++i)
        data.q(i) = 0.01 * (i + 1);
    for (int i = 0; i < data.qd.size(); ++i)
        data.qd(i) = 0.02 * (i + 1);
    for (int i = 0; i < data.u.size(); ++i)
        data.u(i) = 0.5 * (i + 1);

    compute_actuation_matrix(model, data);
    assert(data.B.rows() == model.dof());
    assert(data.B.cols() == model.num_actuators());
    // revolute_rod is Euclidean + active -> actuation_matrix(q) == Identity,
    // constant regardless of q.
    {
        const Linkage::RodNode& node = model.rods[revolute_rod];
        assert(node.n_act == 1 && node.n_dof == 1);
        assert(std::abs(data.B(node.q_start, node.input_indices[0]) - 1.0) < 1e-12);
    }

    compute_tau(model, data);
    assert(data.tau.size() == model.dof());
    const VectorXd tau_expected = data.tau_a
                                 - model.K * data.q
                                 - model.D * data.qd;
    assert(data.tau.isApprox(tau_expected));

    compute_tau_jacobians(model, data);
    assert(data.dtau_dq.rows() == model.dof());
    assert(data.dtau_dq.cols() == model.dof());
    assert(data.dtau_dq.isApprox(data.dtau_a_dq - model.K));
    // d(tau)/dqd is always exactly -D -- no LinkageData field for it,
    // compute_tau_jacobians doesn't compute it; model.D is already right there.

    threw = false;
    try
    {
        model.add_rod(demo_rigid_joint_rod({0, 0, 1, 0, 0, 0}, JointControl::Effort), 99);
    }
    catch(const std::out_of_range&)
    {
        threw = true;
    }
    assert(threw);

    // build_demo_linkage() consumes every declared instance exactly once
    // (rigid_link -> revolute_rod's child_links, both soft_link instances ->
    // soft_body_rod/branch_soft_rod's own link_instance) -- the Linkage is
    // closed, so even a well-formed add_rod call (valid parent_rod) is
    // refused.
    assert(model.is_fully_assembled());

    threw = false;
    try
    {
        model.add_rod(demo_rigid_joint_rod({1, 0, 0, 0, 0, 0}, JointControl::Passive));
    }
    catch(const std::logic_error&)
    {
        threw = true;
    }
    assert(threw);

    std::cout << "test_linkage: assembled rigid-soft linkage checks passed\n";
    return 0;
}
