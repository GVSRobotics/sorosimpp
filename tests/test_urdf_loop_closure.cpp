#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"

#include <Eigen/Geometry>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{

    struct Fixture
    {
        std::filesystem::path path = std::filesystem::temp_directory_path()
            / ("sorosimpp_urdf_closure_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) + ".urdf");
        ~Fixture() { std::error_code error; std::filesystem::remove(path, error); }
        LoadedRobot load(const std::string& xml)
        {
            { std::ofstream out(path); out << xml; require(bool(out), "Cannot write fixture"); }
            return load_robot(path.string());
        }
    };

    std::string soft(const std::string& name, double length)
    {
        return "<link name='" + name + "'><hurdf><deformable>"
            "<geometry length='" + std::to_string(length) + "' radius='0.01'/>"
            "<material youngs_modulus='1000000' poissons_ratio='0.3' density='1000' damping='100'/>"
            "<discretization basis='legendre' quadrature_points='5'>"
            "<orders twist='0' bend_y='0' bend_z='0' stretch='0' shear_y='0' shear_z='0'/>"
            "</discretization></deformable></hurdf></link>";
    }

    std::string joint(const std::string& name, const std::string& type,
                      const std::string& parent, const std::string& child,
                      const std::string& origin = "")
    {
        return "<joint name='" + name + "' type='" + type + "'><parent link='" + parent
            + "'/><child link='" + child + "'/>" + origin + "</joint>";
    }

    // <loop>: `origin` goes to the predecessor, `attributes` to the element.
    std::string loop(const std::string& predecessor, const std::string& successor, const std::string& origin = "",
                     const std::string& attributes = "type='fixed'", const std::string& axis = "")
    {
        return "<loop name='loop' " + attributes + "><predecessor name='" + predecessor + "'>" + origin
            + "</predecessor><successor name='" + successor + "'/>" + axis + "</loop>";
    }

    void expect_rejected(Fixture& fixture, const std::string& xml, const std::string& reason)
    {
        try { fixture.load(xml); }
        catch (const std::exception& error)
        {
            require(std::string(error.what()).find(reason) != std::string::npos,
                    "Unexpected rejection: " + std::string(error.what()));
            return;
        }
        throw std::runtime_error("Expected rejection: " + reason);
    }
}

int main()
{
    try
    {
        Fixture fixture;
        const Matrix3d R = (AngleAxisd(0.4, Vector3d::UnitZ())
                         * AngleAxisd(-0.3, Vector3d::UnitY())
                         * AngleAxisd(0.2, Vector3d::UnitX())).toRotationMatrix();
        const Vector3d displacement = Vector3d(0.4, 0.2, -0.1)
                                    + R * Vector3d(0.6, 0, 0) - Vector3d(1, 0, 0);
        std::ostringstream origin;
        origin << std::setprecision(17) << "<origin xyz='" << displacement.transpose()
               << "' rpy='0.2 -0.3 0.4'/>";
        const std::string tree = "<link name='world'/>" + soft("a", 1.0) + soft("b", 0.6)
            + joint("mount_a", "fixed", "world", "a")
            + joint("mount_b", "fixed", "world", "b",
                    "<origin xyz='0.4 0.2 -0.1' rpy='0.2 -0.3 0.4'/>");
        const std::string closure = loop("a", "b", origin.str());
        // Put the closure before the links to exercise deferred resolution.
        auto loaded = fixture.load("<robot name='test'>" + closure + tree + "</robot>");
        auto open = fixture.load("<robot name='test'>" + tree + "</robot>");
        auto& model = loaded.linkage;
        require(model.num_loop_closures() == 1 && model.num_closure_rows() == 6, "Missing fixed closure");
        require(model.dof() == open.linkage.dof() && model.num_rods() == open.linkage.num_rods()
                    && loaded.joints.size() == open.joints.size(), "Closure changed the tree");
        require(loaded.loop_closures.size() == 1 && loaded.loop_closures[0].closure == 0,
                "Missing closure metadata");
        const auto& lc = model.loop_closures[0];
        require(lc.joint_A == model.rod_last_joint.at(loaded.soft_link_rods.at("a"))
                    && lc.joint_B == model.rod_last_joint.at(loaded.soft_link_rods.at("b")),
                "Soft endpoints must use tip joints, not base owners");
        LinkageData data(model);
        data.q.setZero();
        data.qd.setZero();
        data.qdd.setZero();
        inverse_dynamics_forward_jacobian(model, data);
        const Matrix4d expected = data.joints[lc.joint_A].global.g * lc.g_A_cl;
        require(expected.isApprox(data.joints[lc.joint_B].global.g * lc.g_B_cl, 1e-11),
                "Relative origin has the wrong direction or frame");
        closure_jacobians(model, data); // A (constraint_jacobian) is a Jacobian-tier output
        require(data.constraint_residual.norm() < 1e-8,
                "Rest closure should be satisfied");
        require(data.constraint_jacobian.cols() == model.dof()
                    && data.constraint_jacobian.norm() > 0.1,
                "Closure must couple soft coordinates");
        // With zero velocity/acceleration, stretching either rod gives a known
        // translation error log(g_AB) (B relative to A, in A's closure frame).
        // Check the 1/T_BS^2 gain and its derivative.
        for (const auto& name : {"a", "b"})
        {
            data.q.setZero();
            const int stretch_coordinate = model.rods[loaded.soft_link_rods.at(name)].q_start + 3;
            data.q(stretch_coordinate) = 0.1;
            inverse_dynamics_forward_jacobian(model, data);
            Vector6d expected_pose_error = Vector6d::Zero();
            if (std::string(name) == "a") // A's frame moves away from B: B shifts back in A
                expected_pose_error.tail<3>() = -(R.transpose() * Vector3d(0.1, 0, 0));
            else                          // B's tip advances 0.6*0.1 along its own x
                expected_pose_error.tail<3>() = Vector3d(0.06, 0, 0);
            for (double stabilization_time : {0.01, 0.05})
            {
                model.T_BS = stabilization_time;
                closure_jacobians(model, data);
                const Vector6d expected_residual = expected_pose_error
                    / (stabilization_time * stabilization_time);
                require((data.constraint_residual - expected_residual).norm() < 1e-8,
                        "Position stabilization must use the 1/T_BS^2 gain");
                require((data.d_constraint_residual_dq.col(stretch_coordinate)
                            - expected_residual / 0.1).norm() < 1e-7,
                        "Position stabilization Jacobian must use the same gain");
            }
        }

        // Rigid marker nested below a soft tip, through two folded fixed joints.
        const std::string markers = "<link name='spacer'/><link name='marker'/>"
            + joint("spacer_mount", "fixed", "a", "spacer",
                    "<origin xyz='0.1 0.2 0' rpy='0 0 0.5'/>")
            + joint("marker_mount", "fixed", "spacer", "marker",
                    "<origin xyz='0.3 0 0' rpy='0.1 0 0'/>");
        for (bool reverse : {false, true})
        {
            auto rigid = fixture.load("<robot name='test'>" + tree + markers
                + loop(reverse ? "b" : "marker",
                        reverse ? "marker" : "b", origin.str()) + "</robot>");
            const auto& c = rigid.linkage.loop_closures[0];
            require((reverse ? c.joint_B : c.joint_A)
                        == rigid.linkage.rod_last_joint.at(rigid.soft_link_rods.at("a")),
                    "Rigid marker must retain its owner joint");
            Matrix4d marker_offset = Matrix4d::Identity();
            marker_offset.topLeftCorner<3, 3>() =
                (AngleAxisd(0.5, Vector3d::UnitZ()) * AngleAxisd(0.1, Vector3d::UnitX())).toRotationMatrix();
            marker_offset.topRightCorner<3, 1>() = Vector3d(0.1, 0.2, 0)
                + AngleAxisd(0.5, Vector3d::UnitZ()) * Vector3d(0.3, 0, 0);
            if (reverse) require(c.g_B_cl.isApprox(marker_offset, 1e-12), "Lost rigid child offset");
            else require(c.g_A_cl.isApprox(marker_offset * rigid.loop_closures[0].predecessor_offset, 1e-12),
                         "Lost rigid parent offset or reversed composition");
        }
        expect_rejected(fixture, "<robot>" + tree
            + loop("a", "missing") + "</robot>", "Missing link");
        expect_rejected(fixture, "<robot>" + tree
            + loop("a", "a") + "</robot>", "must be different");
        expect_rejected(fixture, "<robot>" + tree + closure + closure + "</robot>", "Duplicate joint");
        // type='revolute' frees its axis, type='custom' any combination.
        {
            auto pin = fixture.load("<robot name='test'>" + tree
                + loop("a", "b", origin.str(), "type='revolute'", "<axis xyz='0 0 1'/>") + "</robot>");
            auto planar = fixture.load("<robot name='test'>" + tree
                + loop("a", "b", origin.str(), "type='custom' free='1 1 1 0 0 1'")
                + "</robot>");
            require(pin.linkage.num_closure_rows() == 5 && planar.linkage.num_closure_rows() == 2,
                    "A revolute and a custom loop must release those components");
        }
        expect_rejected(fixture, "<robot>" + tree
            + loop("a", "b", "", "type='revolute'", "<axis xyz='1 1 0'/>")
            + "</robot>", "along x, y or z");
        expect_rejected(fixture, "<robot>" + tree
            + loop("a", "b", "", "type='fixed' free='0 0 1 0 0 0'")
            + "</robot>", "goes with type");
        expect_rejected(fixture, "<robot>" + tree
            + loop("a", "b", "<origin xyz='bad'/>")
            + "</robot>", "Expected three numbers");
        expect_rejected(fixture, "<robot>" + tree
            + joint("extra_parent", "fixed", "a", "b") + "</robot>", "Multiple parents");
        std::cout << "[ok] URDF tip closures, relative transforms, deformed constraints, and validation\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
