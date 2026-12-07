// Single free-floating soft rod dropped on a flat floor, tilted 30 degrees off
// vertical (models/worlds/soft_rod_drop.world). Set up to compare the contact
// solvers on rigid contact: NCP (`ncp`) is rigid, and ICF uses the world's
// stiff, damped floor; both apply the rolling resistance. The headless report
// gives the rod's final base and tip positions.
//
// Settings (--set): planar   a planar rod dropped flat (planar_rod_drop.world)
//                  soft     with ncp: compliant NCP instead of rigid

#include "Scene.hpp"

#include <iomanip>

#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_soft_rod_drop_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        if (arg_flag(args, "planar"))
        {
            load_scene(*sc, "planar_rod_drop", args, visuals);
            sc->show_contacts = true;
            sc->samples_per_rod = 100;
            sc->name = "soft_rod_drop";
            sc->T = 1.0;
            return sc;
        }
        const auto m = load_scene(*sc, "soft_rod_drop", args, visuals);

        // The rod axis is its base frame's x: a 60 degree rotation about y
        // points it down, 30 degrees off vertical.
        sc->q0(1) = M_PI / 3.0;

        // Frame the camera on where the rod comes to rest: flat on the floor,
        // base about (-0.17, -0.17) m (the floating base sits 0.75 m up).
        sc->q_view = VectorXd::Zero(sc->q0.size());
        sc->q_view(3) = -0.17;
        sc->q_view(4) = -0.17;
        sc->q_view(5) = -0.73;

        sc->T = 5.0;

        if (arg_flag(args, "soft")) sc->opt.solver.ncp.baumgarte = 1.0;

        const Linkage* S = &m->world.linkage;
        const RobotInfo& robot = m->world.robot("rod");
        const int base = S->rod_last_joint[robot.rod("base")]; // the base link's frame (floating joint)
        const int tip = S->rod_last_joint[robot.rod("rod")];   // the rod's tip
        sc->report = [S, base, tip](std::ostream& os, LinkageData& data)
        {
            forward_pose_jacobian(*S, data);
            const Vector3d pb = data.joints[base].global.g.topRightCorner<3, 1>();
            const Vector3d pt = data.joints[tip].global.g.topRightCorner<3, 1>();
            os << std::fixed << std::setprecision(4)
               << "  rod base (" << pb.x() << ", " << pb.y() << ", " << pb.z() << ") m, tip ("
               << pt.x() << ", " << pt.y() << ", " << pt.z() << ") m\n"
               << std::defaultfloat;
        };
        return sc;
    }
} // namespace sorosimpp
