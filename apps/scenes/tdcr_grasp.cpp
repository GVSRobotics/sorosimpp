// TDCR grasp (models/worlds/tdcr_grasp.world): a hanging, tapered
// tendon-driven arm whose single surface tendon twists 90 degrees about the
// rod from base to tip, so the bending plane turns along the arm and it wraps
// around a rigid square bar (rigid NCP-ADMM, mu = 0.5).
//
// Settings (--set):
//   stroke=<m> (0.10)  ramp=<s> (0.5)   length-controlled unilateral tendon: the
//                                       displacement follows a smoothstep to `stroke`
//   bilateral                           bilateral length control instead
//   force [tension=<N> (15)]            tension drive instead of length control
//   taper_power=<p> (1)  arm_rb=  arm_rt=   radius profile rt + (rb - rt)(1 - X)^p
//   cable_twist=<deg> (90)  cable_offset=<r> (1)  cable_start=  cable_blend=   tendon path
//   cyl_x=  cyl_z=  cyl_tilt=  cyl_yaw=  cyl_r=   bar placement / cylinder radius
//   self [self_neighborhood=<0|1>]     rod self-contact (local neighbours excluded)
//   csv=<file>                          per-step t, displacement_command, y, u, tip position

#include "Scene.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"   // computeActuatorLengths, computeLengthReference
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp" // forwardPose

#include <coal/shape/geometric_shapes.h>

#include <algorithm>
#include <fstream>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_tdcr_grasp_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        auto m = load_scene(*sc, "tdcr_grasp", args, visuals);
        // Concentrate compliance toward the distal end while keeping the length
        // and the end radii (setup-only model data).
        const double exponent = arg_num(args, "taper_power", 1.0);
        if (exponent < 1.0) throw std::invalid_argument("taper_power must be >= 1");
        const int r = m->world.robot("arm").rod("rod");
        auto& S = m->world.linkage;
        auto& rod = S.rods[r].rod;
        Link link = rod.link;
        // Opaque in the viewer: a cable-carrying rod defaults to translucent.
        link.view_alpha = 1.0;
        const double rb = arg_num(args, "arm_rb", link.geometry.radius(0)), rt = arg_num(args, "arm_rt", link.geometry.radius(1));
        const double L = rod.length();
        link.geometry.r = [=](double X) { return rt + (rb - rt) * std::pow(1.0 - X, exponent); };
        // Tendon at cable_offset x the local radius (1: on the surface); its angle in the
        // cross-section goes linearly from local +y at the base to cable_twist at the tip.
        // cable_start > 0: on the centreline up to cable_start*L, then a smooth step over
        // cable_blend*L to the offset.
        const double phi_L = arg_num(args, "cable_twist", 90.0) * M_PI / 180.0;
        const double off = arg_num(args, "cable_offset", 1.0);
        const double s0 = arg_num(args, "cable_start", 0.0) * L, w = std::max(1e-9, arg_num(args, "cable_blend", 0.08) * L);
        const bool full = s0 <= 0.0;
        auto step = [=](double s) { if (full) return 1.0; const double x = std::clamp((s - s0) / w, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); };
        auto dstep = [=](double s) { if (full) return 0.0; const double x = (s - s0) / w; return (x <= 0.0 || x >= 1.0) ? 0.0 : 6.0 * x * (1.0 - x) / w; };
        auto rad = [=](double s) { return rt + (rb - rt) * std::pow(1.0 - s / L, exponent); };
        auto drad = [=](double s) { return -(rb - rt) * exponent / L * std::pow(1.0 - s / L, exponent - 1); };
        auto actuator = std::make_unique<CustomRoutedActuator>(
            [=](double s) -> Vector3d { const double p = phi_L * s / L, a = off * rad(s) * step(s);
                                        return Vector3d(0, a * std::cos(p), a * std::sin(p)); },
            [=](double s) -> Vector3d { const double p = phi_L * s / L, a = off * rad(s) * step(s);
                                        const double da = off * (drad(s) * step(s) + rad(s) * dstep(s)), dp = phi_L / L;
                                        return Vector3d(0, da * std::cos(p) - a * dp * std::sin(p), da * std::sin(p) + a * dp * std::cos(p)); });
        // Keep the robot file's basis: global (orders, n_G) or nodal (elements, n_G_ele).
        const bool global_basis = rod.basis_type == BasisType::Monomial || rod.basis_type == BasisType::LegendrePolynomial;
        Rod replacement = global_basis
            ? Rod(link, rod.basis_type, rod.active_strains, rod.xi_order, rod.n_G, rod.rest_strain_fn, RoutedActuation({actuator.get()}))
            : Rod(link, rod.basis_type, rod.active_strains, rod.n_ele, rod.n_G_ele, rod.rest_strain_fn, RoutedActuation({actuator.get()}));
        rod = std::move(replacement);
        // precompute_joints rebuilds joint kinematics/inertia, not the assembled K/D.
        const auto& node = S.rods[r];
        S.K.block(node.q_start, node.q_start, node.n_dof, node.n_dof) = rod.stiffness();
        S.D.block(node.q_start, node.q_start, node.n_dof, node.n_dof) = rod.damping();
        S.is_damped = S.D.squaredNorm() > 0.0;
        m->world.actuators.front() = std::move(actuator);
        for (auto& definition : S.links) if (definition.is_soft) definition.geometry = link.geometry;
        S.precompute_joints();

        CollisionModel collision;
        const auto& env = m->world.collision.geometries.at(m->world.environment_geometries.at("object").front());
        Matrix4d g_obj = env.g_offset;
        g_obj(0, 3) = arg_num(args, "cyl_x", g_obj(0, 3));
        g_obj(2, 3) = arg_num(args, "cyl_z", g_obj(2, 3));
        // cyl_tilt: degrees above horizontal; cyl_yaw: degrees about the vertical, from y toward +x.
        if (args.count("cyl_tilt") || args.count("cyl_yaw"))
        {
            const double roll = -(90.0 - arg_num(args, "cyl_tilt", 0.0)) * M_PI / 180.0;
            const double yaw = -arg_num(args, "cyl_yaw", 0.0) * M_PI / 180.0;
            g_obj.topLeftCorner<3, 3>() = (AngleAxisd(yaw, Vector3d::UnitZ()) * AngleAxisd(roll, Vector3d::UnitX())).toRotationMatrix();
        }
        ShapePtr obj_shape = env.shape;
        if (args.count("cyl_r"))
        {
            const auto* c0 = dynamic_cast<const coal::Cylinder*>(env.shape.get());
            if (!c0) throw std::runtime_error("cyl_r: the object is not a cylinder");
            obj_shape = std::make_shared<coal::Cylinder>(arg_num(args, "cyl_r", c0->radius), 2.0 * c0->halfLength);
        }
        collision.add_environment_primitive(obj_shape, g_obj);
        build_rod_collision_geometries(S, collision, r, 128);
        // Self-contact off by default (`self` enables it). When on, pairs within a
        // radius-based material neighbourhood are disabled (a continuous tube's local
        // neighbours are not independent bodies); self_neighborhood=0 keeps all.
        const bool noself = !arg_flag(args, "self");
        for (int a = 1; a < static_cast<int>(collision.geometries.size()); ++a)
            for (int b = a + 1; b < static_cast<int>(collision.geometries.size()); ++b)
            {
                const double Xa = collision.geometries[a].cell / 127.0;
                const double Xb = collision.geometries[b].cell / 127.0;
                const double neighbourhood = 0.8 * M_PI * std::max(link.geometry.radius(Xa), link.geometry.radius(Xb)) + L / 127.0;
                if (noself || (arg_num(args, "self_neighborhood", 1.0) != 0.0 && (Xb - Xa) * L <= neighbourhood))
                    collision.disable_geometry_pair(a, b);
            }
        build_contact_pairs(S, collision);
        m->world.collision = std::move(collision);

        sc->show_contacts = true;
        sc->samples_per_rod = 100;
        // Tendon drive. Default: length-controlled, unilateral (it can only pull): the
        // displacement y = l(q0) - l(q) follows a smoothstep from 0 to `stroke` over
        // `ramp`, then holds; the tension is solved. `force`: a tension drive instead.
        const double ramp = arg_num(args, "ramp", 0.5);
        const auto smooth = [ramp](double t) { const double s = std::clamp(t / ramp, 0.0, 1.0); return s * s * (3.0 - 2.0 * s); };
        if (arg_flag(args, "force"))
        {
            const double force = arg_num(args, "tension", 15.0);
            sc->inputs = [force, smooth](double t, GeneralizedData& g) { g.u.setConstant(-force * smooth(t)); };
        }
        else
        {
            S.set_line_actuator_control(0, arg_flag(args, "bilateral") ? LineActuatorControl::LengthBilateral
                                                                    : LineActuatorControl::LengthUnilateral);
            const double stroke = arg_num(args, "stroke", 0.10);
            sc->inputs = [](double, GeneralizedData& g) { g.u.setZero(); };
            sc->displacement_command = [stroke, smooth](double t, VectorXd& y) { y(0) = stroke * smooth(t); };
        }
        if (const auto csv = args.find("csv"); csv != args.end() && !csv->second.empty())
        {
            struct Log { std::ofstream out; LinkageData data; long step = 0; Log(const Linkage& m, const std::string& p) : out(p), data(m) {} };
            auto log = std::make_shared<Log>(S, csv->second);
            compute_length_reference(S, log->data);
            log->out << "t,displacement_command,y,u,tip_x,tip_y,tip_z\n";
            const Scene* scene = sc.get(); const Linkage* model = &S;
            const int tip = S.rod_last_joint[static_cast<size_t>(r)];
            sc->monitor = [log, scene, model, tip](LinkageData& d)
            {
                LinkageData& w = log->data;
                w.q = d.q;
                forward_pose(*model, w);
                compute_actuator_lengths(*model, w);
                const Vector3d p = w.joints[static_cast<size_t>(tip)].global.g.block<3, 1>(0, 3);
                const double ycmd = d.actuator_displacement_command.size() ? d.actuator_displacement_command(0) : 0.0;
                log->out << static_cast<double>(++log->step) * scene->dt << ',' << ycmd << ','
                         << w.actuator_reference_lengths(0) - w.actuator_lengths(0) << ',' << d.u(0) << ','
                         << p.x() << ',' << p.y() << ',' << p.z() << '\n';
            };
        }
        sc->floor = false;
        sc->T = 2.0;
        sc->contact_arrow_scale = 0.2;
        return sc;
    }
} // namespace sorosimpp
