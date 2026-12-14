// Guided three-filament swimmer with independently scaled fluid effects.
#include "Scene.hpp"
#include "../../examples/underwater/Trident.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/viz/Configuration.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        struct TridentScene
        {
            TridentModel swimmer;
            std::array<TriangleMesh, 3> meshes;
        };

        // Closed circular tube in link coordinates, from x=0 to x=L.
        TriangleMesh cylinder_mesh(const Link& link)
        {
            TriangleMesh mesh;
            constexpr int N = 32;
            for (int end = 0; end < 2; ++end)
                for (int k = 0; k < N; ++k)
                {
                    const double angle = 2 * M_PI * k / N;
                    mesh.vertices.emplace_back(static_cast<float>(end * link.length()),
                                               static_cast<float>(link.geometry.radius(end) * cos(angle)),
                                               static_cast<float>(link.geometry.radius(end) * sin(angle)));
                }
            for (int k = 0; k < N; ++k)
            {
                const int next = (k + 1) % N;
                mesh.triangles.push_back({k, next, N + next});
                mesh.triangles.push_back({k, N + next, N + k});
                if (k > 0 && k < N - 1)
                {
                    mesh.triangles.push_back({0, k + 1, k});
                    mesh.triangles.push_back({N, N + k, N + k + 1});
                }
            }
            return mesh;
        }
    } // namespace

    unique_ptr<Scene> build_underwater_trident_scene(const SceneArgs& args, bool visuals)
    {
        TridentOptions options;
        options.fluid_density = arg_num(args, "rho", 1000);
        options.youngs_modulus = arg_num(args, "E", 661900);
        options.drag_scale = arg_num(args, "drag", 1);
        options.added_mass_scale = arg_num(args, "added", 1);
        const double buoyancy = arg_num(args, "buoyancy", 1), gauss = arg_num(args, "gauss", 3);
        if ((buoyancy != 0 && buoyancy != 1) || gauss != floor(gauss) || gauss < 1 || gauss > 20)
            throw invalid_argument("buoyancy must be 0 or 1; gauss an integer from 1 to 20");
        options.buoyancy = buoyancy != 0;
        options.gauss_points = static_cast<int>(gauss);
        auto owner = make_shared<TridentScene>();
        owner->swimmer = build_trident(options);
        const auto& swimmer = owner->swimmer;
        const Linkage* model = &swimmer.model;
        const int motor = swimmer.motor, slide = swimmer.slide;
        const double omega = arg_num(args, "rpm", 60) * 2 * M_PI / 60;
        auto sc = make_unique<Scene>();
        sc->name = "underwater_trident";
        sc->owner = owner;
        sc->S = model;
        sc->q0 = swimmer.q0;
        sc->qd0 = VectorXd::Zero(model->dof());
        sc->qd0(motor) = omega;
        sc->integrator = Integrator::ImplicitEuler;
        sc->dt = 0.001;
        sc->T = 3;
        sc->floor = false;
        sc->samples_per_rod = 60;
        sc->rod_names = {"guided body", "small body", "motor",      "hook 1",    "hook 2",
                         "hook 3",      "filament 1", "filament 2", "filament 3"};
        sc->inputs = [motor, omega](double, GeneralizedData& data)
        {
            data.u.setZero();
            data.qd(motor) = omega;
        };
        sc->known = [motor, omega](double t, VectorXd& q, VectorXd& qdd)
        {
            q(motor) = omega * t;
            qdd(motor) = 0;
        };
        sc->report = [model, slide, initial = sc->q0(slide)](ostream& os, LinkageData& data)
        {
            os << "  forward displacement=" << -(data.q(slide) - initial)
               << " m, forward speed=" << -data.qd(slide) << " m/s\n";
        };
        if (visuals)
            for (int i = 0; i < 3; ++i)
            {
                const Link& link = model->links[model->link_index[swimmer.rigid_links[i]]];
                owner->meshes[i] = cylinder_mesh(link);
                VisualMeshInstance visual;
                visual.rod = swimmer.rigid_rods[i];
                visual.mesh = &owner->meshes[i];
                visual.color =
                    i == 2 ? std::array<double, 3>{0.3, 0.35, 0.4} : std::array<double, 3>{0.8, 0.36, 0.24};
                sc->visual_meshes.push_back(visual);
            }
        return sc;
    }

    unique_ptr<Scene> build_underwater_buoyancy_scene(const SceneArgs& args, bool)
    {
        auto model = make_shared<Linkage>();
        for (int i = 0; i < 3; ++i)
        {
            Link link;
            link.is_soft = true;
            link.geometry.L = 0.2;
            link.geometry.r = constant(0.025);
            link.material.rho = 900 + 100 * i;
            link.material.E = 1e6;
            link.material.nu = 0.5;
            link.material.eta = 0;
            link.hydrodynamics.drag *= arg_num(args, "drag", 1);
            link.hydrodynamics.added_mass *= arg_num(args, "added", 1);
            const double buoyancy = arg_num(args, "buoyancy", 1);
            if (buoyancy != 0 && buoyancy != 1) throw invalid_argument("buoyancy must be 0 or 1");
            link.hydrodynamics.buoyancy = buoyancy != 0;
            link.color = i == 0   ? std::array<double, 3>{0.2, 0.7, 0.5}
                         : i == 1 ? std::array<double, 3>{0.2, 0.6, 0.9}
                                  : std::array<double, 3>{0.9, 0.5, 0.2};
            link.validate();
            const int instance = model->add_link(link);
            const int slide = model->add_rod(Rod({0, 0, 0, 0, 0, 1}), Linkage::NO_PARENT,
                                             translated(0, 0.15 * (i - 1), 0), {instance});
            model->add_rod(
                Rod(link, BasisType::LegendrePolynomial, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 5), slide,
                Matrix4d::Identity(), {}, instance);
        }
        model->fluid_density = arg_num(args, "rho", 1000);
        model->set_gravity_vector(Vector3d(0, 0, -9.81));
        model->precompute_joints();
        auto sc = make_unique<Scene>();
        sc->name = "underwater_buoyancy";
        sc->owner = model;
        sc->S = model.get();
        sc->q0 = VectorXd::Zero(model->dof());
        sc->qd0 = VectorXd::Constant(model->dof(), arg_num(args, "initial_speed", 0));
        sc->floor = false;
        sc->T = 2;
        sc->integrator = Integrator::ImplicitEuler;
        sc->report = [](ostream& os, LinkageData& data)
        {
            os << "  rise/neutral/sink z=" << data.q.transpose() << " m, vz=" << data.qd.transpose()
               << " m/s\n";
        };
        return sc;
    }
} // namespace sorosimpp
