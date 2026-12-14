#pragma once

// Guided three-filament swimmer: dimensions in metres, material properties in SI.
#include "sorosimpp/robot/Linkage.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace sorosimpp
{
    struct TridentOptions
    {
        double fluid_density = 1000.0;
        double youngs_modulus = 661900.0;
        double drag_scale = 1.0;
        double added_mass_scale = 1.0;
        bool buoyancy = true;
        int gauss_points = 3;
    };

    struct TridentModel
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Linkage model;
        VectorXd q0;
        std::array<int, 3> rigid_rods;
        std::array<int, 3> rigid_links;
        std::array<int, 3> filament_rods;
        int slide = -1;
        int motor = -1;
    };

    inline TridentModel build_trident(const TridentOptions& options = {})
    {
        if (!std::isfinite(options.youngs_modulus) || options.youngs_modulus <= 0.0 ||
            options.gauss_points < 1 || !std::isfinite(options.drag_scale) || options.drag_scale < 0.0 ||
            !std::isfinite(options.added_mass_scale) || options.added_mass_scale < 0.0)
            throw std::invalid_argument("Invalid Trident material, quadrature, or fluid scale");
        TridentModel result;
        Linkage& model = result.model;
        auto circular_link = [&](double length, double radius, double density, bool soft)
        {
            Link link;
            link.is_soft = soft;
            link.geometry.L = length;
            link.geometry.r = constant(radius);
            link.material.rho = density;
            link.material.E = options.youngs_modulus;
            link.material.nu = 0.5;
            link.material.eta = 10000.0;
            link.hydrodynamics.buoyancy = options.buoyancy;
            link.hydrodynamics.added_mass *= options.added_mass_scale;
            link.hydrodynamics.drag *= options.drag_scale;
            return link;
        };
        const std::array<double, 3> lengths{0.25, 0.15, 0.025};
        const std::array<double, 3> radii{0.075, 0.04, 0.005};
        const std::array<double, 3> densities{1000.0, 1000.0, 7000.0};
        for (int i = 0; i < 3; ++i)
        {
            Link link = circular_link(lengths[i], radii[i], densities[i], false);
            link.hydrodynamics.added_mass = options.added_mass_scale * Vector3d(0.0, 1.5, 1.5);
            link.hydrodynamics.drag = options.drag_scale * Vector3d(0.02, 1.25, 1.25);
            link.validate();
            result.rigid_links[i] = model.add_link(link);
        }
        Link hook = circular_link(0.05, 0.0125, 1000.0, true);
        hook.material.E = 1e6;
        hook.color = std::array<double, 3>{0.95, 0.58, 0.15};
        hook.validate();
        const auto hook_instances = model.add_link(hook, 3);
        Link filament = circular_link(0.7, 0.0125, 1120.0, true);
        filament.geometry.r = linear(0.0125, 0.00565);
        filament.color = std::array<double, 3>{0.15, 0.65, 0.82};
        filament.validate();
        const auto filament_instances = model.add_link(filament, 3);
        auto translation = [](double x)
        {
            Matrix4d g = Matrix4d::Identity();
            g(0, 3) = x;
            return g;
        };
        Matrix4d orientation = Matrix4d::Identity();
        orientation(0, 0) = -1.0;
        orientation(1, 1) = -1.0;
        result.rigid_rods[0] =
            model.add_rod(Rod({0, 0, 0, 1, 0, 0}), Linkage::NO_PARENT, orientation, {result.rigid_links[0]});
        result.rigid_rods[1] = model.add_rod(Rod({0, 0, 0, 0, 0, 0}), result.rigid_rods[0], translation(0.25),
                                             {result.rigid_links[1]});
        const Rod shaft({1, 0, 0, 0, 0, 0}, Vector6d::Zero(), MatrixXd(), MatrixXd(), JointControl::Motion);
        result.rigid_rods[2] =
            model.add_rod(shaft, result.rigid_rods[1], translation(0.15),
                          {result.rigid_links[2], hook_instances[0], hook_instances[1], hook_instances[2]});
        std::array<int, 3> hooks;
        const Rod::RestStrainFn reference = [](double) -> Vector6d
        { return (Vector6d() << 0.0, 14.7655, 0.0, 1.0, 0.0, 0.0).finished(); };
        const Rod hook_rod(hook, BasisType::LegendrePolynomial, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 5,
                           reference);
        for (int i = 0; i < 3; ++i)
        {
            Matrix4d offset = translation(0.025);
            offset.topLeftCorner<3, 3>() =
                Eigen::AngleAxisd(i * 2.0 * std::acos(-1.0) / 3.0, Vector3d::UnitX()).toRotationMatrix();
            hooks[i] = model.add_rod(hook_rod, result.rigid_rods[2], offset, {filament_instances[i]},
                                     hook_instances[i]);
        }
        const Rod tail(filament, BasisType::FEMQuadratic, {1, 1, 1, 0, 0, 0}, 2, options.gauss_points);
        for (int i = 0; i < 3; ++i)
            result.filament_rods[i] =
                model.add_rod(tail, hooks[i], Matrix4d::Identity(), {}, filament_instances[i]);
        model.fluid_density = options.fluid_density;
        model.set_gravity_vector(Vector3d(0, 0, -9.81));
        model.precompute_joints();
        result.slide = model.rods[result.rigid_rods[0]].q_start;
        result.motor = model.rods[result.rigid_rods[2]].q_start;
        result.q0 =
            (VectorXd(47) << 0.018051649179098045, 0, 0.00015639477191844872, 9.3163554466344829e-05,
             3.0015103406168149e-05, 4.3539067798237269e-06, 1.3312859311639298e-06, 1.1739651667254469,
             0.79879423383874082, 0.48524050835831056, 0.20021391469916647, -0.028353473225969286,
             0.011123474478784173, 0.010912018957325681, 0.0094876291054089394, 0.0051713024301166888,
             -0.0010361230810418279, -0.00030150185302925772, -0.00028869151337835121,
             -0.00011111416859199667, -2.8639011005067579e-05, 1.1619490291746208e-05, -0.83629020590171743,
             -0.69304488971359401, -0.47532408492936817, -0.21722680972760272, 0.038426723829668788,
             -1.8940651156542943, -1.5545169209080245, -1.0546310276791333, -0.47767816828132587,
             0.083867279578668907, -3.5961631512338804e-05, -0.00012234679590219258, -4.4977043718336941e-05,
             -2.5715981210364275e-05, 1.5784963189833413e-05, -0.7912917154864163, -0.64510291467547121,
             -0.43397001638937499, -0.19475115727785478, 0.033981808876785737, 1.9116385025646228,
             1.5736059737576658, 1.0716569865231846, 0.48721161429229598, -0.085795705226472563)
                .finished();
        return result;
    }
} // namespace sorosimpp
