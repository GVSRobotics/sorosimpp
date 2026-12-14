#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/math/GaussLegendre.hpp"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace sorosimpp
{
    void Linkage::precompute_hydrodynamics()
    {
        if (!std::isfinite(fluid_density) || fluid_density < 0.0)
            throw std::invalid_argument("fluid_density must be finite and non-negative");
        // Validate before replacing the current samples.
        const auto validate = [](const Link& link)
        {
            if (!link.hydrodynamics.enabled) return;
            const auto& h = link.hydrodynamics;
            if (link.geometry.type != CrossSectionType::Circular)
                throw std::invalid_argument(
                    "Hydrodynamics requires circular geometry; disable it on other links");
            if (!h.added_mass.allFinite() || !h.drag.allFinite() || h.added_mass.minCoeff() < 0.0 ||
                h.drag.minCoeff() < 0.0)
                throw std::invalid_argument("Hydrodynamic coefficients must be finite and non-negative");
        };
        if (fluid_density > 0.0)
        {
            for (const auto& rod : rods)
                if (!rod.rod.is_rigid_joint) validate(rod.rod.link);
            for (const auto& rod : rods)
                for (int idx : rod.child_links)
                    if (!links[link_index[idx]].is_soft) validate(links[link_index[idx]]);
        }
        for (auto& node : joints)
        {
            node.added_mass.setZero();
            node.fluid_samples.clear();
        }
        if (fluid_density == 0.0) return;

        const auto sample = [&](int joint, const Link& link, double X, double weight, const Matrix4d& offset)
        {
            if (!link.hydrodynamics.enabled || weight == 0.0 || joint == NO_PARENT) return;
            const double radius = link.geometry.radius(X);
            const double area = std::numbers::pi * radius * radius;
            FluidSample s;
            s.Ad_inv = Adjoint_SE3(inverse_SE3(offset));
            s.position = offset.topRightCorner<3, 1>();
            const double displaced_mass = fluid_density * area * weight;
            s.displaced_mass = link.hydrodynamics.buoyancy ? displaced_mass : 0.0;
            s.drag = fluid_density * radius * weight * link.hydrodynamics.drag;
            s.drag.x() *= 0.5 * std::numbers::pi;
            Matrix6d added = Matrix6d::Zero();
            added.diagonal().tail<3>() = displaced_mass * link.hydrodynamics.added_mass;
            auto& node = joints[joint];
            const Matrix6d transformed = s.Ad_inv.transpose() * added;
            node.added_mass.noalias() += transformed * s.Ad_inv;
            node.fluid_samples.push_back(s);
        };
        for (int i = 0; i < static_cast<int>(rods.size()); ++i)
        {
            const auto& rod = rods[i];
            if (!rod.rod.is_rigid_joint)
            {
                const auto& points = rod.rod.integration_points();
                const auto& weights = rod.rod.integration_weights();
                for (int k = 1; k < points.size(); ++k)
                    sample(rod_first_joint[i] + k - 1, rod.rod.link, points[k], weights[k],
                           Matrix4d::Identity());
                if (rod.parent_rod != NO_PARENT)
                    sample(rod_last_joint[rod.parent_rod], rod.rod.link, points[0], weights[0], rod.g_offset);
                else if (weights[0] != 0.0)
                    throw std::invalid_argument(
                        "A root rod's fluid endpoint must have zero quadrature weight");
            }
            // Rigid geometry is integrated in its own link frame, independently of its COM.
            for (int idx : rod.child_links)
            {
                const auto& link = links[link_index[idx]];
                if (link.is_soft || !link.hydrodynamics.enabled) continue;
                const GaussLegendre quad(10, 0.0, 1.0);
                for (int k = 0; k < static_cast<int>(quad.points.size()); ++k)
                {
                    Matrix4d offset = Matrix4d::Identity();
                    offset(0, 3) = link.length() * quad.points[k];
                    sample(rod_last_joint[i], link, quad.points[k], link.length() * quad.weights[k], offset);
                }
            }
        }
    }
} // namespace sorosimpp
