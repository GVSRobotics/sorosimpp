#pragma once

// A chain of soft rods in series, for the tests and benchmarks that need many joints.
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

#include <vector>

namespace sorosimpp
{
    // A plain chain of n_rods identical soft rods in series: many joints for the
    // multithreaded joint kinematics. Each soft rod is Legendre
    // order 1, n_G=5, n_ip=7 -> 6 joints/rod. A soft rod can't itself be the
    // tree's root (nothing upstream to declare its own attachment via
    // child_links -- see Linkage::add_rod/validate_embodied_rods), so a trivial
    // zero-dof rigid anchor goes first and declares instances[0]'s
    // attachment; each soft rod thereafter declares the NEXT one's
    // attachment via its own child_links. n_joints == 1 (anchor, 0 dof) + 6*n_rods.
    inline Linkage build_chain_linkage(int n_rods)
    {
        Link soft_link;
        soft_link.is_soft = true;
        soft_link.geometry.L = 0.1;
        soft_link.geometry.type = CrossSectionType::Rectangular;
        soft_link.geometry.h = linear(0.02, 0.015);
        soft_link.geometry.w = linear(0.015, 0.01);
        soft_link.material.rho = 1100.0;
        soft_link.material.E = 1.0e6;
        soft_link.material.nu = 0.45;
        soft_link.material.eta = 1.0e3;
        soft_link.validate();

        Linkage S;
        const std::vector<int> instances = S.add_link(soft_link, n_rods);
        S.set_gravity_vector(Vector3d(0, 0, -9.81));

        const Rod anchor(std::vector<int>(6, 0));
        int parent = S.add_rod(anchor, Linkage::NO_PARENT, Matrix4d::Identity(), {instances[0]});

        for(int i = 0; i < n_rods; ++i)
        {
            const RoutedActuation no_actuation({});
            const Rod rod(soft_link, BasisType::LegendrePolynomial,
                          {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, 5,
                          Rod::default_rest_strain_fn(), no_actuation);
            const std::vector<int> child_links = (i + 1 < n_rods) ? std::vector<int>{instances[i + 1]}
                                                                  : std::vector<int>{};
            parent = S.add_rod(rod, parent, Matrix4d::Identity(), child_links, instances[i]);
        }
        S.precompute_joints();
        return S;
    }

    // A fixed nonzero state.
    inline void set_chain_state(LinkageData& data)
    {
        for (int i = 0; i < data.q.size(); ++i)
        {
            data.q(i) = 0.02*(i + 1) - 0.05;
            data.qd(i) = 0.03*(i + 1);
            data.qdd(i) = -0.01*(i + 1);
        }
    }
} // namespace sorosimpp
