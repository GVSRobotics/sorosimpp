#include "sorosimpp/viz/VisualTypes.hpp"

using namespace std;
using namespace Eigen;

namespace
{
    // xi = [omega_x, omega_y, omega_z, v_x, v_y, v_z] convention.
    const char* strain_component_name(int i)
    {
        static const char* names[6] = { "torsion", "bending_y", "bending_z", "elongation", "shear_y", "shear_z" };
        return names[i];
    }
    const char* rigid_dof_name(int i)
    {
        static const char* names[6] = { "rotation_x", "rotation_y", "rotation_z", "translation_x", "translation_y", "translation_z" };
        return names[i];
    }

    bool is_global_basis(sorosimpp::BasisType t)
    {
        return t == sorosimpp::BasisType::Monomial || t == sorosimpp::BasisType::LegendrePolynomial;
    }

    // Nodal (FEM*/Hermite) mode count per component -- depends on n_ele only.
    int nodal_modes_per_component(sorosimpp::BasisType t, int n_ele)
    {
        switch (t)
        {
            case sorosimpp::BasisType::FEMLinear:     return n_ele + 1;
            case sorosimpp::BasisType::FEMQuadratic:  return 2 * n_ele + 1;
            case sorosimpp::BasisType::FEMCubic:
            case sorosimpp::BasisType::HermiteSpline: return 2 * n_ele + 2;
            default:                                  return 0;
        }
    }
}

namespace sorosimpp
{
    std::vector<std::string> categorize_rigid_dof(const Rod& rod)
    {
        std::vector<std::string> labels;
        for (int i = 0; i < 6; ++i)
            if (rod.active_strains[i] != 0)
                labels.push_back(rigid_dof_name(i));
        return labels;
    }

    std::vector<DofComponent> categorize_elastic_dof(const Rod& rod)
    {
        std::vector<DofComponent> comps;
        const bool global = is_global_basis(rod.basis_type);
        int local_idx = 0;
        for (int i = 0; i < 6; ++i)
        {
            if (rod.active_strains[i] == 0) continue;
            DofComponent c;
            c.name = strain_component_name(i);
            c.local_start = local_idx;
            if (global)
            {
                const int order = (i < static_cast<int>(rod.xi_order.size())) ? rod.xi_order[i] : 0;
                for (int m = 0; m <= order; ++m)
                    c.mode_labels.push_back("P" + std::to_string(m));
            }
            else
            {
                const int count = nodal_modes_per_component(rod.basis_type, rod.n_ele);
                for (int m = 1; m <= count; ++m)
                    c.mode_labels.push_back("xi_" + std::to_string(m));
            }
            local_idx += static_cast<int>(c.mode_labels.size());
            comps.push_back(std::move(c));
        }
        return comps;
    }
}
