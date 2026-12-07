#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/robot/RigidInertia.hpp"

#include <stdexcept>
#include <tuple>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void Link::validate(unsigned int n_samples)
    {
        geometry.validate(n_samples);
        material.validate();

        if (is_soft) {
            if (!(material.E > 0.0))
                throw std::runtime_error("MaterialProperties.E must be positive.");
            if (!(material.eta >= 0.0))
                throw std::runtime_error("MaterialProperties.eta must be non-negative.");
            if (!(material.nu > -1.0 && material.nu <= 0.5))
                throw std::runtime_error("MaterialProperties.nu must satisfy -1 < nu <= 0.5.");
            // Symmetric positive semi-definite.
            const auto check = [](const std::optional<Eigen::Matrix<double, 6, 6>>& m, const char* name)
            {
                if (!m) return;
                const double scale = m->cwiseAbs().maxCoeff();
                if (!m->allFinite() || (*m - m->transpose()).cwiseAbs().maxCoeff() > 1e-9 * scale)
                    throw std::runtime_error(std::string(name) + " must be finite and symmetric.");
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(*m, Eigen::EigenvaluesOnly);
                if (eig.eigenvalues().minCoeff() < -1e-9 * scale)
                    throw std::runtime_error(std::string(name) + " must be positive semi-definite.");
            };
            check(section_inertia, "Link.section_inertia");
            check(section_stiffness, "Link.section_stiffness");
            check(section_damping, "Link.section_damping");
            return;
        }

        if (geometry.type != CrossSectionType::Custom && !is_soft)
            derive_inertia();
    }

    void Link::derive_inertia()
    {
        if (M.isZero())
            std::tie(M, g_inertia) = rigid_inertia(*this);
    }

} // namespace sorosimpp
