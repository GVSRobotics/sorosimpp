#pragma once

// Link: the geometry (length, cross-section) and material of one rigid or soft body, SI
// units, along its local x. Plain data; validate() checks it and derives a rigid link's
// inertia.

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sorosimpp
{
// -----------------------------------------------------------------------------
// CrossSectionType
// -----------------------------------------------------------------------------

enum class CrossSectionType {
    Circular,
    Rectangular, // along y (w, width) and z (h, height) (Longitudinal axis is x, length L)
    Elliptical,  // along y (a, semi-major) and z (b, semi-minor)
    Custom
};

// -----------------------------------------------------------------------------
// ScalarFunction
// -----------------------------------------------------------------------------

using ScalarFunction = std::function<double(double)>; // X in [0, 1]

// -----------------------------------------------------------------------------
// Helper functions
// -----------------------------------------------------------------------------

// f(X) = value.
inline ScalarFunction constant(double value)
{
    return [=](double) { return value; };
}

// f(X) from value0 at X = 0 to value1 at X = 1.
inline ScalarFunction linear(double value0, double value1)
{
    return [=](double X) { return value0 + X * (value1 - value0); };
}

// f(X); throws unless X is in [0, 1] and the value positive.
inline double eval_positive(
    const ScalarFunction& f,
    double X,
    const std::string& name)
{
    if (!f)
        throw std::runtime_error(name + " is not defined.");

    if (X < 0.0 || X > 1.0)
        throw std::runtime_error(name + ": X = " + std::to_string(X) + " is out of range [0, 1].");

    const double value = f(X);

    if (!(value > 0.0))
        throw std::runtime_error(name + "(X) must be positive for X in [0, 1].");

    return value;
}

// -----------------------------------------------------------------------------
// Geometry
//
// Stores the cross-section shape and length of a link.
// All shape parameters are ScalarFunctions of X in [0, 1] (normalized position
// along the rod axis, where 0 is the proximal end and 1 is the distal end).
//
// Properties:
//   double L                : link length [m]
//   CrossSectionType type   : cross-section type (Circular, Rectangular, Elliptical, Custom)
//   ScalarFunction r        : radius [m]                     — Circular only
//   ScalarFunction h        : height along z [m]             — Rectangular only
//   ScalarFunction w        : width along y [m]              — Rectangular only
//   ScalarFunction a        : semi-major axis along y [m]    — Elliptical only
//   ScalarFunction b        : semi-minor axis along z [m]    — Elliptical only
//
// Methods (X in [0, 1]):
//   double radius(X)        : evaluated r(X)   with positivity check
//   double width(X)         : evaluated w(X)   with positivity check
//   double height(X)        : evaluated h(X)   with positivity check
//   double semi_major(X)     : evaluated a(X)   with positivity check
//   double semi_minor(X)     : evaluated b(X)   with positivity check
//   double A(X)             : cross-sectional area [m^2]     — not available for Custom
//   double Ixx(X)           : polar second moment of area [m^4] (torsional, about x)
//   double Iyy(X)           : second moment of area about y [m^4] (bending)
//   double Izz(X)           : second moment of area about z [m^4] (bending)
//   void validate(n)        : validates L >= 0 and shape functions at n sample points
//
// Usage:
//   link.geometry.L = 0.3;
//   link.geometry.type = CrossSectionType::Circular;
//   link.geometry.r = constant(0.03);
//   link.geometry.r = linear(0.03, 0.01);
//   link.geometry.r = [](double X) { return 0.03 * exp(-X); };
//   double area = link.geometry.A(0.5);
//   double Iyy  = link.geometry.Iyy(0.5);
// -----------------------------------------------------------------------------

struct Geometry {
    double L = 0.3;

    CrossSectionType type = CrossSectionType::Circular;

    ScalarFunction r = constant(0.03); // Circular
    ScalarFunction h = constant(0.02); // Rectangular — height along z
    ScalarFunction w = constant(0.02); // Rectangular — width along y
    ScalarFunction a = constant(0.04); // Elliptical  — semi-major along y
    ScalarFunction b = constant(0.02); // Elliptical  — semi-minor along z

    // The shape values (m) at X in [0, 1].
    double radius(double X)    const { return eval_positive(r, X, "r"); }
    double height(double X)    const { return eval_positive(h, X, "h"); }
    double width(double X)     const { return eval_positive(w, X, "w"); }
    double semi_major(double X) const { return eval_positive(a, X, "a"); }
    double semi_minor(double X) const { return eval_positive(b, X, "b"); }

    // Section area (m^2).
    double A(double X) const
    {
        switch (type) {
            case CrossSectionType::Circular:    return M_PI * radius(X) * radius(X);
            case CrossSectionType::Rectangular: return height(X) * width(X);
            case CrossSectionType::Elliptical:  return M_PI * semi_major(X) * semi_minor(X);
            case CrossSectionType::Custom:
                throw std::runtime_error("Geometry::A(X) not available for Custom cross-section.");
        }
        return 0.0;
    }

    // Polar second moment of area (m^4), about x.
    double Ixx(double X) const
    {
        switch (type) {
            case CrossSectionType::Circular: {
                const double rv = radius(X);
                return M_PI * rv * rv * rv * rv / 2.0;
            }
            case CrossSectionType::Rectangular: {
                const double hv = height(X), wv = width(X);
                return hv * wv * (hv * hv + wv * wv) / 12.0;
            }
            case CrossSectionType::Elliptical: {
                const double av = semi_major(X), bv = semi_minor(X);
                return M_PI * av * bv * (av * av + bv * bv) / 4.0;
            }
            case CrossSectionType::Custom:
                throw std::runtime_error("Geometry::Ixx(X) not available for Custom cross-section.");
        }
        return 0.0;
    }

    // Second moment of area about y (m^4).
    double Iyy(double X) const
    {
        switch (type) {
            case CrossSectionType::Circular: {
                const double rv = radius(X);
                return M_PI * rv * rv * rv * rv / 4.0;
            }
            case CrossSectionType::Rectangular: { // w along y, h along z: Iyy = int z^2 dA
                const double wv = width(X), hv = height(X);
                return wv * hv * hv * hv / 12.0;
            }
            case CrossSectionType::Elliptical: {
                const double av = semi_major(X), bv = semi_minor(X);
                return M_PI * av * bv * bv * bv / 4.0;
            }
            case CrossSectionType::Custom:
                throw std::runtime_error("Geometry::Iyy(X) not available for Custom cross-section.");
        }
        return 0.0;
    }

    // Second moment of area about z (m^4).
    double Izz(double X) const
    {
        switch (type) {
            case CrossSectionType::Circular: {
                const double rv = radius(X);
                return M_PI * rv * rv * rv * rv / 4.0;
            }
            case CrossSectionType::Rectangular: { // Izz = int y^2 dA
                const double wv = width(X), hv = height(X);
                return hv * wv * wv * wv / 12.0;
            }
            case CrossSectionType::Elliptical: {
                const double av = semi_major(X), bv = semi_minor(X);
                return M_PI * av * av * av * bv / 4.0;
            }
            case CrossSectionType::Custom:
                throw std::runtime_error("Geometry::Izz(X) not available for Custom cross-section.");
        }
        return 0.0;
    }

    // Local (Y,Z) cross-section boundary polygon at normalized position X,
    // n points around the perimeter (open ring; the caller closes it).
    // Empty for Custom -- no generic boundary is defined for it.
    std::vector<Eigen::Vector2d> boundary_YZ(double X, int n = 16) const
    {
        std::vector<Eigen::Vector2d> pts;
        switch (type) {
            case CrossSectionType::Circular: {
                const double r = radius(X);
                pts.reserve(n);
                for (int i = 0; i < n; ++i) {
                    const double a = 2.0 * M_PI * i / n;
                    pts.emplace_back(r * std::cos(a), r * std::sin(a));
                }
                break;
            }
            case CrossSectionType::Rectangular: {
                const double hy = 0.5 * width(X);  // half-extent along y
                const double hz = 0.5 * height(X); // half-extent along z
                pts = { {-hy, -hz}, {hy, -hz}, {hy, hz}, {-hy, hz} };
                break;
            }
            case CrossSectionType::Elliptical: {
                const double av = semi_major(X), bv = semi_minor(X);
                pts.reserve(n);
                for (int i = 0; i < n; ++i) {
                    const double t = 2.0 * M_PI * i / n;
                    pts.emplace_back(av * std::cos(t), bv * std::sin(t));
                }
                break;
            }
            case CrossSectionType::Custom:
                break;
        }
        return pts;
    }

    // Throws if a shape value is not positive at X.
    void validate_at(double X) const
    {
        switch (type) {
            case CrossSectionType::Circular:    radius(X); break;
            case CrossSectionType::Rectangular: height(X); width(X); break;
            case CrossSectionType::Elliptical:  semi_major(X); semi_minor(X); break;
            case CrossSectionType::Custom:      break;
        }
    }

    // Throws if L < 0 or a shape value is not positive at one of the sample points.
    void validate(unsigned int n_samples = 20) const
    {
        if (!(L >= 0.0))
            throw std::runtime_error("Geometry.L must be non-negative.");

        if (n_samples < 2) n_samples = 2;

        for (unsigned int i = 0; i < n_samples; ++i) {
            const double X = static_cast<double>(i) / static_cast<double>(n_samples - 1);
            validate_at(X);
        }
    }

    // not a mathematical proof of equality -- r/h/w/a/b are std::function,
    // which has no operator== 
    bool operator==(const Geometry& other) const
    {
        if (L != other.L || type != other.type)
            return false;

        if (type == CrossSectionType::Custom)
            return true;

        static const double samples[] = {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0};
        for (double X : samples) {
            switch (type) {
                case CrossSectionType::Circular:
                    if (radius(X) != other.radius(X)) return false;
                    break;
                case CrossSectionType::Rectangular:
                    if (height(X) != other.height(X) || width(X) != other.width(X)) return false;
                    break;
                case CrossSectionType::Elliptical:
                    if (semi_major(X) != other.semi_major(X) || semi_minor(X) != other.semi_minor(X)) return false;
                    break;
                case CrossSectionType::Custom:
                    break;
            }
        }
        return true;
    }
    bool operator!=(const Geometry& other) const { return !(*this == other); }
};

// -----------------------------------------------------------------------------
// MaterialProperties
//
// Stores material properties of a link.
// rho is common to both rigid and soft links.
// E, nu, eta are soft-only — validated in Link::validate() where is_soft is known.
//
// Properties:
//   double rho   : density [kg/m^3]            — rigid and soft
//   double E     : Young's modulus [Pa]         — soft only
//   double nu    : Poisson's ratio [-]          — soft only
//   double eta   : material damping [Pa.s]      — soft only
//
// Methods:
//   double shear_modulus() : returns G = E / (2*(1+nu))
//   void validate()       : checks rho >= 0 (rho = 0 is a deliberate massless
//                           link -- safe throughout the pipeline, rho is only
//                           ever multiplied, never divided)
//
// Usage:
//   link.material.rho = 1000.0;
//   link.material.E   = 1.0e6;
//   link.material.nu  = 0.4;
//   link.material.eta = 1.0e4;
//   double G = link.material.shear_modulus();
// -----------------------------------------------------------------------------

struct MaterialProperties {
    double rho = 1000.0;
    double E   = 1.0e6;
    double nu  = 0.5;
    double eta = 1.0e4;

    // G = E / (2 (1 + nu)) (Pa).
    double shear_modulus() const
    {
        return E / (2.0 * (1.0 + nu));
    }

    // Throws if rho < 0.
    void validate() const
    {
        if (!(rho >= 0.0))
            throw std::runtime_error("MaterialProperties.rho must be non-negative.");
    }

    bool operator==(const MaterialProperties& other) const
    {
        return rho == other.rho && E == other.E && nu == other.nu && eta == other.eta;
    }
    bool operator!=(const MaterialProperties& other) const { return !(*this == other); }
};

// -----------------------------------------------------------------------------
// Link
//
// Pure data class representing a single link (rigid or soft).
// Rod axis is x. Normalized position X in [0, 1] along the rod.
//
// Properties:
//   bool is_soft                          : true = soft, false = rigid
//   Geometry geometry                    : length L, cross-section type and shape functions
//   MaterialProperties material          : rho (common), E, nu, eta (soft only)
//   Eigen::Matrix<double,6,6> M          : spatial inertia at COM — rigid only. Zero() (the default)
//                                          means "auto-derive from geometry" for a non-Custom shape --
//                                          validate() fills it in unless it's already non-zero (an
//                                          explicit override). Custom shapes always keep whatever M
//                                          is set by hand, Zero() included (an explicitly massless
//                                          rigid link -- e.g. a purely kinematic virtual link).
//                                          rho = 0 (MaterialProperties) is the non-Custom equivalent:
//                                          a real geometry integrating to zero mass/inertia.
//   Eigen::Matrix4d g_inertia            : joint-to-COM transform, i.e. what URDF's <inertial><origin>
//                                          is — rigid only, derived alongside M by validate().
//   optional<array<double,3>> color      : RGB in [0,1], viewer-only (no effect on dynamics).
//                                          Unset (default) = auto-assigned a distinct palette color
//                                          by link index. Ignored for Custom geometry.
//   int n_r                              : radial sample count for Circular/Elliptical viewer rings
//                                          (viewer-only). Ignored for Rectangular (always 4
//                                          corners) and Custom.
//   int n_l                              : axial sample count along the link's length
//                                          (viewer-only). Ignored for Custom.
//
// Methods:
//   double length()                      : returns geometry.L
//   void validate(n = 20)                : validates geometry, material, and type-specific constraints;
//                                          for a rigid, non-Custom shape whose M hasn't been set by
//                                          hand, also auto-derives M/g_inertia from geometry (see
//                                          rigid_inertia()) -- the Link is fully finalized once this
//                                          returns, so callers (e.g. Linkage::add_link) never need to
//                                          compute anything themselves.
//
// All cross-section evaluation is through geometry:
//   link.geometry.radius(X)             : r(X)  — Circular
//   link.geometry.width(X)              : w(X)  — Rectangular
//   link.geometry.height(X)             : h(X)  — Rectangular
//   link.geometry.semi_major(X)          : a(X)  — Elliptical
//   link.geometry.semi_minor(X)          : b(X)  — Elliptical
//   link.geometry.A(X)                  : cross-sectional area [m^2]
//   link.geometry.Ixx(X)                : polar second moment of area [m^4]
//   link.geometry.Iyy(X)                : second moment of area about y [m^4]
//   link.geometry.Izz(X)                : second moment of area about z [m^4]
//
// Usage:
//   Link link;
//   link.is_soft           = false;
//   link.geometry.L       = 0.3;
//   link.geometry.type    = CrossSectionType::Circular;
//   link.geometry.r       = constant(0.03);
//   link.material.rho     = 7800.0;
//   link.validate();
//   double A = link.geometry.A(0.5);
// -----------------------------------------------------------------------------

class Link {
public:
    bool is_soft = true;

    Geometry           geometry{};
    MaterialProperties material{};

    // Fully submerged circular sections. Dimensionless coefficients in local x,y,z.
    struct Hydrodynamics
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        bool enabled = true;
        bool buoyancy = true;
        Eigen::Vector3d added_mass = Eigen::Vector3d(0.0, 0.6, 0.6);
        Eigen::Vector3d drag = Eigen::Vector3d(0.0, 1.1, 1.1);
    };
    Hydrodynamics hydrodynamics;

    // Rigid only. Zero()/Identity() (the defaults)
    Eigen::Matrix<double, 6, 6> M          = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix4d             g_inertia  = Eigen::Matrix4d::Identity(); // URDF's <inertial><origin>: joint-to-COM transform

    // Soft only. Cross-section tensors per unit length, constant along the rod,
    // used instead of the geometry + material ones (SectionTensors) when set, for
    // sections no shape and material give: the symmetric screw inertia, stiffness and
    // damping in the order twist, bend_y, bend_z, stretch, shear_y, shear_z. The derived
    // ones are diagonal: [rho Ix, rho Iy, rho Iz, rho A, rho A, rho A],
    // [G Ix, E Iy, E Iz, E A, G A, G A] and [eta Ix, 3 eta Iy, 3 eta Iz, 3 eta A, eta A, eta A].
    // The geometry still sets collision and drawing.
    std::optional<Eigen::Matrix<double, 6, 6>> section_inertia, section_stiffness, section_damping;

    // Viewer-only plotting hints -- no effect on dynamics, not part of
    // operator== below. All ignored for CrossSectionType::Custom.
    std::optional<std::array<double, 3>> color; // RGB in [0,1]; unset = auto-assigned by link index
    std::optional<double> view_alpha; // opacity in [0,1] for the tube surface; unset = opaque (1)
    int n_r = 16; // radial samples, Circular/Elliptical rings only (Rectangular is always 4 corners)
    int n_l = 20; // axial samples along the link's length

    Link() = default;

    double length() const { return geometry.L; } // m

    // Checks the geometry and material, and derives a rigid link's M and g_inertia.
    void validate(unsigned int n_samples = 20);

    // not full structural equality 
    bool operator==(const Link& other) const
    {
        const auto same = [](const std::optional<Eigen::Matrix<double, 6, 6>>& a,
                             const std::optional<Eigen::Matrix<double, 6, 6>>& b) {
            return a.has_value() == b.has_value() && (!a || *a == *b);
        };
        return hydrodynamics.enabled == other.hydrodynamics.enabled &&
               hydrodynamics.buoyancy == other.hydrodynamics.buoyancy &&
               hydrodynamics.added_mass == other.hydrodynamics.added_mass &&
               hydrodynamics.drag == other.hydrodynamics.drag && is_soft == other.is_soft &&
               geometry == other.geometry && material == other.material &&
               same(section_inertia, other.section_inertia) &&
               same(section_stiffness, other.section_stiffness) &&
               same(section_damping, other.section_damping);
    }
    bool operator!=(const Link& other) const { return !(*this == other); }

private:

    void derive_inertia();
};

} // namespace sorosimpp
