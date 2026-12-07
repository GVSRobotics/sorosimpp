// Link geometry: cross-section area and second moments against hand-computed
// values (rectangular with a linear taper, circular, elliptical), and the
// validation that rejects non-positive sizes, out-of-range X and Custom sections.
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "sorosimpp/robot/Link.hpp"
#include "check.hpp"

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace
{
    // Purely relative: the section properties are 1e-12 .. 1e-3 in size.
    void require_rel(double actual, double expected, const std::string& name)
    {
        std::ostringstream message;
        message << std::setprecision(10) << name << ": " << actual << " != " << expected;
        require(std::abs(actual - expected) <= 1e-12 * std::abs(expected), message.str());
    }

    void require_throws(const std::function<void()>& f, const std::string& name)
    {
        try { f(); }
        catch (const std::exception&) { return; }
        throw std::runtime_error(name + ": expected an exception");
    }
}

int main()
{
    try
    {
        // Rectangular, width 0.02 -> 0.01 m (along y), height 0.002 m (along z).
        Link rect;
        rect.is_soft = true;
        rect.geometry.L = 0.3;
        rect.geometry.type = CrossSectionType::Rectangular;
        rect.geometry.w = linear(0.02, 0.01);
        rect.geometry.h = constant(0.002);
        rect.validate();
        // {X, A = w h, Iyy = w h^3 / 12, Izz = h w^3 / 12}; Ixx = Iyy + Izz.
        const double rows[3][4] = {{0.0, 4.0e-5, 1.0e-11 * 4.0 / 3.0, 1.0e-9 * 4.0 / 3.0},
                                   {0.5, 3.0e-5, 1.0e-11, 5.625e-10},
                                   {1.0, 2.0e-5, 1.0e-11 * 2.0 / 3.0, 1.0e-10 * 5.0 / 3.0}};
        for (const auto& r : rows)
        {
            const std::string at = " (rectangular, X = " + std::to_string(r[0]) + ")";
            require_rel(rect.geometry.A(r[0]), r[1], "A" + at);
            require_rel(rect.geometry.Iyy(r[0]), r[2], "Iyy" + at);
            require_rel(rect.geometry.Izz(r[0]), r[3], "Izz" + at);
            require_rel(rect.geometry.Ixx(r[0]), r[2] + r[3], "Ixx" + at);
        }

        // Circular, r = 0.03 m: A = pi r^2, Iyy = Izz = pi r^4 / 4, Ixx = pi r^4 / 2.
        Link circle;
        circle.geometry.type = CrossSectionType::Circular;
        circle.geometry.r = constant(0.03);
        circle.validate();
        require_rel(circle.geometry.A(0.5), M_PI * 9.0e-4, "A (circular)");
        require_rel(circle.geometry.Iyy(0.5), M_PI * 8.1e-7 / 4.0, "Iyy (circular)");
        require_rel(circle.geometry.Izz(0.5), M_PI * 8.1e-7 / 4.0, "Izz (circular)");
        require_rel(circle.geometry.Ixx(0.5), M_PI * 8.1e-7 / 2.0, "Ixx (circular)");

        // Elliptical, semi-axes a = 0.04 m (y), b = 0.02 m (z):
        // A = pi a b, Iyy = pi a b^3 / 4, Izz = pi a^3 b / 4.
        Link ellipse;
        ellipse.geometry.type = CrossSectionType::Elliptical;
        ellipse.geometry.a = constant(0.04);
        ellipse.geometry.b = constant(0.02);
        ellipse.validate();
        require_rel(ellipse.geometry.A(0.0), M_PI * 8.0e-4, "A (elliptical)");
        require_rel(ellipse.geometry.Iyy(0.0), M_PI * 8.0e-8, "Iyy (elliptical)");
        require_rel(ellipse.geometry.Izz(0.0), M_PI * 3.2e-7, "Izz (elliptical)");
        require_rel(ellipse.geometry.Ixx(0.0), M_PI * 4.0e-7, "Ixx (elliptical)");

        // Rejections.
        Link vanishing = rect;
        vanishing.geometry.h = linear(0.002, 0.0);
        require_throws([&] { vanishing.validate(); }, "zero height at the tip");
        require_throws([&] { rect.geometry.A(1.5); }, "X outside [0, 1]");
        Link custom;
        custom.geometry.type = CrossSectionType::Custom;
        require_throws([&] { custom.geometry.A(0.5); }, "A of a Custom section");

        std::cout << "[ok] Link: section properties (rectangular, circular, elliptical) and validation\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
