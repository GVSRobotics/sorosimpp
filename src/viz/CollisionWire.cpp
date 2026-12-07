#include "sorosimpp/viz/CollisionWire.hpp"

#include <cmath>

#include <coal/shape/geometric_shapes.h>

using namespace std;
using namespace Eigen;

namespace
{
    int ring(sorosimpp::Wire& w, double z, double rx, double ry, int n = 16)
    {
        const int s = static_cast<int>(w.v.size());
        for (int k = 0; k < n; ++k)
        {
            const double t = 2.0 * M_PI * k / n;
            w.v.emplace_back(rx * std::cos(t), ry * std::sin(t), z);
            w.e.emplace_back(s + k, s + (k + 1) % n);
        }
        return s;
    }
    void connect(sorosimpp::Wire& w, int s0, int s1, int n = 16)
    {
        for (int k = 0; k < n; ++k) w.e.emplace_back(s0 + k, s1 + k);
    }
}

namespace sorosimpp
{
    Wire collision_wire(const coal::CollisionGeometry& shape)
    {
        Wire w;
        switch (shape.getNodeType())
        {
        case coal::GEOM_CYLINDER:
        {
            const auto& s = static_cast<const coal::Cylinder&>(shape);
            const int a = ring(w, -s.halfLength, s.radius, s.radius), b = ring(w, s.halfLength, s.radius, s.radius);
            connect(w, a, b);
            break;
        }
        case coal::GEOM_CAPSULE:
        {
            const auto& s = static_cast<const coal::Capsule&>(shape);
            const int a = ring(w, -s.halfLength, s.radius, s.radius), b = ring(w, s.halfLength, s.radius, s.radius);
            connect(w, a, b);
            // hemispherical caps: a longitude arc toward +x,-x,+y,-y at each end
            for (int end = -1; end <= 1; end += 2)
                for (int dir = 0; dir < 4; ++dir)
                {
                    const double cx = (dir == 0) ? 1 : (dir == 1) ? -1 : 0;
                    const double cy = (dir == 2) ? 1 : (dir == 3) ? -1 : 0;
                    int prev = -1;
                    for (int k = 0; k <= 6; ++k)
                    {
                        const double phi = 0.5 * M_PI * k / 6;
                        const int idx = static_cast<int>(w.v.size());
                        w.v.emplace_back(cx * s.radius * std::cos(phi), cy * s.radius * std::cos(phi),
                                         end * (s.halfLength + s.radius * std::sin(phi)));
                        if (prev >= 0) w.e.emplace_back(prev, idx);
                        prev = idx;
                    }
                }
            break;
        }
        case coal::GEOM_CONE:
        {
            const auto& s = static_cast<const coal::Cone&>(shape);
            const int base = ring(w, -s.halfLength, s.radius, s.radius);
            const int apex = static_cast<int>(w.v.size());
            w.v.emplace_back(0, 0, s.halfLength);
            for (int k = 0; k < 16; ++k) w.e.emplace_back(apex, base + k);
            break;
        }
        case coal::GEOM_TRUNCATEDCONE:
        {
            const auto& s = static_cast<const coal::TruncatedCone&>(shape);
            const int a = ring(w, -s.halfLength, s.radiusBottom, s.radiusBottom);
            const int b = ring(w, s.halfLength, s.radiusTop, s.radiusTop);
            connect(w, a, b);
            break;
        }
        case coal::GEOM_SPHERE:
        {
            const double R = static_cast<const coal::Sphere&>(shape).radius;
            ring(w, 0, R, R);
            const int a = static_cast<int>(w.v.size());
            for (int k = 0; k < 16; ++k) { const double t = 2 * M_PI * k / 16; w.v.emplace_back(R * std::cos(t), 0, R * std::sin(t)); w.e.emplace_back(a + k, a + (k + 1) % 16); }
            const int c = static_cast<int>(w.v.size());
            for (int k = 0; k < 16; ++k) { const double t = 2 * M_PI * k / 16; w.v.emplace_back(0, R * std::cos(t), R * std::sin(t)); w.e.emplace_back(c + k, c + (k + 1) % 16); }
            break;
        }
        case coal::GEOM_ELLIPSOID:
        {
            const Eigen::Vector3d r = static_cast<const coal::Ellipsoid&>(shape).radii;
            const int a = static_cast<int>(w.v.size());
            for (int k = 0; k < 16; ++k) { const double t = 2 * M_PI * k / 16; w.v.emplace_back(0, r.y() * std::cos(t), r.z() * std::sin(t)); w.e.emplace_back(a + k, a + (k + 1) % 16); }
            const int bx = static_cast<int>(w.v.size());
            for (int k = 0; k < 16; ++k) { const double t = 2 * M_PI * k / 16; w.v.emplace_back(r.x() * std::cos(t), 0, r.z() * std::sin(t)); w.e.emplace_back(bx + k, bx + (k + 1) % 16); }
            const int cz = static_cast<int>(w.v.size());
            for (int k = 0; k < 16; ++k) { const double t = 2 * M_PI * k / 16; w.v.emplace_back(r.x() * std::cos(t), r.y() * std::sin(t), 0); w.e.emplace_back(cz + k, cz + (k + 1) % 16); }
            break;
        }
        case coal::GEOM_HALFSPACE:
        case coal::GEOM_PLANE:
        {
            // Halfspace and Plane both have the surface n.x = d
            const bool half = shape.getNodeType() == coal::GEOM_HALFSPACE;
            const Eigen::Vector3d n0 = half ? static_cast<const coal::Halfspace&>(shape).n
                                            : static_cast<const coal::Plane&>(shape).n;
            const double d = half ? static_cast<const coal::Halfspace&>(shape).d
                                  : static_cast<const coal::Plane&>(shape).d;
            const Eigen::Vector3d n = n0.normalized();
            Eigen::Vector3d u = n.unitOrthogonal(), vv = n.cross(u);
            const Eigen::Vector3d c = n * d;
            const double S = 1.0; // half-side of the drawn patch (the surface is infinite)
            const int b = static_cast<int>(w.v.size());
            w.v.push_back(c + S * u + S * vv); w.v.push_back(c - S * u + S * vv);
            w.v.push_back(c - S * u - S * vv); w.v.push_back(c + S * u - S * vv);
            w.e = {{b, b + 1}, {b + 1, b + 2}, {b + 2, b + 3}, {b + 3, b}, {b, b + 2}, {b + 1, b + 3}};
            break;
        }
        case coal::GEOM_BOX:
        {
            const Eigen::Vector3d h = static_cast<const coal::Box&>(shape).halfSide;
            const int b = static_cast<int>(w.v.size());
            for (double sx : {-1.0, 1.0})
                for (double sy : {-1.0, 1.0})
                    for (double sz : {-1.0, 1.0})
                        w.v.emplace_back(sx * h.x(), sy * h.y(), sz * h.z());
            for (int i = 0; i < 8; ++i)
                for (int j = i + 1; j < 8; ++j)
                {
                    // corners differ in exactly one bit of {x,y,z} sign -> a shared edge
                    const int diff = i ^ j;
                    if (diff == 1 || diff == 2 || diff == 4) w.e.emplace_back(b + i, b + j);
                }
            break;
        }
        default: // ConvexBase: Qhull's vertex adjacency preserves every hull edge,
                 // including long edges of slender boxes and tapered segments.
        {
            const auto* poly = dynamic_cast<const coal::ConvexBase*>(&shape);
            if (!poly || !poly->points) break;
            const unsigned int n = poly->num_points;
            const int b = static_cast<int>(w.v.size());
            for (unsigned int i = 0; i < n; ++i)
                w.v.push_back((*poly->points)[i]);
            if (poly->neighbors)
                for (unsigned int i = 0; i < n; ++i)
                    for (coal::ConvexBase::IndexType k = 0; k < (*poly->neighbors)[i].count; ++k)
                    {
                        const auto j = poly->neighbor(static_cast<coal::ConvexBase::IndexType>(i), k);
                        if (i < j)
                            w.e.emplace_back(b + static_cast<int>(i), b + static_cast<int>(j));
                    }
            break;
        }
        }
        return w;
    }
}
