#include "sorosimpp/robot/StraightActuator.hpp"

#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/robot/Linkage.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        constexpr double TOL = 1e-12;
    }

    StraightActuator straight_routing_on_rod(const Linkage& model, int rod, const vector<RoutingPoint>& points,
                                          const string& where)
    {
        if (rod < 0 || rod >= model.num_rods())
            throw std::out_of_range(where + "rod " + std::to_string(rod) + " is out of range.");
        const Linkage::RodNode& node = model.rods[rod];
        if (node.n_dof == 0)
            throw std::invalid_argument(where + "rod " + std::to_string(rod)
                                        + " has no generalized coordinates (fixed joint): a cable on it does nothing.");
        if (node.rod.is_motion_controlled())
            throw std::invalid_argument(where + "rod " + std::to_string(rod)
                                        + " is a motion-controlled joint (its q is prescribed).");
        if (points.size() < 2)
            throw std::invalid_argument(where + "a cable needs at least two routing points.");

        const double L = node.rod.is_rigid_joint ? 1.0 : node.rod.length();
        for (size_t i = 0; i < points.size(); ++i)
        {
            const RoutingPoint& p = points[i];
            const string at = "point " + std::to_string(i) + " (X = " + std::to_string(p.X) + "): ";
            if (!std::isfinite(p.X) || !p.d.allFinite())
                throw std::invalid_argument(where + at + "non-finite position or offset.");
            if (node.rod.is_rigid_joint)
            {
                if (std::abs(p.X) > TOL && std::abs(p.X - 1.0) > TOL)
                    throw std::invalid_argument(where + at + "a rigid joint takes points at X = 0 (parent side) "
                                                "and X = 1 (child side) only.");
            }
            else if (p.X < -TOL * L || p.X > L * (1.0 + TOL))
                throw std::invalid_argument(where + at + "out of the rod's range [0, " + std::to_string(L) + "].");
            if (i > 0 && !(p.X - points[i - 1].X > TOL * L))
                throw std::invalid_argument(where + at + "routing points must be strictly increasing in X.");
        }

        StraightActuator sa;
        sa.rod = rod;
        sa.points = points;
        for (RoutingPoint& p : sa.points)
        {
            p.rod = rod;
            p.X = std::clamp(p.X, 0.0, L); // snap the ends exactly onto the range
        }
        return sa;
    }

    StraightActuator straight_routing(const Linkage& model, const vector<RoutingPoint>& points, const string& where)
    {
        if (points.size() < 2)
            throw std::invalid_argument(where + "a cable needs at least two routing points.");
        StraightActuator sa;
        sa.points = points;
        for (size_t i = 0; i < sa.points.size(); ++i)
        {
            RoutingPoint& p = sa.points[i];
            const string at = "point " + std::to_string(i) + ": ";
            if (p.rod < -1 || p.rod >= model.num_rods())
                throw std::out_of_range(where + at + "rod " + std::to_string(p.rod) + " is out of range (-1 = ground).");
            if (!std::isfinite(p.X) || !p.d.allFinite())
                throw std::invalid_argument(where + at + "non-finite position or offset.");
            if (p.rod >= 0)
            {
                const Rod& rod = model.rods[p.rod].rod;
                if (rod.is_rigid_joint)
                {
                    if (std::abs(p.X) > TOL && std::abs(p.X - 1.0) > TOL)
                        throw std::invalid_argument(where + at + "a rigid joint takes points at X = 0 (parent side) "
                                                    "and X = 1 (child side) only.");
                    p.X = p.X < 0.5 ? 0.0 : 1.0;
                }
                else
                {
                    const double L = rod.length();
                    if (p.X < -TOL * L || p.X > L * (1.0 + TOL))
                        throw std::invalid_argument(where + at + "X = " + std::to_string(p.X)
                                                    + " is out of the rod's range [0, " + std::to_string(L) + "].");
                    p.X = std::clamp(p.X, 0.0, L);
                }
            }
            else
                p.X = 0.0;
            if (i > 0)
            {
                const RoutingPoint& q = sa.points[i - 1];
                if (q.rod == p.rod && std::abs(q.X - p.X) <= TOL && (q.d - p.d).norm() <= TOL)
                    throw std::invalid_argument(where + at + "identical to the previous point (zero-length segment).");
            }
        }
        // One-body cables keep their body (for reporting); the stations decide the math.
        sa.rod = sa.points.front().rod;
        for (const RoutingPoint& p : sa.points)
            if (p.rod != sa.rod) { sa.rod = -1; break; }
        return sa;
    }

    void plan_straight_sweep(const Linkage& model, StraightActuator& sa, int index)
    {
        const auto& joints = model.joints;
        constexpr int NO_PARENT = Linkage::NO_PARENT;
        auto chain = [&](int j) { // j, its parent, ..., then -1 (the ground)
            vector<int> c;
            for (; j != NO_PARENT; j = joints[j].parent_joint) c.push_back(j);
            c.push_back(NO_PARENT);
            return c;
        };

        // Common ancestor of the stations' joints.
        vector<int> common;
        for (size_t i = 0; i < sa.stations.size(); ++i)
        {
            const vector<int> c = chain(model.routing_stations[sa.stations[i]].joint);
            if (i == 0) { common = c; continue; }
            vector<int> kept;
            for (int j : common)
                if (std::find(c.begin(), c.end(), j) != c.end()) kept.push_back(j);
            common = kept;
        }
        sa.ancestor = common.front();

        // The joints from each station down to the ancestor, children first
        // (a child's index is above its parent's).
        sa.joints.clear();
        for (int s : sa.stations)
            for (int j = model.routing_stations[s].joint; j != sa.ancestor && j != NO_PARENT; j = joints[j].parent_joint)
                if (std::find(sa.joints.begin(), sa.joints.end(), j) == sa.joints.end()) sa.joints.push_back(j);
        std::sort(sa.joints.begin(), sa.joints.end(), std::greater<int>());

        // Their coordinates, one block per rod.
        sa.blocks.clear();
        for (int j : sa.joints)
        {
            const Linkage::JointNode& jn = joints[j];
            if (jn.n_dof == 0) continue;
            bool have = false;
            for (const auto& b : sa.blocks) have = have || b.q_start == jn.q_start;
            if (!have) sa.blocks.push_back({jn.q_start, jn.n_dof, 0});
        }
        std::sort(sa.blocks.begin(), sa.blocks.end(),
                  [](const StraightActuator::Block& x, const StraightActuator::Block& y) { return x.q_start < y.q_start; });
        sa.m = 0;
        for (auto& b : sa.blocks) { b.col = sa.m; sa.m += b.n; }
        sa.joint_col.clear();
        for (int j : sa.joints)
        {
            int col = -1;
            for (const auto& b : sa.blocks)
                if (joints[j].n_dof > 0 && b.q_start == joints[j].q_start) col = b.col;
            sa.joint_col.push_back(col);
        }
        if (sa.m == 0)
            throw std::invalid_argument("Straight actuator " + std::to_string(index)
                                        + ": no coordinate moves its routing points relative to each other.");
    }
} // namespace sorosimpp
