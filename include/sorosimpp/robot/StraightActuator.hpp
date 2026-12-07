#pragma once

// Straight actuators: a tendon or cable routed through an ordered list of
// points, each fixed to a frame of the linkage -- a rigid body, a section of
// an elastic rod (a spacer disk), or the ground -- and straight between
// consecutive points. Its input u is the uniform axial force (N), u < 0 pulls.
// The routing points are frictionless.
//
// It may stay on one body (a tendon across one joint, or through the
// spacer disks of one rod) or run between any frames of the tree;
// Linkage::add_straight_actuator takes either form.
//
// Every routing point sits on a station: a joint's tip frame (Linkage::attachment_at).
// A disk between two integration points gets its own massless frame joint, which
// the forward pass poses like any joint. The actuator's forces are point forces at
// the stations, carried into ID by the backward pass; its column of B is their
// projection (algorithms/StraightActuation).

#include "sorosimpp/math/types.hpp"
#include <string>
#include <vector>
#include <Eigen/Dense>

#include "sorosimpp/math/LieBrary.hpp"

namespace sorosimpp
{
    // One routing point: its abscissa X on the body `rod`, a fixed offset d
    // in the section frame there, and the body (set by the one-body
    // add_straight_actuator, named by the point for the any-body one):
    //   rod = -1:          the ground; d is the world position (X unused)
    //   rod an elastic rod: X in [0, L] (physical length)
    //   rod a rigid joint:  X = 0 (joint base frame, moves with the parent) or
    //                       X = 1 (joint tip frame, moves with the child)
    // Brace order {X, d, rod}: {X, d} for a one-body actuator.
    struct RoutingPoint
    {
        double   X   = 0.0;
        Vector3d d   = Vector3d::Zero();
        int      rod = -1;
    };

    // A frame carrying routing points (a Linkage::attachment_at result), shared
    // by every actuator that passes there: the tip of joint `joint` times `offset`
    // (joint -1: fixed, the ground or a root rod's base).
    //   frame: `joint` is a frame joint (a disk strictly between two integration
    //          points: the rod's sub-segment up to it, Rod::segment_joint).
    //   slot:  its LinkageData::applied_wrenches entry, counted from the first
    //          actuator slot (-1 when fixed: it takes no wrench).
    struct RoutingStation
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        bool     frame  = false;
        int      joint  = -1;           // joints index whose tip carries the station, -1 = ground
        bool     has_offset = false;
        Matrix4d offset    = Matrix4d::Identity();
        Matrix6d Adoffinv  = Matrix6d::Identity(); // Ad(offset^-1)
        int      slot   = -1;
    };

    struct StraightActuator
    {
        std::vector<RoutingPoint> points;  // in routing order
        std::vector<int> stations;         // Linkage::routing_stations index of each point
        int rod = -1;                 // the body of a one-body actuator, -1 for a multi-body one
        int input_index = -1;             // global input index (axial force), -1 = passive (no input)
        // Optional tension-only spring: axial force u + f_el, f_el = -max(0,
        // stiffness (l - rest_length)). stiffness = 0: no spring, force = u.
        // Set with Linkage::set_straight_actuator_elasticity.
        double stiffness = 0.0;
        double rest_length = 0.0;
        int point_offset = 0;         // first entry in the flattened per-point arrays
        int segment_offset = 0;       // first entry in the flattened per-segment arrays

        // Projection sweep for the column of B: the joints between the stations
        // and their common ancestor joint (exclusive; -1 = the ground), children
        // first, and the coordinates they move as blocks of q ("columns", m).
        // Beyond the ancestor the actuator's forces cancel (equal and opposite).
        struct Block { int q_start = 0, n = 0, col = 0; }; // q[q_start, +n) <-> columns [col, +n)
        int ancestor = -1;
        std::vector<int> joints;           // joints, children first
        std::vector<int> joint_col;         // per joint in `joints`: its coordinates' first column, -1 if none
        std::vector<Block> blocks;         // one per rod moved, ascending q_start
        int m = 0;                    // number of columns
    };

    // ---- Assembly helpers (used by Linkage) ---------------------------------
    class Linkage;

    // Checks an actuator with all its points on rod `rod` and returns it, each
    // point's rod set to `rod`. The rod must have coordinates (an elastic rod, or
    // a movable rigid joint that is not motion-controlled); X must increase,
    // and be 0 or 1 on a rigid joint. Throws with `where` before the message.
    StraightActuator straight_routing_on_rod(const Linkage& model, int rod, const std::vector<RoutingPoint>& points,
                                          const std::string& where);

    // Checks an actuator whose points each name their rod (-1 = ground) and returns
    // it: rods in range, each X within its rod, no two consecutive points equal.
    StraightActuator straight_routing(const Linkage& model, const std::vector<RoutingPoint>& points, const std::string& where);

    // Finds which joints and coordinates `sa` acts on, for building its
    // column of B: the common ancestor joint of its stations, the joints between
    // the stations and that ancestor (children first), and their coordinates.
    // Stores them in sa (ancestor, joints, joint_col, blocks, m). Throws if no
    // coordinate can change its length; `index` is for that message.
    void plan_straight_sweep(const Linkage& model, StraightActuator& sa, int index);
} // namespace sorosimpp
