// Viewer: the GPU meshes of a model, and their update at a configuration q.
#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerInternal.hpp"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/viz/Configuration.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace viewer_detail;

    void Viewer::build_scene()
    {
        int palette_idx = 0;
        vector<pair<Link, std::array<double, 3>>> seen_colors;

        rod_mesh_index_.assign(static_cast<size_t>(S_->num_rods()), -1);
        for (int i = 0; i < S_->num_rods(); ++i)
        {
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(i)];
            if (node.rod.is_rigid_joint) continue;

            TubeMesh mesh;
            mesh.init(samples_per_rod_ + 1, num_rings(node.rod.link), resolve_color(node.rod.link, palette_idx, seen_colors),
                     is_faceted(node.rod.link));
            // Translucent when carrying cables, so that they show, unless the link sets its alpha.
            mesh.set_alpha(static_cast<float>(node.rod.link.view_alpha.value_or(node.n_act > 0 ? 0.55 : 1.0)));
            rod_mesh_index_[static_cast<size_t>(i)] = static_cast<int>(rod_meshes_.size());
            rod_meshes_.push_back(std::move(mesh));

            if (node.rod.link.geometry.type == CrossSectionType::Circular)
            {
                stripe_rods_.push_back(i);
                LineMesh stripe;
                stripe.init(samples_per_rod_ + 1, LineMode::Strip);
                stripe_meshes_.push_back(std::move(stripe));
            }
            for (int a = 0; a < node.n_act; ++a)
            {
                cable_refs_.push_back({i, a});
                LineMesh cable;
                cable.init(samples_per_rod_ + 1, LineMode::Strip);
                cable_meshes_.push_back(std::move(cable));
            }
        }

        // Straight-line cables: a polyline through their routing points.
        for (const StraightActuator& sa : S_->straight_actuators)
        {
            LineMesh cable;
            cable.init(static_cast<int>(sa.points.size()), LineMode::Strip);
            straight_cable_meshes_.push_back(std::move(cable));
        }

        for (const RigidBodySegment& seg : rigid_bodies_)
        {
            if (seg.link == nullptr)
                throw invalid_argument("Viewer: RigidBodySegment.link must not be null.");
            TubeMesh mesh;
            mesh.init(2, num_rings(*seg.link), resolve_color(*seg.link, palette_idx, seen_colors), is_faceted(*seg.link));
            mesh.set_alpha(static_cast<float>(seg.link->view_alpha.value_or(1.0)));
            gap_meshes_.push_back(std::move(mesh));
        }

        for (const RigidHub& hub : rigid_hubs_)
        {
            if (hub.link == nullptr)
                throw invalid_argument("Viewer: RigidHub.link must not be null.");
            TubeMesh mesh;
            mesh.init(2, num_rings(*hub.link), resolve_color(*hub.link, palette_idx, seen_colors), is_faceted(*hub.link));
            hub_meshes_.push_back(std::move(mesh));
        }

        for (const VisualMeshInstance& inst : visual_mesh_instances_)
        {
            if (inst.mesh == nullptr)
                throw invalid_argument("Viewer: VisualMeshInstance.mesh must not be null.");
            TriMesh mesh;
            mesh.init(*inst.mesh, inst.color);
            mesh_instances_.push_back(std::move(mesh));
        }

        build_floor();

        constexpr int CONE_SEGMENTS = 16;
        const auto init_arrow = [&](LineMesh& shaft, ConeMesh& cone, const Vector3d& tail, const Vector3d& tip)
        {
            shaft.init(ARROW_POINT_COUNT, LineMode::Lines);
            shaft.update(build_arrow_points(tail, tip));
            cone.init(CONE_SEGMENTS);
            const ArrowHead h = arrow_head(tail, tip);
            cone.update(h.apex, h.dir, h.length, h.radius);
        };
        init_arrow(axis_x_, axis_cone_X_, Vector3d::Zero(), Vector3d(0.2, 0.0, 0.0));
        init_arrow(axis_y_, axis_cone_Y_, Vector3d::Zero(), Vector3d(0.0, 0.2, 0.0));
        init_arrow(axis_z_, axis_cone_Z_, Vector3d::Zero(), Vector3d(0.0, 0.0, 0.2));

        {
            const double mag = S_->gravity_vector.norm();
            const Vector3d dir = (mag > 1e-9) ? (S_->gravity_vector / mag) : Vector3d(0.0, 0.0, -1.0);
            const Vector3d anchor(-0.18, -0.18, 0.5);
            init_arrow(gravity_arrow_, gravity_arrow_cone_, anchor, anchor + 0.12 * dir);
        }

        const int n_rods = S_->num_rods();
        const int triad_capacity = std::max(ARROW_POINT_COUNT, n_rods * 2 * ARROW_POINT_COUNT);
        triad_x_.init(triad_capacity, LineMode::Lines);
        triad_y_.init(triad_capacity, LineMode::Lines);
        triad_z_.init(triad_capacity, LineMode::Lines);
        const int n_triad_cones = std::max(1, n_rods * 2);
        triad_cones_X_.resize(static_cast<size_t>(n_triad_cones));
        triad_cones_Y_.resize(static_cast<size_t>(n_triad_cones));
        triad_cones_Z_.resize(static_cast<size_t>(n_triad_cones));
        for (auto* pool : {&triad_cones_X_, &triad_cones_Y_, &triad_cones_Z_})
            for (ConeMesh& c : *pool) c.init(CONE_SEGMENTS);

        build_joint_glyphs();
        build_collision_meshes();
    }

    void Viewer::set_floor_colors(const std::array<float, 3>& a, const std::array<float, 3>& b)
    {
        floor_color_A_ = a; floor_color_B_ = b;
        if (floor_vao_) { glDeleteVertexArrays(1, &floor_vao_); floor_vao_ = 0; }
        if (floor_vbo_pos_) { glDeleteBuffers(1, &floor_vbo_pos_); floor_vbo_pos_ = 0; }
        if (floor_vbo_normal_) { glDeleteBuffers(1, &floor_vbo_normal_); floor_vbo_normal_ = 0; }
        if (floor_vbo_color_) { glDeleteBuffers(1, &floor_vbo_color_); floor_vbo_color_ = 0; }
        build_floor();
    }

    void Viewer::build_floor()
    {
        // A checkerboard at z = 0, +-20 m: room for long walks, no edge in wide shots.
        constexpr double TILE = 0.15, EXTENT = 20.0;
        const std::array<float, 3> color_A = floor_color_A_, color_B = floor_color_B_; // set_floor_colors()
        const int n_tiles = static_cast<int>(std::round(2.0 * EXTENT / TILE));

        vector<float> pos, normal, color;
        pos.reserve(static_cast<size_t>(n_tiles) * n_tiles * 18);
        normal.reserve(pos.capacity());
        color.reserve(pos.capacity());
        for (int i = 0; i < n_tiles; ++i)
        {
            for (int j = 0; j < n_tiles; ++j)
            {
                const float x0 = static_cast<float>(-EXTENT + i * TILE), x1 = x0 + static_cast<float>(TILE);
                const float y0 = static_cast<float>(-EXTENT + j * TILE), y1 = y0 + static_cast<float>(TILE);
                const std::array<float, 3>& c = ((i + j) % 2 == 0) ? color_A : color_B;
                const float quad[6][3] = {
                    {x0, y0, 0.0f}, {x1, y0, 0.0f}, {x1, y1, 0.0f},
                    {x0, y0, 0.0f}, {x1, y1, 0.0f}, {x0, y1, 0.0f},
                };
                for (const auto& v : quad)
                {
                    pos.insert(pos.end(), {v[0], v[1], v[2]});
                    normal.insert(normal.end(), {0.0f, 0.0f, 1.0f});
                    color.insert(color.end(), {c[0], c[1], c[2]});
                }
            }
        }
        n_floor_verts_ = static_cast<int>(pos.size() / 3);

        glGenVertexArrays(1, &floor_vao_);
        glBindVertexArray(floor_vao_);

        glGenBuffers(1, &floor_vbo_pos_);
        glBindBuffer(GL_ARRAY_BUFFER, floor_vbo_pos_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(pos.size() * sizeof(float)), pos.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(0);

        glGenBuffers(1, &floor_vbo_normal_);
        glBindBuffer(GL_ARRAY_BUFFER, floor_vbo_normal_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(normal.size() * sizeof(float)), normal.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(1);

        glGenBuffers(1, &floor_vbo_color_);
        glBindBuffer(GL_ARRAY_BUFFER, floor_vbo_color_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(color.size() * sizeof(float)), color.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(2);

        glBindVertexArray(0);
    }

    void Viewer::build_joint_glyphs()
    {
        for (int i = 0; i < S_->num_rods(); ++i)
        {
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(i)];
            if (!node.rod.is_rigid_joint) continue;
            for (const string& label : categorize_rigid_dof(node.rod))
            {
                bool is_rotation = false;
                int axis_index = -1;
                if (!parse_rigid_dof_label(label, is_rotation, axis_index)) continue;
                joint_glyph_slots_.push_back({i, axis_index, is_rotation});
                LineMesh mesh;
                mesh.init(32, LineMode::Lines);
                joint_glyph_meshes_.push_back(std::move(mesh));
            }
        }
    }

    bool Viewer::collision_rod_selected(int rod) const
    {
        return std::find(collision_rods_.begin(), collision_rods_.end(), rod) != collision_rods_.end();
    }

    bool Viewer::geometry_selected(size_t p) const
    {
        if (collision_rods_.empty() || collision_ == nullptr) return true;
        const CollisionGeometry& px = collision_->geometries[p];
        if (px.rod >= 0) return collision_rod_selected(px.rod);
        if (px.parent_joint < 0) return false;                    // environment
        for (int r = 0; r < S_->num_rods(); ++r)
            if (px.parent_joint >= S_->rod_first_joint[static_cast<size_t>(r)] && px.parent_joint <= S_->rod_last_joint[static_cast<size_t>(r)])
                return collision_rod_selected(r);
        return false;
    }

    void Viewer::build_collision_meshes()
    {
        if (collision_ == nullptr) return;
        const auto& geometries = collision_->geometries;
        collision_wires_local_.reserve(geometries.size());
        for (const CollisionGeometry& geometry : geometries)
        {
            Wire w = collision_wire(*geometry.shape);
            LineMesh wire_mesh;
            if (!w.e.empty())
                wire_mesh.init(static_cast<int>(w.e.size()) * 2, LineMode::Lines);
            collision_wires_local_.push_back(std::move(w));
            collision_wire_meshes_.push_back(std::move(wire_mesh));

            LineMesh aabb_mesh;
            aabb_mesh.init(24, LineMode::Lines); // 12 box edges
            collision_aabb_meshes_.push_back(std::move(aabb_mesh));
        }
        for (size_t p = 0; p < collision_->pairs.size(); ++p)
        {
            LineMesh conn;
            conn.init(2, LineMode::Lines);
            pair_connector_meshes_.push_back(std::move(conn));
        }
        ensure_contact_glyph_capacity(collision_->pairs.size());
    }

    void Viewer::ensure_contact_glyph_capacity(size_t n)
    {
        constexpr int CONE_SEGMENTS = 16;
        while (contact_normal_meshes_.size() < n)
        {
            LineMesh a, b, c;
            a.init(ARROW_POINT_COUNT, LineMode::Lines);
            b.init(ARROW_POINT_COUNT, LineMode::Lines);
            c.init(ARROW_POINT_COUNT, LineMode::Lines);
            contact_normal_meshes_.push_back(std::move(a));
            contact_force_meshes_.push_back(std::move(b));
            contact_friction_meshes_.push_back(std::move(c));

            ConeMesh ca, cb, cc;
            ca.init(CONE_SEGMENTS);
            cb.init(CONE_SEGMENTS);
            cc.init(CONE_SEGMENTS);
            contact_normal_cones_.push_back(std::move(ca));
            contact_force_cones_.push_back(std::move(cb));
            contact_friction_cones_.push_back(std::move(cc));
        }
    }

    void Viewer::set_marker_frames(const vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>& frames,
                                     double length)
    {
        has_markers_ = !frames.empty();
        if (!has_markers_) return;
        vector<Vector3d> px, py, pz;
        const size_t cap = frames.size() * ARROW_POINT_COUNT;
        px.reserve(cap); py.reserve(cap); pz.reserve(cap);
        for (const Matrix4d& f : frames)
        {
            const Vector3d o = f.block<3, 1>(0, 3);
            const auto append = [&](vector<Vector3d>& dst, const Vector3d& axis)
            {
                const vector<Vector3d> arrow = build_arrow_points(o, o + length * axis);
                dst.insert(dst.end(), arrow.begin(), arrow.end());
            };
            append(px, f.block<3, 1>(0, 0));
            append(py, f.block<3, 1>(0, 1));
            append(pz, f.block<3, 1>(0, 2));
        }
        const int n = static_cast<int>(cap);
        marker_x_.init(n, LineMode::Lines); marker_x_.update(px);
        marker_y_.init(n, LineMode::Lines); marker_y_.update(py);
        marker_z_.init(n, LineMode::Lines); marker_z_.update(pz);
    }

    void Viewer::refresh_geometry()
    {
        const ConfigurationFrames cfg = compute_configuration(*S_, current_q_, samples_per_rod_);

        // Refit the shadow volume to the bodies: bounding box of every frame origin.
        {
            Vector3d lo = Vector3d::Constant(1e30), hi = Vector3d::Constant(-1e30);
            for (const auto& frames : cfg.rod_frames)
                for (const Matrix4d& g : frames)
                {
                    lo = lo.cwiseMin(g.block<3, 1>(0, 3));
                    hi = hi.cwiseMax(g.block<3, 1>(0, 3));
                }
            // Refitted only when the bodies leave it or it is far too large: a volume moving every
            // frame would make the shadow edges flicker.
            if (lo.x() <= hi.x())
            {
                const Vector3f c = (0.5 * (lo + hi)).cast<float>();
                const float radius = static_cast<float>(0.5 * (hi - lo).norm());
                const float fit = std::max(SHADOW_MIN_HALF_EXTENT,
                                           SHADOW_EXTENT_STEP * std::ceil((radius + SHADOW_PAD) / SHADOW_EXTENT_STEP));
                const bool outside = (c - shadow_center_).norm() + radius + 0.5f * SHADOW_PAD > shadow_half_extent_;
                if (!shadow_fitted_ || outside || fit < 0.5f * shadow_half_extent_)
                {
                    shadow_center_ = c;
                    shadow_half_extent_ = fit + SHADOW_EXTENT_STEP;
                    shadow_fitted_ = true;
                }
            }
        }

        for (int i = 0; i < S_->num_rods(); ++i)
        {
            const int mesh_idx = rod_mesh_index_[static_cast<size_t>(i)];
            if (mesh_idx < 0) continue;
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(i)];
            const auto rings = extrude_link(node.rod.link, cfg.rod_frames[static_cast<size_t>(i)], node.rod.link.n_r);
            rod_meshes_[static_cast<size_t>(mesh_idx)].update(rings);
        }

        for (size_t g = 0; g < rigid_bodies_.size(); ++g)
        {
            const RigidBodySegment& seg = rigid_bodies_[g];
            const Vector3d p0 = cfg.tip_frames[static_cast<size_t>(seg.after_rod)].block<3, 1>(0, 3);
            const Vector3d p1 = cfg.rod_frames[static_cast<size_t>(seg.before_rod)].front().block<3, 1>(0, 3);
            Vector3d dir = p1 - p0;
            dir = (dir.norm() < 1e-12) ? Vector3d(0.0, 0.0, 1.0) : dir.normalized();
            const vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>> frames = {
                tube_frame(p0, dir), tube_frame(p1, dir)};
            gap_meshes_[g].update(extrude_link(*seg.link, frames, seg.link->n_r));
        }

        for (size_t h = 0; h < rigid_hubs_.size(); ++h)
        {
            const RigidHub& hub = rigid_hubs_[h];
            const Matrix4d& frame = cfg.tip_frames[static_cast<size_t>(hub.rod)];
            const double half = 0.5 * hub.link->length();
            Matrix4d Tneg = Matrix4d::Identity(); Tneg(0, 3) = -half;
            Matrix4d Tpos = Matrix4d::Identity(); Tpos(0, 3) = half;
            const vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>> frames = {frame * Tneg, frame * Tpos};
            hub_meshes_[h].update(extrude_link(*hub.link, frames, hub.link->n_r));
        }

        for (size_t m = 0; m < visual_mesh_instances_.size(); ++m)
        {
            const VisualMeshInstance& inst = visual_mesh_instances_[m];
            const Matrix4d base = (inst.rod >= 0)
                                       ? frame_at_abscissa(cfg.rod_frames[static_cast<size_t>(inst.rod)], inst.X)
                                       : Matrix4d::Identity();
            mesh_instances_[m].update(base * inst.g_offset);
        }

        for (size_t c = 0; c < cable_refs_.size(); ++c)
        {
            const CableRef& ref = cable_refs_[c];
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(ref.rod_index)];
            const auto& frames = cfg.rod_frames[static_cast<size_t>(ref.rod_index)];

            vector<Vector3d> pts;
            pts.reserve(frames.size());
            for (size_t k = 0; k < frames.size(); ++k)
            {
                const double X = static_cast<double>(k) / static_cast<double>(frames.size() - 1);
                const Vector3d d = node.rod.dc_fn[static_cast<size_t>(ref.act_index)](X);
                const Vector4d local(0.0, d.y(), d.z(), 1.0);
                const Vector4d world = frames[k] * local;
                pts.emplace_back(world.x(), world.y(), world.z());
            }
            cable_meshes_[c].update(pts);
        }

        if (!straight_cable_meshes_.empty())
        {
            fk_data_->q = current_q_;
            forward_pose(*S_, *fk_data_);
            try
            {
                compute_straight_actuator_geometry(*S_, *fk_data_);
                vector<Vector3d> pts;
                for (size_t a = 0; a < straight_cable_meshes_.size(); ++a)
                {
                    straight_actuator_world_points(*S_, *fk_data_, static_cast<int>(a), pts);
                    straight_cable_meshes_[a].update(pts);
                }
            }
            catch (const std::exception&)
            {
                // A degenerate (zero-length) segment at this q: keep the last drawn cables.
            }
        }

        for (size_t s = 0; stripe_on_ && s < stripe_rods_.size(); ++s)
        {
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(stripe_rods_[s])];
            const auto& frames = cfg.rod_frames[static_cast<size_t>(stripe_rods_[s])];
            vector<Vector3d> pts;
            pts.reserve(frames.size());
            for (size_t k = 0; k < frames.size(); ++k)
            {
                const double X = static_cast<double>(k) / static_cast<double>(frames.size() - 1);
                const double r = 1.03 * node.rod.link.geometry.radius(X);   // just above the surface
                const Vector4d world = frames[k] * Vector4d(0.0, r * std::cos(stripe_phase_), r * std::sin(stripe_phase_), 1.0);
                pts.emplace_back(world.x(), world.y(), world.z());
            }
            stripe_meshes_[s].update(pts);
        }

        {
            vector<Vector3d> px, py, pz;
            const size_t cap = static_cast<size_t>(S_->num_rods()) * 2 * ARROW_POINT_COUNT;
            px.reserve(cap); py.reserve(cap); pz.reserve(cap);
            const double len = 0.045;
            int endpoint_idx = 0;
            for (int i = 0; i < S_->num_rods(); ++i)
            {
                for (const Matrix4d& f : {cfg.rod_frames[static_cast<size_t>(i)].front(), cfg.rod_frames[static_cast<size_t>(i)].back()})
                {
                    const Vector3d o = f.block<3, 1>(0, 3);
                    const auto append = [&](vector<Vector3d>& dst, vector<ConeMesh>& cones, const Vector3d& axis)
                    {
                        const Vector3d tip = o + len * axis;
                        const vector<Vector3d> arrow = build_arrow_points(o, tip);
                        dst.insert(dst.end(), arrow.begin(), arrow.end());
                        const ArrowHead h = arrow_head(o, tip);
                        cones[static_cast<size_t>(endpoint_idx)].update(h.apex, h.dir, h.length, h.radius);
                    };
                    append(px, triad_cones_X_, f.block<3, 1>(0, 0));
                    append(py, triad_cones_Y_, f.block<3, 1>(0, 1));
                    append(pz, triad_cones_Z_, f.block<3, 1>(0, 2));
                    ++endpoint_idx;
                }
            }
            if (S_->num_rods() == 0) { px = build_arrow_points(Vector3d::Zero(), Vector3d::Zero()); py = pz = px; }
            triad_x_.update(px);
            triad_y_.update(py);
            triad_z_.update(pz);
        }

        // Joint symbols, at the joint's tip frame.
        for (size_t s = 0; s < joint_glyph_slots_.size(); ++s)
        {
            const JointGlyphSlot& slot = joint_glyph_slots_[s];
            const Matrix4d& frame = cfg.rod_frames[static_cast<size_t>(slot.rod_index)].back();
            const Vector3d origin = frame.block<3, 1>(0, 3);
            const Vector3d u = frame.block<3, 1>(0, (slot.axis_index + 1) % 3);
            const Vector3d v = frame.block<3, 1>(0, (slot.axis_index + 2) % 3);
            const Vector3d axis_dir = frame.block<3, 1>(0, slot.axis_index);

            vector<Vector3d> pts;
            pts.reserve(32);
            if (slot.is_rotation)
            {
                constexpr int SEG = 16;
                constexpr double START = -0.15 * M_PI, END = 1.55 * M_PI, RADIUS = 0.035;
                Vector3d prev = origin + RADIUS * (std::cos(START) * u + std::sin(START) * v);
                for (int k = 1; k <= SEG; ++k)
                {
                    const double t = START + (END - START) * (static_cast<double>(k) / SEG);
                    const Vector3d cur = origin + RADIUS * (std::cos(t) * u + std::sin(t) * v);
                    pts.push_back(prev); pts.push_back(cur);
                    prev = cur;
                }
            }
            else
            {
                constexpr double HALF_LEN = 0.025;
                pts.push_back(origin - HALF_LEN * axis_dir);
                pts.push_back(origin + HALF_LEN * axis_dir);
                while (static_cast<int>(pts.size()) < 32) { pts.push_back(origin); pts.push_back(origin); }
            }
            joint_glyph_meshes_[s].update(pts);
        }

        if (strain_component_ != StrainComponent::None) refresh_strain_colors();
        refresh_grab();
    }

    void Viewer::reset_strain_colors()
    {
        for (int i = 0; i < S_->num_rods(); ++i)
        {
            const int mesh_idx = rod_mesh_index_[static_cast<size_t>(i)];
            if (mesh_idx >= 0) rod_meshes_[static_cast<size_t>(mesh_idx)].reset_colors();
        }
    }

    void Viewer::refresh_strain_colors()
    {
        if (strain_max_ <= strain_min_) strain_max_ = strain_min_ + 1e-6;

        for (int i = 0; i < S_->num_rods(); ++i)
        {
            const int mesh_idx = rod_mesh_index_[static_cast<size_t>(i)];
            if (mesh_idx < 0) continue;
            const Rod& rod = S_->rods[static_cast<size_t>(i)].rod;
            const int q_start = S_->rods[static_cast<size_t>(i)].q_start;
            const int n_dof = S_->rods[static_cast<size_t>(i)].n_dof;
            VectorXd q_local;
            if (n_dof > 0) q_local = current_q_.segment(q_start, n_dof);
            const int n_r = rod.link.n_r;

            vector<vector<std::array<float, 3>>> colors(static_cast<size_t>(samples_per_rod_) + 1);
            for (int k = 0; k <= samples_per_rod_; ++k)
            {
                const double X = static_cast<double>(k) / samples_per_rod_;
                Vector6d strain = Vector6d::Zero();
                if (n_dof > 0) strain = rod.strain_basis(X) * q_local;
                const Vector6d xi = rod.rest_strain(X) + strain;
                const auto ring = rod.link.geometry.boundary_YZ(X, n_r);
                colors[static_cast<size_t>(k)].resize(ring.size());
                for (size_t j = 0; j < ring.size(); ++j)
                {
                    const double val = surface_strain_value(strain_component_, xi, strain, ring[j].x(), ring[j].y());
                    colors[static_cast<size_t>(k)][j] = jet_color((val - strain_min_) / (strain_max_ - strain_min_));
                }
            }
            rod_meshes_[static_cast<size_t>(mesh_idx)].set_colors(colors);
        }
    }

    void Viewer::refresh_collision()
    {
        fk_data_->q = current_q_;
        inverse_dynamics_forward(*S_, *fk_data_);
        compute_collision_update(*collision_, *fk_data_, *col_data_);

        const bool need_broadphase = toggles_.broadphase || toggles_.contacts;
        if (need_broadphase) compute_broadphase(*collision_, *col_data_, static_cast<double>(broadphase_margin_));

        // Contacts at this pose, when nobody supplies resolved ones.
        if (toggles_.contacts && need_broadphase && live_contacts_ == nullptr && !(has_trajectory_ && traj_contact_forces_ != nullptr))
            compute_narrowphase(*collision_, *col_data_);

        const auto& geometries = collision_->geometries;
        if (toggles_.collision)
            for (size_t p = 0; p < geometries.size(); ++p)
            {
                const Wire& w = collision_wires_local_[p];
                if (w.e.empty()) continue;
                vector<Vector3d> pts;
                pts.reserve(w.e.size() * 2);
                for (const auto& [a, b] : w.e)
                {
                    const Vector4d wa = col_data_->world_g[p] * Vector4d(w.v[static_cast<size_t>(a)].x(), w.v[static_cast<size_t>(a)].y(), w.v[static_cast<size_t>(a)].z(), 1.0);
                    const Vector4d wb = col_data_->world_g[p] * Vector4d(w.v[static_cast<size_t>(b)].x(), w.v[static_cast<size_t>(b)].y(), w.v[static_cast<size_t>(b)].z(), 1.0);
                    pts.emplace_back(wa.x(), wa.y(), wa.z());
                    pts.emplace_back(wb.x(), wb.y(), wb.z());
                }
                collision_wire_meshes_[p].update(pts);
            }

        if (toggles_.broadphase)
        {
            for (size_t p = 0; p < geometries.size(); ++p)
            {
                if (!col_data_->has_aabb[static_cast<size_t>(p)]) continue;
                const auto& box = col_data_->world_aabb[p];
                const Vector3d lo(box.lo[0], box.lo[1], box.lo[2]);
                const Vector3d hi(box.hi[0], box.hi[1], box.hi[2]);
                const vector<Vector3d> c = {
                    {lo.x(), lo.y(), lo.z()}, {hi.x(), lo.y(), lo.z()}, {hi.x(), hi.y(), lo.z()}, {lo.x(), hi.y(), lo.z()},
                    {lo.x(), lo.y(), hi.z()}, {hi.x(), lo.y(), hi.z()}, {hi.x(), hi.y(), hi.z()}, {lo.x(), hi.y(), hi.z()}};
                constexpr int E[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                vector<Vector3d> pts; pts.reserve(24);
                for (auto& e : E) { pts.push_back(c[static_cast<size_t>(e[0])]); pts.push_back(c[static_cast<size_t>(e[1])]); }
                collision_aabb_meshes_[p].update(pts);
            }
            for (size_t k = 0; k < collision_->pairs.size(); ++k)
            {
                const ContactPair& pr = collision_->pairs[k];
                const Vector3d ca = col_data_->world_g[static_cast<size_t>(pr.A)].block<3, 1>(0, 3);
                const Vector3d cb = col_data_->world_g[static_cast<size_t>(pr.B)].block<3, 1>(0, 3);
                pair_connector_meshes_[k].update({ca, cb});
            }
        }
    }
}
