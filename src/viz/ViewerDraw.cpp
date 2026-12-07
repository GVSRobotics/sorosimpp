// Viewer: drawing one frame of the 3D view (shadow pass, bodies, floor, overlays).
#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerInternal.hpp"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace viewer_detail;

    void Viewer::setup_shadow_map()
    {
        glGenFramebuffers(1, &shadow_fbo_);

        glGenTextures(1, &shadow_map_tex_);
        glBindTexture(GL_TEXTURE_2D, shadow_map_tex_);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE,
                    0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE); // sampler2DShadow:
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);                 // filtered comparisons
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
        // Outside the map everything is lit.
        constexpr float BORDER[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, BORDER);

        glBindFramebuffer(GL_FRAMEBUFFER, shadow_fbo_);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadow_map_tex_, 0);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    // Orthographic light projection over the shadow volume.
    Matrix4f Viewer::compute_light_VP() const
    {
        const float half = shadow_half_extent_;
        const Vector3f& light_dir = light_dir_;

        // Snap the centre to the shadow map's texel grid (in the light's own
        // right/up axes), so a moving model slides the volume in whole texels
        // and its shadow edges do not shimmer.
        const Vector3f right = light_dir.cross(Vector3f(0.0f, 0.0f, 1.0f)).normalized();
        const Vector3f up = right.cross(light_dir);
        const float texel = 2.0f * half / static_cast<float>(SHADOW_MAP_SIZE);
        Vector3f center = shadow_center_;
        center += right * (std::round(center.dot(right) / texel) * texel - center.dot(right));
        center += up * (std::round(center.dot(up) / texel) * texel - center.dot(up));

        const Vector3f eye = center - half * 3.0f * light_dir;
        const Matrix4f light_view = Camera::look_at(eye, center, Vector3f(0.0f, 0.0f, 1.0f));
        const Matrix4f light_proj = Camera::ortho(-half, half, -half, half, 0.1f, half * 6.0f);
        return light_proj * light_view;
    }

    // Depth of the opaque bodies seen from the light; translucent ones cast no shadow.
    void Viewer::render_shadow_pass(const Matrix4f& light_VP)
    {
        glViewport(0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
        glBindFramebuffer(GL_FRAMEBUFFER, shadow_fbo_);
        glClear(GL_DEPTH_BUFFER_BIT);
        if (!shadows_) { glBindFramebuffer(GL_FRAMEBUFFER, 0); return; } // empty map: everything lit

        shadow_depth_shader_.use();
        shadow_depth_shader_.set_mat4("uLightVP", light_VP.data());
        // A slope-scaled depth offset, against surfaces shadowing themselves.
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(2.5f, 10.0f);
        for (const TubeMesh& m : rod_meshes_) if (m.alpha() >= 1.0f) m.draw();
        for (const TubeMesh& m : gap_meshes_) m.draw();
        for (const TubeMesh& m : hub_meshes_) m.draw();
        for (const TriMesh& m : mesh_instances_) m.draw();
        glDisable(GL_POLYGON_OFFSET_FILL);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    void Viewer::draw_scene(const Matrix4f& VP, const Vector3f& eye_pos, const Matrix4f& light_VP)
    {
        phong_vertex_shader_.use();
        phong_vertex_shader_.set_mat4("uMVP", VP.data());
        phong_vertex_shader_.set_mat4("uLightVP", light_VP.data());
        phong_vertex_shader_.set_int("uShadowMap", 0);
        phong_vertex_shader_.set_vec3("uViewPos", eye_pos.x(), eye_pos.y(), eye_pos.z());
        phong_vertex_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());

        // In the collision view the bodies go translucent, so the wireframes show through them.
        {
            constexpr float COLLISION_ALPHA = 0.3f;
            const bool collision_mode = toggles_.collision && collision_ != nullptr;

            // Floor first: translucent bodies below are drawn without depth
            // writes, so anything opaque drawn after them would paint over them.
            if (toggles_.grid && floor_reflect_ > 0.0f && (!collision_mode || !collision_rods_.empty()))
            {
                // Planar reflection: every body mirrored through z = 0 (all geometry is in world coordinates, so
                // mirroring the view-projection is enough; no face culling), drawn before the floor, which is then
                // blended over it with opacity 1 - floor_reflect_. Shading and shadows are those of the originals.
                Matrix4f mirror = Matrix4f::Identity(); mirror(2, 2) = -1.0f;
                const Matrix4f VPm = VP * mirror;
                // Mirror only what is above the floor: a body reaching below z = 0 (a post sunk into the ground)
                // would otherwise have that part mirrored up onto its own faces -- coplanar copies that z-fight.
                glEnable(GL_CLIP_DISTANCE0);
                phong_vertex_shader_.use();
                phong_vertex_shader_.set_mat4("uMVP", VPm.data());
                phong_vertex_shader_.set_float("uAlpha", 1.0f);
                for (const TubeMesh& m : rod_meshes_) m.draw();
                for (const TubeMesh& m : gap_meshes_) m.draw();
                for (const TubeMesh& m : hub_meshes_) m.draw();
                phong_shader_.use();
                phong_shader_.set_mat4("uMVP", VPm.data());
                phong_shader_.set_mat4("uLightVP", light_VP.data());
                phong_shader_.set_int("uShadowMap", 0);
                phong_shader_.set_vec3("uViewPos", eye_pos.x(), eye_pos.y(), -eye_pos.z());
                phong_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());
                phong_shader_.set_float("uAlpha", 1.0f);
                for (const TriMesh& m : mesh_instances_) { phong_shader_.set_vec3("uColor", m.color()[0], m.color()[1], m.color()[2]); m.draw(); }
                glDisable(GL_CLIP_DISTANCE0);
                phong_vertex_shader_.use();
                phong_vertex_shader_.set_mat4("uMVP", VP.data());
            }
            if (toggles_.grid)
            {
                draw_floor_and_shadows(VP);
                phong_vertex_shader_.use();
            }

            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            // Translucent bodies are drawn without depth writes, after every opaque one (two passes), so an opaque body
            // behind a translucent one shows through it. A body goes to the collision alpha in collision mode only when
            // its rod is selected (set_collision_rods; empty = all).
            vector<int> mesh_rod(rod_meshes_.size(), -1);
            for (int i = 0; i < static_cast<int>(rod_mesh_index_.size()); ++i)
                if (rod_mesh_index_[static_cast<size_t>(i)] >= 0) mesh_rod[static_cast<size_t>(rod_mesh_index_[static_cast<size_t>(i)])] = i;
            const auto xray = [&](int rod) { return collision_mode && (collision_rods_.empty() || collision_rod_selected(rod)); };
            phong_shader_.use();
            phong_shader_.set_mat4("uMVP", VP.data());
            phong_shader_.set_mat4("uLightVP", light_VP.data());
            phong_shader_.set_int("uShadowMap", 0);
            phong_shader_.set_vec3("uViewPos", eye_pos.x(), eye_pos.y(), eye_pos.z());
            phong_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());
            for (int pass = 0; pass < 2; ++pass)
            {
                const bool translucent_pass = (pass == 1);
                if (translucent_pass) glDepthMask(GL_FALSE);
                phong_vertex_shader_.use();
                for (size_t k = 0; k < rod_meshes_.size(); ++k)
                {
                    const TubeMesh& m = rod_meshes_[k];
                    const float alpha = xray(mesh_rod[k]) ? std::min(m.alpha(), COLLISION_ALPHA) : m.alpha();
                    if ((alpha < 1.0f) != translucent_pass) continue;
                    phong_vertex_shader_.set_float("uAlpha", alpha);
                    if (!translucent_pass) { m.draw(); continue; }
                    glEnable(GL_CULL_FACE);                       // translucent: far wall, then near wall (faces wind outward)
                    glCullFace(GL_FRONT); m.draw();
                    glCullFace(GL_BACK); m.draw();
                    glDisable(GL_CULL_FACE);
                }
                for (size_t g = 0; g < gap_meshes_.size(); ++g)
                {
                    const float alpha = xray(rigid_bodies_[g].after_rod) ? COLLISION_ALPHA : 1.0f;
                    if ((alpha < 1.0f) != translucent_pass) continue;
                    phong_vertex_shader_.set_float("uAlpha", alpha);
                    gap_meshes_[g].draw();
                }
                for (size_t h = 0; h < hub_meshes_.size(); ++h)
                {
                    const float alpha = xray(rigid_hubs_[h].rod) ? COLLISION_ALPHA : 1.0f;
                    if ((alpha < 1.0f) != translucent_pass) continue;
                    phong_vertex_shader_.set_float("uAlpha", alpha);
                    hub_meshes_[h].draw();
                }
                phong_shader_.use();
                for (size_t k = 0; k < mesh_instances_.size(); ++k)
                {
                    const TriMesh& m = mesh_instances_[k];
                    const float alpha = xray(visual_mesh_instances_[k].rod) ? COLLISION_ALPHA : 1.0f;
                    if ((alpha < 1.0f) != translucent_pass) continue;
                    phong_shader_.set_float("uAlpha", alpha);
                    phong_shader_.set_vec3("uColor", m.color()[0], m.color()[1], m.color()[2]);
                    m.draw();
                }
                if (translucent_pass) glDepthMask(GL_TRUE);
            }
            glDisable(GL_BLEND);
        }

        if (toggles_.world_axes) {
        line_shader_.use();
        line_shader_.set_mat4("uMVP", VP.data());
        glLineWidth(ARROW_LINE_WIDTH);
        line_shader_.set_vec3("uColor", 0.85f, 0.2f, 0.2f);
        axis_x_.draw();
        line_shader_.set_vec3("uColor", 0.2f, 0.85f, 0.2f);
        axis_y_.draw();
        line_shader_.set_vec3("uColor", 0.2f, 0.2f, 0.85f);
        axis_z_.draw();
        glLineWidth(DEFAULT_LINE_WIDTH);

        phong_shader_.use();
        phong_shader_.set_mat4("uMVP", VP.data());
        phong_shader_.set_vec3("uViewPos", eye_pos.x(), eye_pos.y(), eye_pos.z());
        phong_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());
        phong_shader_.set_float("uAlpha", 1.0f);
        phong_shader_.set_vec3("uColor", 0.85f, 0.2f, 0.2f);
        axis_cone_X_.draw();
        phong_shader_.set_vec3("uColor", 0.2f, 0.85f, 0.2f);
        axis_cone_Y_.draw();
        phong_shader_.set_vec3("uColor", 0.2f, 0.2f, 0.85f);
        axis_cone_Z_.draw();
        } // world_axes

        line_shader_.use();
        line_shader_.set_mat4("uMVP", VP.data());
        if (toggles_.cables)
        {
            line_shader_.set_vec3("uColor", 0.05f, 0.05f, 0.05f);
            glLineWidth(cable_line_width_);
            for (const LineMesh& c : cable_meshes_) c.draw();
            // Straight cables: red in tension, black when slack (set_live_cable_forces).
            for (size_t a = 0; a < straight_cable_meshes_.size(); ++a)
            {
                const bool taut = live_cable_forces_ != nullptr && a < live_cable_forces_->size()
                                  && (*live_cable_forces_)[a] < -1e-6;
                if (taut) line_shader_.set_vec3("uColor", 0.85f, 0.08f, 0.08f);
                straight_cable_meshes_[a].draw();
                if (taut) line_shader_.set_vec3("uColor", 0.05f, 0.05f, 0.05f);
            }
            glLineWidth(DEFAULT_LINE_WIDTH);
        }
        if (stripe_on_)
        {
            line_shader_.set_vec3("uColor", 0.05f, 0.05f, 0.05f);
            glLineWidth(cable_line_width_);
            for (const LineMesh& m : stripe_meshes_) m.draw();
            glLineWidth(DEFAULT_LINE_WIDTH);
        }

        // Outline of the soft link opened in the panel.
        if (highlighted_rod_ >= 0 && glfwGetTime() < highlight_until_sec_)
        {
            const int mesh_idx = rod_mesh_index_[static_cast<size_t>(highlighted_rod_)];
            if (mesh_idx >= 0)
            {
                line_shader_.use();
                line_shader_.set_mat4("uMVP", VP.data());
                line_shader_.set_vec3("uColor", 0.91f, 0.64f, 0.24f); // accent
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
                rod_meshes_[static_cast<size_t>(mesh_idx)].draw();
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            }
        }
    }

    void Viewer::draw_floor_and_shadows(const Matrix4f& VP)
    {
        phong_vertex_shader_.use();
        phong_vertex_shader_.set_mat4("uMVP", VP.data());
        const bool reflect = floor_reflect_ > 0.0f; // the mirrored bodies are already drawn
        phong_vertex_shader_.set_float("uAlpha", reflect ? 1.0f - floor_reflect_ : 1.0f);
        if (reflect) { glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); }
        glBindVertexArray(floor_vao_);
        glDrawArrays(GL_TRIANGLES, 0, n_floor_verts_);
        glBindVertexArray(0);
        if (reflect) glDisable(GL_BLEND);
        phong_vertex_shader_.set_float("uAlpha", 1.0f);
    }

    void Viewer::draw_overlays(const Matrix4f& VP, int /*fbw*/, int /*fbh*/)
    {
        if (picked_geometry_ >= 0 && glfwGetTime() > pick_until_sec_) picked_geometry_ = -1;

        line_shader_.use();
        line_shader_.set_mat4("uMVP", VP.data());
        glLineWidth(ARROW_LINE_WIDTH);

        if (toggles_.gravity)
        {
            line_shader_.set_vec3("uColor", 0.60f, 0.35f, 0.75f);
            gravity_arrow_.draw();
        }

        if (toggles_.frames)
        {
            line_shader_.set_vec3("uColor", 0.85f, 0.2f, 0.2f); triad_x_.draw();
            line_shader_.set_vec3("uColor", 0.2f, 0.85f, 0.2f); triad_y_.draw();
            line_shader_.set_vec3("uColor", 0.2f, 0.2f, 0.85f); triad_z_.draw();
        }
        glLineWidth(DEFAULT_LINE_WIDTH);

        if (has_markers_) // same colors as the local-frame triads, but always drawn
        {
            line_shader_.set_vec3("uColor", 0.85f, 0.2f, 0.2f); marker_x_.draw();
            line_shader_.set_vec3("uColor", 0.2f, 0.85f, 0.2f); marker_y_.draw();
            line_shader_.set_vec3("uColor", 0.2f, 0.2f, 0.85f); marker_z_.draw();
        }

        if (toggles_.joint_symbols)
            for (size_t s = 0; s < joint_glyph_slots_.size(); ++s)
            {
                const Vector3f c = axis_color(joint_glyph_slots_[s].axis_index);
                line_shader_.set_vec3("uColor", c.x(), c.y(), c.z());
                joint_glyph_meshes_[s].draw();
            }

        // Arrow heads.
        if (toggles_.gravity || toggles_.frames)
        {
            phong_shader_.use();
            phong_shader_.set_mat4("uMVP", VP.data());
            phong_shader_.set_vec3("uViewPos", 0.0f, 0.0f, 0.0f);
            phong_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());
            phong_shader_.set_float("uAlpha", 1.0f);

            if (toggles_.gravity)
            {
                phong_shader_.set_vec3("uColor", 0.60f, 0.35f, 0.75f);
                gravity_arrow_cone_.draw();
            }
            if (toggles_.frames)
            {
                phong_shader_.set_vec3("uColor", 0.85f, 0.2f, 0.2f);
                for (const ConeMesh& c : triad_cones_X_) c.draw();
                phong_shader_.set_vec3("uColor", 0.2f, 0.85f, 0.2f);
                for (const ConeMesh& c : triad_cones_Y_) c.draw();
                phong_shader_.set_vec3("uColor", 0.2f, 0.2f, 0.85f);
                for (const ConeMesh& c : triad_cones_Z_) c.draw();
            }

            line_shader_.use();
            line_shader_.set_mat4("uMVP", VP.data());
        }

        if (collision_ != nullptr)
        {
            if (toggles_.collision)
                for (size_t p = 0; p < collision_wire_meshes_.size(); ++p)
                {
                    if (!geometry_selected(p)) continue;
                    const bool picked = (static_cast<int>(p) == picked_geometry_);
                    line_shader_.set_vec3("uColor", picked ? 0.95f : 0.91f, picked ? 0.75f : 0.64f, picked ? 0.2f : 0.24f);
                    collision_wire_meshes_[p].draw();
                }

            if (toggles_.broadphase)
            {
                line_shader_.set_vec3("uColor", 0.91f, 0.64f, 0.24f);
                for (const LineMesh& m : collision_aabb_meshes_) m.draw();
                for (size_t k = 0; k < pair_connector_meshes_.size(); ++k)
                {
                    const bool active = std::any_of(col_data_->broadphase_active_pairs.begin(), col_data_->broadphase_active_pairs.end(),
                        [&](const ContactPair& pr) { return pr.A == collision_->pairs[k].A && pr.B == collision_->pairs[k].B; });
                    line_shader_.set_vec3("uColor", active ? 0.35f : 0.88f, active ? 0.65f : 0.35f, active ? 0.31f : 0.35f);
                    pair_connector_meshes_[k].draw();
                }
            }
        }

        if (toggles_.contacts && (collision_ != nullptr || traj_contact_forces_ != nullptr || live_contacts_ != nullptr)) draw_contacts_overlay(VP);
    }

    void Viewer::draw_contacts_overlay(const Matrix4f& VP)
    {
        const double NORMAL_TICK = 0.07 * contact_arrow_scale_;
        // Arrow lengths: normal and friction forces relative to their own reference, capped, all
        // scaled by contact_arrow_scale_.
        const double REF_LEN_N = 0.30 * contact_arrow_scale_, REF_LEN_T = 0.24 * contact_arrow_scale_,
                     CAP_LEN = 0.80 * contact_arrow_scale_, head_cap = 0.5 * contact_arrow_scale_;
        size_t used = 0;

        // Resolved contacts to draw: the trajectory log's current frame, else
        // the live step's list (set_live_contacts).
        const vector<ContactForceSample>* resolved = nullptr;
        if (has_trajectory_ && traj_contact_forces_ != nullptr)
        {
            if (current_traj_idx_ >= 0 && current_traj_idx_ < static_cast<int>(traj_contact_forces_->size()))
                resolved = &(*traj_contact_forces_)[static_cast<size_t>(current_traj_idx_)];
        }
        else if (live_contacts_ != nullptr)
        {
            resolved = live_contacts_;
            // No whole-run log to take a percentile of: a slowly decaying
            // running maximum per force family.
            double fn_max = 0.0, ft_max = 0.0;
            for (const ContactForceSample& c : *resolved)
            {
                const double fn = c.force.dot(c.normal);
                fn_max = std::max(fn_max, std::abs(fn));
                ft_max = std::max(ft_max, (c.force - fn * c.normal).norm());
            }
            fn_ref_ = std::max({1e-9, 0.995 * fn_ref_, fn_max});
            ft_ref_ = std::max({1e-9, 0.995 * ft_ref_, ft_max});
        }
        const double s_N = REF_LEN_N / fn_ref_, s_T = REF_LEN_T / ft_ref_;

        if (resolved != nullptr)
        {
            const auto& frame = *resolved;
            ensure_contact_glyph_capacity(frame.size());
            // A contact without force gets no arrow (a zero-length one).
            constexpr double FORCE_EPS = 1.0e-4; // [N]
            for (const ContactForceSample& c : frame)
            {
                // Normal and tangential parts.
                const Vector3d fn = c.force.dot(c.normal) * c.normal;
                const Vector3d ft = c.force - fn;
                const bool has_normal = fn.norm() > FORCE_EPS;
                const bool has_friction = ft.norm() > FORCE_EPS;

                const Vector3d n_tip = has_normal ? Vector3d(c.point + NORMAL_TICK * c.normal) : c.point;
                contact_normal_meshes_[used].update(build_arrow_points(c.point, n_tip, head_cap));
                {
                    const ArrowHead h = has_normal ? arrow_head(c.point, n_tip, head_cap) : ArrowHead{c.point, Vector3d::UnitX(), 0.0, 0.0};
                    contact_normal_cones_[used].update(h.apex, h.dir, h.length, h.radius);
                }

                const double fn_len = has_normal ? std::min(CAP_LEN, s_N * fn.norm()) : 0.0;
                const double ft_len = has_friction ? std::min(CAP_LEN, s_T * ft.norm()) : 0.0;
                const Vector3d fn_dir = has_normal ? fn.normalized() : Vector3d::Zero();
                const Vector3d ft_dir = has_friction ? ft.normalized() : Vector3d::Zero();
                const Vector3d fn_tip = c.point + fn_len * fn_dir, ft_tip = c.point + ft_len * ft_dir;
                contact_force_meshes_[used].update(build_arrow_points(c.point, fn_tip, head_cap));
                contact_friction_meshes_[used].update(build_arrow_points(c.point, ft_tip, head_cap));
                {
                    const ArrowHead hf = has_normal ? arrow_head(c.point, fn_tip, head_cap) : ArrowHead{c.point, Vector3d::UnitX(), 0.0, 0.0};
                    contact_force_cones_[used].update(hf.apex, hf.dir, hf.length, hf.radius);
                    const ArrowHead ht = has_friction ? arrow_head(c.point, ft_tip, head_cap) : ArrowHead{c.point, Vector3d::UnitX(), 0.0, 0.0};
                    contact_friction_cones_[used].update(ht.apex, ht.dir, ht.length, ht.radius);
                }
                ++used;
            }
        }
        else if (col_data_.has_value() && !(has_trajectory_ && traj_contact_forces_ != nullptr))
        {
            for (size_t k = 0; k < col_data_->broadphase_active_pairs.size(); ++k)
            {
                // contacts[] follows broadphase_active_pairs.
                const ContactResult& res = col_data_->contacts[k];
                if (!res.in_contact) continue;
                ensure_contact_glyph_capacity(used + 1);
                const int a = col_data_->broadphase_active_pairs[k].A;
                const Vector4d w = col_data_->world_g[static_cast<size_t>(a)] * Vector4d(res.witness.x(), res.witness.y(), res.witness.z(), 1.0);
                const Vector4d n = col_data_->world_g[static_cast<size_t>(a)] * Vector4d(res.normal.x(), res.normal.y(), res.normal.z(), 0.0);
                const Vector3d p(w.x(), w.y(), w.z());
                const Vector3d n_tip = p + NORMAL_TICK * Vector3d(n.x(), n.y(), n.z());
                contact_normal_meshes_[used].update(build_arrow_points(p, n_tip));
                const ArrowHead h = arrow_head(p, n_tip);
                contact_normal_cones_[used].update(h.apex, h.dir, h.length, h.radius);
                contact_force_meshes_[used].update(build_arrow_points(p, p));
                contact_friction_meshes_[used].update(build_arrow_points(p, p));
                contact_force_cones_[used].update(p, Vector3d::UnitX(), 0.0, 0.0);
                contact_friction_cones_[used].update(p, Vector3d::UnitX(), 0.0, 0.0);
                ++used;
            }
        }

        glLineWidth(ARROW_LINE_WIDTH);
        line_shader_.set_vec3("uColor", 0.31f, 0.55f, 0.65f);
        for (size_t k = 0; k < used; ++k) contact_normal_meshes_[k].draw();
        line_shader_.set_vec3("uColor", PALETTE[0][0], PALETTE[0][1], PALETTE[0][2]); // normal force, blue
        for (size_t k = 0; k < used; ++k) contact_force_meshes_[k].draw();
        line_shader_.set_vec3("uColor", PALETTE[1][0], PALETTE[1][1], PALETTE[1][2]); // friction force, orange
        for (size_t k = 0; k < used; ++k) contact_friction_meshes_[k].draw();
        glLineWidth(DEFAULT_LINE_WIDTH);

        phong_shader_.use();
        phong_shader_.set_mat4("uMVP", VP.data());
        phong_shader_.set_vec3("uViewPos", 0.0f, 0.0f, 0.0f);
        phong_shader_.set_vec3("uLightDir", light_dir_.x(), light_dir_.y(), light_dir_.z());
        phong_shader_.set_float("uAlpha", 1.0f);
        phong_shader_.set_vec3("uColor", 0.31f, 0.55f, 0.65f);
        for (size_t k = 0; k < used; ++k) contact_normal_cones_[k].draw();
        phong_shader_.set_vec3("uColor", PALETTE[0][0], PALETTE[0][1], PALETTE[0][2]);
        for (size_t k = 0; k < used; ++k) contact_force_cones_[k].draw();
        phong_shader_.set_vec3("uColor", PALETTE[1][0], PALETTE[1][1], PALETTE[1][2]);
        for (size_t k = 0; k < used; ++k) contact_friction_cones_[k].draw();
        line_shader_.use();
        line_shader_.set_mat4("uMVP", VP.data());
    }
}
