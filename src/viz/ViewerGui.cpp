// Viewer's imgui interface:
//   left panel:  the host app's sections (set_gui_callback), Playback (with a trajectory), Rendering;
//   right panel: the host app's control section (set_control_callback), Coordinates;
//   overlays on the 3D view: info (bottom-left) and help (top-left).
// Tab / Shift+Tab hide the left / right panel, F1 help, F2 info.

#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerInternal.hpp"
#include "sorosimpp/viz/GuiWidgets.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h> // DockBuilder* -- programmatic first-launch dock layout, see drawGui()

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace viewer_detail;

    namespace
    {
        constexpr const char* LEFT_PANEL = "Simulation";
        constexpr const char* RIGHT_PANEL = "Model";

        constexpr StrainComponent STRAIN_OPTIONS[] = {
            StrainComponent::None, StrainComponent::EpsXX, StrainComponent::GammaXY, StrainComponent::GammaXZ,
            StrainComponent::Xi1, StrainComponent::Xi2, StrainComponent::Xi3,
            StrainComponent::Xi4, StrainComponent::Xi5, StrainComponent::Xi6,
        };

        ImU32 to_ImU32(const std::array<float, 3>& c)
        {
            return IM_COL32(static_cast<int>(c[0] * 255), static_cast<int>(c[1] * 255), static_cast<int>(c[2] * 255), 255);
        }

        // Translucent text box pinned to a corner of the 3D view. pivot (0,0) = top-left, (0,1) = bottom-left.
        void draw_overlay(const char* id, const std::string& text, const ImVec2& pos, const ImVec2& pivot)
        {
            constexpr ImGuiWindowFlags FLAGS =
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoInputs;
            ImGui::SetNextWindowPos(pos, ImGuiCond_Always, pivot);
            ImGui::SetNextWindowBgAlpha(0.55f);
            if (ImGui::Begin(id, nullptr, FLAGS))
                ImGui::TextUnformatted(text.c_str());
            ImGui::End();
        }
    }

    void Viewer::apply_theme(bool dark)
    {
        ImGuiStyle& style = ImGui::GetStyle();
        if (dark) ImGui::StyleColorsDark(); else ImGui::StyleColorsLight();

        // The stock themes are blue-tinted: every color becomes its grey of equal luminance, then
        // the ones that carry meaning are set.
        for (int i = 0; i < ImGuiCol_COUNT; ++i)
        {
            ImVec4& c = style.Colors[i];
            const float g = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
            c.x = c.y = c.z = g;
        }
        const auto grey = [](float v) { return ImVec4(v, v, v, 1.0f); };
        ImVec4* col = style.Colors;
        if (dark)
        {
            col[ImGuiCol_WindowBg]         = grey(0.13f);
            col[ImGuiCol_PopupBg]          = grey(0.16f);
            col[ImGuiCol_TitleBg]          = grey(0.10f);
            col[ImGuiCol_TitleBgActive]    = grey(0.10f);
            col[ImGuiCol_FrameBg]          = grey(0.21f);
            col[ImGuiCol_FrameBgHovered]   = grey(0.26f);
            col[ImGuiCol_FrameBgActive]    = grey(0.30f);
            col[ImGuiCol_Button]           = grey(0.25f);
            col[ImGuiCol_ButtonHovered]    = grey(0.32f);
            col[ImGuiCol_ButtonActive]     = grey(0.38f);
            col[ImGuiCol_Header]           = grey(0.19f);
            col[ImGuiCol_HeaderHovered]    = grey(0.25f);
            col[ImGuiCol_HeaderActive]     = grey(0.28f);
            col[ImGuiCol_SliderGrab]       = grey(0.55f);
            col[ImGuiCol_SliderGrabActive] = grey(0.75f);
            col[ImGuiCol_CheckMark]        = grey(0.88f);
            col[ImGuiCol_Text]             = grey(0.90f);
            col[ImGuiCol_TextDisabled]     = grey(0.50f);
            col[ImGuiCol_Border]           = grey(0.24f);
            col[ImGuiCol_Separator]        = grey(0.26f);
        }
        else
        {
            col[ImGuiCol_WindowBg]         = grey(0.95f);
            col[ImGuiCol_FrameBg]          = grey(0.87f);
            col[ImGuiCol_FrameBgHovered]   = grey(0.82f);
            col[ImGuiCol_FrameBgActive]    = grey(0.78f);
            col[ImGuiCol_Button]           = grey(0.84f);
            col[ImGuiCol_ButtonHovered]    = grey(0.78f);
            col[ImGuiCol_ButtonActive]     = grey(0.72f);
            col[ImGuiCol_Header]           = grey(0.88f);
            col[ImGuiCol_HeaderHovered]    = grey(0.82f);
            col[ImGuiCol_HeaderActive]     = grey(0.78f);
            col[ImGuiCol_SliderGrab]       = grey(0.50f);
            col[ImGuiCol_SliderGrabActive] = grey(0.35f);
            col[ImGuiCol_CheckMark]        = grey(0.20f);
        }

        style.WindowRounding = 0.0f;
        style.FrameRounding = 3.0f;
        style.GrabRounding = 3.0f;
        style.TabRounding = 3.0f;
        style.PopupRounding = 3.0f;
        style.WindowBorderSize = 0.0f;
        style.FrameBorderSize = 0.0f;
        style.WindowPadding = ImVec2(10.0f, 10.0f);
        style.FramePadding = ImVec2(8.0f, 4.0f);
        style.ItemSpacing = ImVec2(8.0f, 6.0f);
        style.ScrollbarSize = 12.0f;
    }

    void Viewer::draw_gui()
    {
        const ImGuiIO& io = ImGui::GetIO();
        if (!io.WantTextInput)
        {
            if (ImGui::IsKeyPressed(ImGuiKey_Tab, false))
            {
                if (io.KeyShift) show_right_panel_ = !show_right_panel_;
                else show_left_panel_ = !show_left_panel_;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) show_help_ = !show_help_;
            if (ImGui::IsKeyPressed(ImGuiKey_F2, false)) show_info_ = !show_info_;
        }

        // A full-window dock space whose central node lets the 3D view show through; the panels are
        // docked to its sides.
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::SetNextWindowViewport(vp->ID);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        constexpr ImGuiWindowFlags HOST_FLAGS =
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
            ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoDocking;
        ImGui::Begin("##DockHost", nullptr, HOST_FLAGS);
        ImGui::PopStyleVar(3);

        const ImGuiID dockspace_id = ImGui::GetID("##MainDockspace");
        if (!dock_layout_built_)
        {
            // Built at every start: no layout is saved.
            dock_layout_built_ = true;
            ImGui::DockBuilderRemoveNode(dockspace_id);
            ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodePos(dockspace_id, vp->WorkPos);
            ImGui::DockBuilderSetNodeSize(dockspace_id, vp->WorkSize);
            ImGuiID left_id = 0, right_id = 0, rest_id = 0, center_id = 0;
            ImGui::DockBuilderSplitNode(dockspace_id, ImGuiDir_Left, 0.21f, &left_id, &rest_id);
            ImGui::DockBuilderSplitNode(rest_id, ImGuiDir_Right, 0.26f, &right_id, &center_id);
            ImGui::DockBuilderDockWindow(LEFT_PANEL, left_id);
            ImGui::DockBuilderDockWindow(RIGHT_PANEL, right_id);
            ImGui::DockBuilderFinish(dockspace_id);
        }
        ImGui::DockSpace(dockspace_id, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_PassthruCentralNode);
        // The 3D view's rectangle, for the overlays below.
        ImVec2 view_pos = vp->WorkPos, view_size = vp->WorkSize;
        if (const ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode(dockspace_id))
        {
            view_pos = central->Pos;
            view_size = central->Size;
        }
        ImGui::End();

        // ================================================= left panel ===
        if (show_left_panel_)
        {
            ImGui::Begin(LEFT_PANEL);

            if (gui_callback_) gui_callback_();

            // -------------------------------------------------- playback ---
            if (has_trajectory_ && ImGui::CollapsingHeader("Playback", ImGuiTreeNodeFlags_DefaultOpen))
            {
                if (ImGui::Button(playing_ ? "Pause" : "Play"))
                {
                    if (playing_)
                    {
                        playing_ = false;
                    }
                    else
                    {
                        playing_ = true;
                        const int idx = std::max(0, current_traj_idx_);
                        const double t_end = traj_t_(traj_t_.size() - 1);
                        // Restart from 0 if pressing Play again right at the end.
                        play_start_sim_sec_ = (traj_t_(idx) >= t_end) ? 0.0 : traj_t_(idx);
                        play_start_wall_sec_ = glfwGetTime();
                    }
                }
                int idx = std::max(0, current_traj_idx_);
                const int max_idx = static_cast<int>(traj_t_.size()) - 1;
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::SliderInt("##scrub", &idx, 0, max_idx, "frame %d"))
                {
                    playing_ = false;
                    set_trajectory_frame(idx);
                }
                ImGui::Text("t = %.2fs / %.2fs", traj_t_(idx), traj_t_(max_idx));
            }

            // ------------------------------------------------- rendering ---
            if (ImGui::CollapsingHeader("Rendering", gui_callback_ ? 0 : ImGuiTreeNodeFlags_DefaultOpen))
            {
                ImGui::Checkbox("ground floor", &toggles_.grid);
                if (toggles_.grid)
                {
                    static constexpr std::array<float, 3> GREY_A{0.40f, 0.41f, 0.43f}, GREY_B{0.56f, 0.57f, 0.59f};
                    static constexpr std::array<float, 3> BLUE_A{0.16f, 0.25f, 0.36f}, BLUE_B{0.36f, 0.42f, 0.50f};
                    int tiles = floor_color_A_ == BLUE_A ? 1 : 0;
                    ImGui::SetNextItemWidth(80.0f);
                    if (ImGui::Combo("tiles", &tiles, "grey\0blue\0"))
                        tiles == 1 ? set_floor_colors(BLUE_A, BLUE_B) : set_floor_colors(GREY_A, GREY_B);
                    ImGui::SetNextItemWidth(80.0f);
                    ImGui::SliderFloat("reflection", &floor_reflect_, 0.0f, 0.95f, "%.2f");
                }
                ImGui::Checkbox("world axes", &toggles_.world_axes);
                ImGui::Checkbox("local frames (base/tip)", &toggles_.frames);
                ImGui::Checkbox("joint dof symbols", &toggles_.joint_symbols);
                ImGui::Checkbox("cable paths", &toggles_.cables);
                ImGui::Checkbox("gravity vector", &toggles_.gravity);

                // Contact and collision options only for a model that has them.
                if (collision_ != nullptr || traj_contact_forces_ != nullptr || live_contacts_ != nullptr)
                    ImGui::Checkbox("contact forces", &toggles_.contacts);
                if (collision_ != nullptr)
                {
                    if (ImGui::Checkbox("collision geometry", &toggles_.collision) && !toggles_.collision) picked_geometry_ = -1;
                    ImGui::Checkbox("AABBs + broadphase", &toggles_.broadphase);
                    if (toggles_.broadphase)
                    {
                        ImGui::SetNextItemWidth(80.0f);
                        ImGui::DragFloat("margin", &broadphase_margin_, 0.001f, 0.0f, 1.0f, "%.3f");
                        if (col_data_.has_value())
                            ImGui::Text("broadphase: %zu / %zu active", col_data_->broadphase_active_pairs.size(), collision_->pairs.size());
                    }
                    if (picked_geometry_ >= 0)
                        ImGui::Text("picked geometry: %d", picked_geometry_);
                }

                ImGui::SeparatorText("soft rod surface");
                if (!stripe_rods_.empty())
                {
                    ImGui::Checkbox("twist stripe", &stripe_on_);
                    if (stripe_on_)
                    {
                        float deg = static_cast<float>(stripe_phase_ * 180.0 / M_PI);
                        ImGui::SetNextItemWidth(80.0f);
                        if (ImGui::SliderFloat("stripe angle", &deg, 0.0f, 360.0f, "%.0f deg"))
                            stripe_phase_ = deg * M_PI / 180.0;
                    }
                }
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::BeginCombo("##strain", strain_component_label(strain_component_)))
                {
                    for (StrainComponent opt : STRAIN_OPTIONS)
                    {
                        const bool selected = (opt == strain_component_);
                        if (ImGui::Selectable(strain_component_label(opt), selected))
                        {
                            strain_component_ = opt;
                            if (opt == StrainComponent::None) reset_strain_colors();
                            else
                            {
                                default_strain_range(opt, strain_min_, strain_max_);
                                refresh_strain_colors();
                            }
                        }
                        if (selected) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                if (strain_component_ != StrainComponent::None)
                {
                    const ImVec2 p = ImGui::GetCursorScreenPos();
                    const float w = ImGui::GetContentRegionAvail().x, h = 12.0f;
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    constexpr int STOPS = 24;
                    for (int i = 0; i < STOPS; ++i)
                    {
                        const float t0 = static_cast<float>(i) / STOPS, t1 = static_cast<float>(i + 1) / STOPS;
                        const ImU32 c0 = to_ImU32(jet_color(t0)), c1 = to_ImU32(jet_color(t1));
                        dl->AddRectFilledMultiColor(ImVec2(p.x + w * t0, p.y), ImVec2(p.x + w * t1, p.y + h), c0, c1, c1, c0);
                    }
                    ImGui::Dummy(ImVec2(w, h));

                    bool range_changed = false;
                    ImGui::SetNextItemWidth((w - 8.0f) * 0.5f);
                    if (ImGui::InputDouble("##strain_min", &strain_min_, 0.0, 0.0, "%.3g")) range_changed = true;
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth((w - 8.0f) * 0.5f);
                    if (ImGui::InputDouble("##strain_max", &strain_max_, 0.0, 0.0, "%.3g")) range_changed = true;
                    if (range_changed) refresh_strain_colors();
                }

                ImGui::SeparatorText("window");
                bool light_theme = !dark_theme_;
                if (ImGui::Checkbox("light theme", &light_theme))
                {
                    dark_theme_ = !light_theme;
                    apply_theme(dark_theme_);
                }
                if (ImGui::Button(is_recording() ? "Stop recording" : "Record video (R)"))
                {
                    if (is_recording()) stop_recording();
                    else start_recording("recording_" + timestamp());
                }
            }

            ImGui::End();
        }

        // ================================================ right panel ===
        if (show_right_panel_)
        {
            ImGui::Begin(RIGHT_PANEL);
            if (control_callback_) control_callback_();
            if (ImGui::CollapsingHeader("Coordinates", ImGuiTreeNodeFlags_DefaultOpen)) draw_coordinates();
            ImGui::End();
        }

        // =================================================== overlays ===
        constexpr float PAD = 10.0f;
        if (show_info_ && !info_text_.empty())
            draw_overlay("##info", info_text_, ImVec2(view_pos.x + PAD, view_pos.y + view_size.y - PAD), ImVec2(0.0f, 1.0f));
        if (show_help_)
        {
            std::string help = help_text_;
            if (!help.empty()) help += "\n";
            help += "Tab, Shift+Tab: hide left, right panel\n"
                    "F1, F2: help, info\n"
                    "R: record video\n"
                    "Left drag: orbit\n"
                    "Ctrl + left drag: pull a body\n"
                    "Right drag: pan\n"
                    "Scroll: zoom";
            draw_overlay("##help", help, ImVec2(view_pos.x + PAD, view_pos.y + PAD), ImVec2(0.0f, 0.0f));
        }

        draw_pull();
        if (popup_callback_) popup_callback_();
    }

    void Viewer::draw_coordinates()
    {
        bool edited = false;
        if (S_->dof() == 0)
        {
            ImGui::TextDisabled("no coordinates");
            return;
        }
        if (ImGui::Button("Set all to zero", ImVec2(-1.0f, 0.0f)))
        {
            current_q_.setZero(S_->dof());
            edited = true;
        }

        // A slider per coordinate. Range: the one given (joint limits), else the default one.
        const auto slider = [&](const char* label, int q, double default_range)
        {
            double lo = -default_range, hi = default_range;
            if (q < coordinate_lower_.size() && coordinate_lower_(q) < coordinate_upper_(q))
            {
                lo = coordinate_lower_(q);
                hi = coordinate_upper_(q);
            }
            edited |= labelled_slider(label, &current_q_(q), lo, hi);
        };

        for (int r = 0; r < S_->num_rods(); ++r)
        {
            const Linkage::RodNode& node = S_->rods[static_cast<size_t>(r)];
            if (node.n_dof == 0) continue;
            string name = static_cast<size_t>(r) < rod_names_.size() ? rod_names_[static_cast<size_t>(r)] : string();
            if (name.empty()) name = (node.rod.is_rigid_joint ? "joint " : "soft link ") + to_string(r);
            ImGui::PushID(r);
            if (node.rod.is_rigid_joint)
            {
                const vector<string> labels = categorize_rigid_dof(node.rod);
                const auto range = [&](const string& l) { return l.rfind("rotation", 0) == 0 ? M_PI : 1.0; }; // rad, m
                if (labels.size() == 1)
                    slider(name.c_str(), node.q_start, range(labels[0]));
                else if (ImGui::TreeNode(name.c_str()))
                {
                    for (size_t i = 0; i < labels.size(); ++i)
                        slider(labels[i].c_str(), node.q_start + static_cast<int>(i), range(labels[i]));
                    ImGui::TreePop();
                }
            }
            else
            {
                const bool open = ImGui::TreeNode(name.c_str());
                if (ImGui::IsItemClicked())
                {
                    highlighted_rod_ = r;
                    highlight_until_sec_ = glfwGetTime() + 1.0;
                }
                if (open)
                {
                    const double turn = 2.0 * M_PI / std::max(1e-6, node.rod.length()); // one turn over the length [rad/m]
                    for (const DofComponent& comp : categorize_elastic_dof(node.rod))
                    {
                        if (!ImGui::TreeNode(comp.name.c_str())) continue;
                        const bool angular = comp.name == "torsion" || comp.name.rfind("bending", 0) == 0;
                        for (size_t m = 0; m < comp.mode_labels.size(); ++m)
                            slider(comp.mode_labels[m].c_str(), node.q_start + comp.local_start + static_cast<int>(m),
                                   angular ? turn : 0.5);
                        ImGui::TreePop();
                    }
                    ImGui::TreePop();
                }
            }
            ImGui::PopID();
        }

        if (edited)
        {
            playing_ = false; // an edit stops trajectory playback
            current_traj_idx_ = -1;
            q_edited_ = true;
            refresh_geometry();
        }
    }
}
