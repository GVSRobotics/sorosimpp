// The imgui sections of sorosimulate's window.

#include "App.hpp"

#include <algorithm>
#include <cstdio>

#include <imgui.h>

#include "sorosimpp/viz/GuiWidgets.hpp"

using namespace std;

namespace sorosimpp
{
    namespace
    {
        const ImVec4 RED(0.95f, 0.35f, 0.3f, 1.0f), GREEN(0.4f, 0.85f, 0.45f, 1.0f);

        // Run speeds, times real time; the last one is unthrottled.
        constexpr double SPEEDS[] = {0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, Pacer::MAX};
        constexpr int NUM_SPEEDS = static_cast<int>(std::size(SPEEDS));

        void speed_label(char* out, size_t n, double speed)
        {
            if (speed == Pacer::MAX) std::snprintf(out, n, "max");
            else std::snprintf(out, n, "%gx", speed);
        }

        // A combo with its label.
        bool choice(const char* label, int* value, const char* items)
        {
            ImGui::PushID(label);
            label_before(label);
            const bool changed = ImGui::Combo("##choice", value, items);
            ImGui::PopID();
            return changed;
        }

        // A number field with its unit in the label; kept at or above `lowest`.
        void number_field(const char* label, double& value, const char* format, double lowest, const char* help)
        {
            ImGui::PushID(label);
            label_before(label);
            ImGui::InputDouble("##value", &value, 0.0, 0.0, format);
            tooltip(help);
            ImGui::PopID();
            value = std::max(lowest, value);
        }
    }

    int App::speed_index() const
    {
        if (pacer_.speed == Pacer::MAX) return NUM_SPEEDS - 1;
        int best = 0;
        for (int i = 0; i + 1 < NUM_SPEEDS; ++i)
            if (std::abs(std::log(SPEEDS[i] / pacer_.speed)) < std::abs(std::log(SPEEDS[best] / pacer_.speed))) best = i;
        return best;
    }

    void App::set_speed_index(int i)
    {
        pacer_.speed = SPEEDS[std::clamp(i, 0, NUM_SPEEDS - 1)];
        pacer_.restart();
    }

    void App::draw_simulation_panel()
    {
        const ImGuiIO& io = ImGui::GetIO();
        if (!io.WantTextInput && !unattended_ && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId))
        {
            if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) run_ = !run_;
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow, true) && !run_) request_step_ = true;
            if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) request_reset_ = true;
            if (ImGui::IsKeyPressed(ImGuiKey_Minus, false)) set_speed_index(speed_index() - 1);
            if (ImGui::IsKeyPressed(ImGuiKey_Equal, false)) set_speed_index(speed_index() + 1);
        }

        if (!ImGui::CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen)) return;
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##scene", entries_[static_cast<size_t>(current_)].title.c_str(), ImGuiComboFlags_HeightLarge))
        {
            for (int i = 0; i < static_cast<int>(entries_.size()); ++i)
            {
                ImGui::PushID(i);
                if (ImGui::Selectable(entries_[static_cast<size_t>(i)].title.c_str(), i == current_) && i != current_) request_load_ = i;
                tooltip(entries_[static_cast<size_t>(i)].description.c_str());
                if (i == current_) ImGui::SetItemDefaultFocus();
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }

        const ImVec2 half(0.5f * (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x), 0.0f);
        if (ImGui::Button(run_ ? "Pause" : "Run", half)) run_ = !run_;
        ImGui::SameLine();
        ImGui::BeginDisabled(run_);
        if (ImGui::Button("Step", half)) request_step_ = true;
        ImGui::EndDisabled();
        if (ImGui::Button("Reset", half)) request_reset_ = true;
        tooltip("Start again from t = 0, the controller too");
        ImGui::SameLine();
        if (ImGui::Button("Screenshot", half)) request_shot_ = true;
        tooltip("Save the window as a PNG in recordings/");

        char label[32];
        speed_label(label, sizeof(label), pacer_.speed);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##speed", (std::string("Speed ") + label).c_str(), ImGuiComboFlags_HeightLarge))
        {
            for (int i = NUM_SPEEDS - 1; i >= 0; --i)
            {
                speed_label(label, sizeof(label), SPEEDS[i]);
                if (ImGui::Selectable(label, i == speed_index())) set_speed_index(i);
            }
            ImGui::EndCombo();
        }
        tooltip("Run speed, times real time; max: as fast as the computer allows");

        bool pulling = viewer_->pull_mode();
        if (ImGui::Checkbox("Pull bodies with the mouse", &pulling)) viewer_->set_pull_mode(pulling);
        tooltip("On: a left drag on a body pulls it with a spring, instead of turning the view.\nAlways: Ctrl + left drag");
        if (pulling)
        {
            ImGui::SetNextItemWidth(0.6f * ImGui::GetContentRegionAvail().x);
            ImGui::SliderFloat("pull strength", &pull_strength_, 0.1f, 20.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
        }

        if (!sim_->error.empty()) ImGui::TextColored(RED, "stopped: %s", sim_->error.c_str());
        if (!status_.empty()) ImGui::TextWrapped("%s", status_.c_str());
    }

    void App::draw_physics()
    {
        if (!ImGui::CollapsingHeader("Physics")) return;
        const bool rows = can_have_inequality_rows(*scene_->S, scene_->cm);
        if (rows)
        {
            ImexStepOptions& opt = sim_->opt;
            int formulation = opt.solver.method == ConstraintSolver::IcfLagged ? 0 : 1;
            if (choice("Formulation", &formulation, "Compliant\0NCP\0"))
                opt.solver.method = formulation == 0 ? ConstraintSolver::IcfLagged : ConstraintSolver::NcpAdmm;
            tooltip("Compliant: contact forces from a stiffness and damping law.\n"
                    "NCP: complementarity conditions, rigid or compliant.");
            ImGui::BeginDisabled();
            int solver = formulation;
            choice("Solver", &solver, "ICF\0ADMM\0");
            ImGui::EndDisabled();
            tooltip("The solver of the formulation: ICF (convex, lagged friction) or ADMM");
            if (formulation == 1)
            {
                ImGui::Checkbox("Rigid contact", &opt.solver.ncp.rigid);
                tooltip("Off: the contact stiffness is used");
            }
            if (scene_->has_contact())
            {
                number_field("Contact stiffness [N/m]", opt.contact.k, "%.3g", 0.0, "Normal contact stiffness");
                if (opt.contact.normal_model == ContactParams::NormalModel::KelvinVoigt)
                    number_field("Contact damping [N s/m]", opt.contact.c, "%.3g", 0.0, "Normal contact damping");
                else
                    number_field("Contact dissipation [s/m]", opt.contact.d, "%.3g", 0.0, "Hunt-Crossley dissipation");
                number_field("Friction coefficient", opt.contact.mu, "%.3f", 0.0, "Coulomb friction");
                // Off zeroes both resistances (and NCP's angular rows); on restores the scene's
                // values (5e-4 m when it has none).
                bool resist = (opt.contact.mu_roll > 0.0 || opt.contact.mu_spin > 0.0)
                              && (formulation == 0 || opt.solver.ncp.roll_spin_friction);
                if (ImGui::Checkbox("Rolling, spinning resistance", &resist))
                {
                    const ContactParams& def = scene_->opt.contact;
                    const bool none = def.mu_roll <= 0.0 && def.mu_spin <= 0.0;
                    opt.contact.mu_roll = resist ? (none ? 5e-4 : def.mu_roll) : 0.0;
                    opt.contact.mu_spin = resist ? (none ? 5e-4 : def.mu_spin) : 0.0;
                    opt.solver.ncp.roll_spin_friction = resist;
                    sim_->match_workspace();
                }
                if (resist)
                {
                    number_field("Rolling resistance [m]", opt.contact.mu_roll, "%.2g", 0.0, "Resisting moment per normal force");
                    number_field("Spinning resistance [m]", opt.contact.mu_spin, "%.2g", 0.0, "Resisting moment per normal force");
                }
            }
        }
        int integrator = sim_->integrator == Integrator::Imex ? 0 : 1;
        ImGui::BeginDisabled(rows);
        if (choice("Integrator", &integrator, "IMEX Euler\0Implicit Euler\0"))
            sim_->integrator = integrator == 0 ? Integrator::Imex : Integrator::ImplicitEuler;
        ImGui::EndDisabled();
        tooltip(rows ? "Contacts, joint limits and unilateral cables are solved by IMEX only"
                     : "IMEX Euler: one linear solve per step. Implicit Euler: Newton per step.");
        number_field("Time step [s]", sim_->dt, "%.5f", 1.0e-6, "Length of one step");
    }

    // The static solve knows equality rows only, so it is offered for such models only.
    void App::draw_equilibrium()
    {
        if (can_have_inequality_rows(*scene_->S, scene_->cm) || scene_->S->dof() == 0) return;
        if (!ImGui::CollapsingHeader("Equilibrium")) return;
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::Combo("##eqmethod", &eq_method_, "Damped Newton\0Trust-region dogleg\0");
        if (ImGui::Button("Solve equilibrium", ImVec2(-1.0f, 0.0f))) request_equilibrium_ = true;
        tooltip("Static equilibrium from this pose, with the present inputs");
        if (!eq_error_.empty()) ImGui::TextColored(RED, "%s", eq_error_.c_str());
        else if (eq_result_)
        {
            ImGui::TextColored(eq_result_->converged ? GREEN : RED, "%s", status_name(eq_result_->status));
            ImGui::Text("iterations %d   time %.2f ms", eq_result_->iterations, eq_ms_);
            ImGui::Text("residual / Jacobian evals %d / %d", eq_result_->residual_evaluations, eq_result_->jacobian_evaluations);
            ImGui::Text("force %.2e   closure %.2e", eq_result_->force_norm, eq_result_->constraint_norm);
        }
    }

    void App::draw_control()
    {
        if (!ImGui::CollapsingHeader("Control", ImGuiTreeNodeFlags_DefaultOpen)) return;
        const auto& controls = scene_->controls;
        if (controls.empty())
        {
            ImGui::TextDisabled("no inputs");
            return;
        }
        if (scene_->has_controller())
        {
            bool manual = sim_->manual;
            if (ImGui::Checkbox("Override the controller", &manual)) sim_->set_manual(manual);
            tooltip("On: the sliders drive the robot. Off: the scene's controller does.");
        }
        ImGui::BeginDisabled(!sim_->manual);
        if (ImGui::Button("Clear all", ImVec2(-1.0f, 0.0f))) sim_->clear_inputs();
        tooltip("Forces and lengths to zero, motions back to the start pose");

        // One group per kind; forces and lengths have no limits of their own, so their slider range
        // is a field.
        const auto group = [&](ControlInput::Kind kind, const char* title, double* range, const char* range_label)
        {
            if (std::none_of(controls.begin(), controls.end(), [&](const ControlInput& c) { return c.kind == kind; })) return;
            ImGui::SeparatorText(title);
            if (range) // wide enough for what the controller applies
                for (size_t i = 0; i < controls.size(); ++i)
                    if (controls[i].kind == kind && std::abs(sim_->current_input(static_cast<int>(i))) > *range)
                        *range = std::ceil(1.2e3 * std::abs(sim_->current_input(static_cast<int>(i)))) * 1e-3;
            if (range) number_field(range_label, *range, "%.3g", 1e-6, "Range of the sliders (Ctrl+click a slider to type a value)");
            for (size_t i = 0; i < controls.size(); ++i)
            {
                const ControlInput& c = controls[i];
                if (c.kind != kind) continue;
                ImGui::PushID(static_cast<int>(i));
                double lo, hi;
                if (range) { hi = *range; lo = -hi; }
                else if (c.lower < c.upper) { lo = c.lower; hi = c.upper; }
                else { hi = c.angular ? M_PI : 1.0; lo = -hi; }
                double value = sim_->manual ? sim_->inputs[i] : sim_->current_input(static_cast<int>(i));
                if (labelled_slider(c.name.c_str(), &value, lo, hi) && sim_->manual) sim_->inputs[i] = value;
                ImGui::PopID();
            }
        };
        group(ControlInput::Kind::Force, "force [N], torque [N m]", &force_range_, "Range");
        group(ControlInput::Kind::Length, "length command [m]", &length_range_, "Range");
        group(ControlInput::Kind::Motion, "motion target [rad, m]", nullptr, nullptr);
        ImGui::EndDisabled();
    }

    void App::draw_popups()
    {
        constexpr const char* ERROR_LABEL = "Error";
        constexpr const char* MISSING_LABEL = "Missing files";
        if (!error_text_.empty() && !ImGui::IsPopupOpen(ERROR_LABEL)) ImGui::OpenPopup(ERROR_LABEL);
        if (error_text_.empty() && missing_ && !ImGui::IsPopupOpen(MISSING_LABEL)) ImGui::OpenPopup(MISSING_LABEL);

        const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal(ERROR_LABEL, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
        {
            ImGui::PushTextWrapPos(500.0f);
            ImGui::TextUnformatted(error_text_.c_str());
            ImGui::PopTextWrapPos();
            if (ImGui::Button("OK", ImVec2(120.0f, 0.0f)))
            {
                error_text_.clear();
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal(MISSING_LABEL, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
        {
            if (!missing_) ImGui::CloseCurrentPopup(); // downloaded: the scene has opened
            else
            {
                const RobotPackage& p = *missing_;
                ImGui::PushTextWrapPos(500.0f);
                ImGui::Text("%s needs the files of %s%s.", entries_[static_cast<size_t>(missing_scene_)].title.c_str(), p.title.c_str(),
                            missing_required_ ? "" : " (visual meshes)");
                ImGui::Text("Size: %s", p.size.empty() ? "not stated" : p.size.c_str());
                ImGui::Text("License: %s", p.license.c_str());
                ImGui::Text("From: %s", p.repository.c_str());
                ImGui::Text("To: %s", asset_cache_dir().string().c_str());
                const bool running = download_ && download_->state == 0;
                if (running) ImGui::Text("Downloading %c", "|/-\\"[static_cast<int>(ImGui::GetTime() * 8.0) % 4]);
                if (download_ && download_->state == 2) ImGui::TextColored(RED, "%s", download_->error.c_str());
                ImGui::PopTextWrapPos();
                ImGui::BeginDisabled(running);
                if (ImGui::Button(download_ && download_->state == 2 ? "Try again" : "Download")) start_download();
                if (!missing_required_)
                {
                    ImGui::SameLine();
                    if (ImGui::Button("Open without meshes"))
                    {
                        const int index = missing_scene_;
                        missing_.reset();
                        download_.reset();
                        ImGui::CloseCurrentPopup();
                        entries_[static_cast<size_t>(index)].skip_meshes = true;
                        request_load_ = index;
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Cancel"))
                {
                    missing_.reset();
                    download_.reset();
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndDisabled();
            }
            ImGui::EndPopup();
        }
    }

    void App::update_info()
    {
        const RunStats& st = sim_->stats;
        std::string info = entries_[static_cast<size_t>(current_)].title;
        char line[256];
        const auto add = [&](const char* format, auto... values)
        {
            std::snprintf(line, sizeof(line), format, values...);
            info += line;
        };
        add("\nt = %.3f s   step %lld\n", sim_->t, st.steps);
        if (!sim_->error.empty()) info += "stopped: " + sim_->error + "\n";
        else if (run_) add("speed %.3gx   %.0f fps\n", pacer_.achieved(), static_cast<double>(ImGui::GetIO().Framerate));
        else info += "paused\n";
        if (scene_->has_contact())
            add("time [us/step]: free %.1f  collision %.1f  solve %.1f\ncontacts %zu   not converged %lld / %lld", us_free_, us_collision_,
                us_solve_, sim_->forces.size(), st.nonconverged, st.solve_steps);
        else if (can_have_inequality_rows(*scene_->S, scene_->cm))
            add("time [us/step]: free %.1f  solve %.1f\niterative steps %lld   not converged %lld", us_free_, us_solve_, st.solve_steps,
                st.nonconverged);
        else
            add("%s   %.1f us/step", sim_->integrator == Integrator::Imex ? "IMEX" : "implicit Euler", us_free_);
        viewer_->set_info_text(info);
    }
}
