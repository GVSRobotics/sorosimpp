#pragma once

// imgui widgets shared by the viewer's panels and the host app's.

#include <algorithm>

#include <imgui.h>

namespace sorosimpp
{
    // Writes a label for the next widget, which fills the rest of the line: on its left, or above it
    // when the label is long.
    inline void label_before(const char* label)
    {
        const float column = 0.45f * ImGui::GetContentRegionAvail().x, start = ImGui::GetCursorPosX();
        const bool beside = ImGui::CalcTextSize(label).x < column - 4.0f;
        if (beside) ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        if (beside) ImGui::SameLine(start + column);
        ImGui::SetNextItemWidth(-1.0f);
    }

    // A labelled slider. Ctrl+click types a value.
    inline bool labelled_slider(const char* label, double* value, double lower, double upper, const char* format = "%.3f")
    {
        ImGui::PushID(label);
        label_before(label);
        const bool edited = ImGui::SliderScalar("##value", ImGuiDataType_Double, value, &lower, &upper, format);
        ImGui::PopID();
        return edited;
    }

    // A tooltip for the previous item.
    inline void tooltip(const char* text)
    {
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", text);
    }
}
