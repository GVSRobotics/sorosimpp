#pragma once

struct GLFWwindow;

namespace sorosimpp::viewer_detail
{
    // The icon in the title bar and the taskbar. Windows: the window also gets a taskbar button
    // of its own; otherwise one opened from Python is grouped under Python, with its icon.
    // No effect on macOS and Wayland, whose windows have no icon.
    void set_window_icon(GLFWwindow* window);

    // Before the window is destroyed.
    void release_window_icon(GLFWwindow* window);
}
