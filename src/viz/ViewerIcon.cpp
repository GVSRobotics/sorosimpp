#include "ViewerIcon.hpp"
#include "ViewerIconPixels.hpp"

#include <GLFW/glfw3.h>

#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <propsys.h>
#include <shellapi.h>
#include <shobjidl.h>
#endif

#include <array>
#include <cstddef>
#include <vector>

namespace sorosimpp::viewer_detail
{
#ifdef _WIN32
    namespace
    {
        // The window's taskbar identity; nullptr removes it.
        void set_taskbar_id(GLFWwindow* window, const wchar_t* id)
        {
            // PKEY_AppUserModel_ID
            static const PROPERTYKEY key = {
                {0x9F4C2855, 0x9F79, 0x4B39, {0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3}}, 5};
            IPropertyStore* store = nullptr;
            if (FAILED(SHGetPropertyStoreForWindow(glfwGetWin32Window(window), IID_PPV_ARGS(&store)))) return;
            PROPVARIANT value{}; // VT_EMPTY
            if (id)
            {
                value.vt = VT_LPWSTR;
                value.pwszVal = const_cast<wchar_t*>(id); // SetValue copies it
            }
            store->SetValue(key, value);
            store->Release();
        }
    }
#endif

    void set_window_icon(GLFWwindow* window)
    {
        std::vector<unsigned char> rgba;
        rgba.reserve(4 * ICON_PIXELS.size());
        for (const unsigned int p : ICON_PIXELS)
            for (const int shift : {24, 16, 8, 0}) rgba.push_back(static_cast<unsigned char>(p >> shift & 0xFF));

        std::array<GLFWimage, ICON_SIZES.size()> images;
        unsigned char* pixels = rgba.data();
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            const int n = ICON_SIZES[i];
            images[i] = {n, n, pixels};
            pixels += 4 * n * n;
        }
        glfwSetWindowIcon(window, static_cast<int>(images.size()), images.data());
#ifdef _WIN32
        set_taskbar_id(window, L"GVSRobotics.SoRoSimpp.Viewer");
#endif
    }

    void release_window_icon([[maybe_unused]] GLFWwindow* window)
    {
#ifdef _WIN32
        set_taskbar_id(window, nullptr);
#endif
    }
}
