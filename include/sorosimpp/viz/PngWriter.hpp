#pragma once

// PngWriter: a minimal PNG encoder for the viewer's screenshots, with no image library.

#include <string>
#include <vector>

namespace sorosimpp
{
    // Writes an 8-bit RGB image (rows top to bottom, 3 bytes per pixel) as a PNG file.
    // False when the file cannot be written.
    bool write_png(const std::string& path, int width, int height, const std::vector<unsigned char>& rgb);
}
