#!/usr/bin/env python3
"""Write the viewer's window icon, src/viz/ViewerIconPixels.hpp, from docs/images/logo.jpeg.

    pip install pillow
    python tools/make_icon.py [preview.png]

The icon is the logo's gripper on a white rounded square: the text cannot be read at this size.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZES = (16, 24, 32, 48, 64)
# In pixels of the logo: the square around the gripper, and the row where the text starts.
LEFT, TOP, SIDE = 76, 32, 116
TEXT_TOP = 125
CORNER = 0.18  # radius, of the side


def make_icon() -> Image.Image:
    logo = Image.open(ROOT / "docs/images/logo.jpeg").convert("RGB")
    logo.paste("white", (0, TEXT_TOP, logo.width, logo.height))
    big = 8 * SIDE
    icon = logo.crop((LEFT, TOP, LEFT + SIDE, TOP + SIDE)).resize((big, big), Image.Resampling.LANCZOS)
    mask = Image.new("L", icon.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), CORNER * big, fill=255)
    icon.putalpha(mask)
    return icon


def main() -> None:
    icon = make_icon()
    images = [icon.resize((n, n), Image.Resampling.LANCZOS) for n in SIZES]
    out = [
        "#pragma once",
        "",
        "// Written by tools/make_icon.py from docs/images/logo.jpeg.",
        "",
        "#include <array>",
        "",
        "namespace sorosimpp::viewer_detail",
        "{",
        f"    inline constexpr std::array<int, {len(SIZES)}> ICON_SIZES = {{{', '.join(map(str, SIZES))}}};",
        "",
        "    // The images one after the other, rows top to bottom, 0xRRGGBBAA.",
        f"    inline constexpr std::array<unsigned int, {sum(n * n for n in SIZES)}> ICON_PIXELS = {{",
    ]
    for image in images:
        data = image.tobytes()
        pixels = [f"0x{data[i:i + 4].hex()}" for i in range(0, len(data), 4)]
        out += ["        " + ",".join(pixels[i:i + 10]) + "," for i in range(0, len(pixels), 10)]
    out += ["    };", "}", ""]
    (ROOT / "src/viz/ViewerIconPixels.hpp").write_text("\n".join(out), encoding="utf-8")

    if len(sys.argv) > 1:  # every size, enlarged, on a light and a dark taskbar
        sheet = Image.new("RGB", (len(SIZES) * 200, 400), "#dfe6f2")
        sheet.paste("#202020", (0, 200, sheet.width, 400))
        for i, image in enumerate(images):
            shown = image.resize((180, 180), Image.Resampling.NEAREST)
            for y in (10, 210):
                sheet.paste(shown, (i * 200 + 10, y), shown)
        sheet.save(sys.argv[1])


if __name__ == "__main__":
    main()
