"""Render the app icon and compile it into Audio2Text.icns.

Kept as code rather than a checked-in binary so the icon can be tweaked without
a design tool. Run via desktop/build_app.sh.
"""

import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))

SIZE = 1024
MARGIN = 60
RADIUS = 232

# Indigo to violet, top-left to bottom-right.
GRADIENT_FROM = (79, 70, 229)
GRADIENT_TO = (147, 51, 234)

# macOS renders icons at these logical sizes, each at 1x and 2x.
ICONSET_SIZES = [16, 32, 128, 256, 512]


def _gradient(size, start, end):
    base = Image.new("RGB", (size, size))
    pixels = base.load()

    for y in range(size):
        for x in range(size):
            # Diagonal ramp, so the light source reads as top-left.
            t = (x + y) / (2 * size - 2)
            pixels[x, y] = tuple(
                round(start[i] + (end[i] - start[i]) * t) for i in range(3)
            )

    return base


def _rounded_mask(size, box, radius):
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius=radius, fill=255)
    return mask


def _draw_microphone(canvas):
    draw = ImageDraw.Draw(canvas)
    white = (255, 255, 255, 255)

    centre = SIZE // 2
    stroke = 40

    # Capsule body.
    body_half_width = 96
    draw.rounded_rectangle(
        [centre - body_half_width, 248, centre + body_half_width, 592],
        radius=body_half_width,
        fill=white,
    )

    # Cradle: the lower half of a circle hugging the body.
    cradle_radius = 178
    draw.arc(
        [centre - cradle_radius, 430 - cradle_radius,
         centre + cradle_radius, 430 + cradle_radius],
        start=0,
        end=180,
        fill=white,
        width=stroke,
    )

    # Stand and base.
    draw.rounded_rectangle(
        [centre - stroke // 2, 608, centre + stroke // 2, 752],
        radius=stroke // 2,
        fill=white,
    )
    draw.rounded_rectangle(
        [centre - 118, 752 - stroke // 2, centre + 118, 752 + stroke // 2],
        radius=stroke // 2,
        fill=white,
    )


def render():
    box = [MARGIN, MARGIN, SIZE - MARGIN, SIZE - MARGIN]

    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    canvas.paste(
        _gradient(SIZE, GRADIENT_FROM, GRADIENT_TO),
        (0, 0),
        _rounded_mask(SIZE, box, RADIUS),
    )

    _draw_microphone(canvas)

    return canvas


def build_icns(output):
    icon = render()

    iconset = os.path.join(HERE, "Audio2Text.iconset")
    shutil.rmtree(iconset, ignore_errors=True)
    os.makedirs(iconset)

    for size in ICONSET_SIZES:
        icon.resize((size, size), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}.png"))
        icon.resize((size * 2, size * 2), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}@2x.png"))

    subprocess.run(
        ["iconutil", "-c", "icns", iconset, "-o", output],
        check=True,
    )

    shutil.rmtree(iconset, ignore_errors=True)

    return output


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Audio2Text.icns")
    print(build_icns(target))
