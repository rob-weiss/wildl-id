"""Config-driven brand images using the same emoji artwork as the interface."""

import base64
import html
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from src.labelling import species

FONT_PATH = Path(__file__).resolve().parents[1] / "docs/assets/NotoColorEmoji.ttf"
BRAND_SPECIES = ("roe deer", "badger", "duck")


@lru_cache(maxsize=128)
def emoji_png(emoji: str) -> str:
    font = ImageFont.truetype(str(FONT_PATH), 109)
    left, top, right, bottom = font.getbbox(emoji)
    image = Image.new("RGBA", (right - left, bottom - top))
    ImageDraw.Draw(image).text(
        (-left, -top), emoji, font=font, embedded_color=True
    )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def brand_icon_png() -> bytes:
    size = 720
    scale = size / 128
    image = Image.new("RGBA", (size, size), "#214a3a")
    ImageDraw.Draw(image).ellipse(
        (6.5 * scale, 6.5 * scale, 121.5 * scale, 121.5 * scale),
        outline="#d5a45f",
        width=round(2 * scale),
    )
    for index, label in enumerate(BRAND_SPECIES):
        data = base64.b64decode(emoji_png(species.species_emoji(label)))
        with Image.open(BytesIO(data)) as original:
            emoji = original.convert("RGBA").resize(
                (round(31 * scale), round(30 * scale)), Image.Resampling.LANCZOS
            )
        image.alpha_composite(emoji, (round((12.5 + index * 36) * scale), round(48 * scale)))
    buffer = BytesIO()
    image.convert("RGB").resize((180, 180), Image.Resampling.LANCZOS).save(buffer, format="PNG")
    return buffer.getvalue()


def brand_svg(name: str) -> str:
    icon = name == "icon"
    title = "wildl-id: roe deer, badger, and duck" if icon else "wildl-id"
    viewbox = "0 0 128 128" if icon else "0 0 460 210"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" '
        'role="img" aria-labelledby="title description">',
        f'<title id="title">{title}</title>',
        '<desc id="description">Configured roe deer, badger, and duck emoji.</desc>',
    ]
    if icon:
        parts.extend([
            '<circle cx="64" cy="64" r="61" fill="#214a3a"/>',
            '<circle cx="64" cy="64" r="57.5" fill="none" stroke="#d5a45f" stroke-width="2"/>',
        ])
    for index, label in enumerate(BRAND_SPECIES):
        emoji = species.species_emoji(label)
        x, y, width, height = (
            (12.5 + index * 36, 48, 31, 30)
            if icon else (111 + index * 85, 36, 68, 64)
        )
        if species.EMOJI_FONT == "noto":
            parts.append(
                f'<image data-species="{label}" x="{x}" y="{y}" '
                f'width="{width}" height="{height}" '
                f'href="data:image/png;base64,{emoji_png(emoji)}"/>'
            )
        else:
            parts.append(
                f'<text data-species="{label}" x="{x + width / 2}" '
                f'y="{y + height}" text-anchor="middle" font-size="{width}" '
                'font-family="Apple Color Emoji, Segoe UI Emoji, sans-serif">'
                f'{html.escape(emoji)}</text>'
            )
    if not icon:
        parts.append(
            '<text x="230" y="190" text-anchor="middle" fill="#214a3a" '
            'font-family="Georgia, Times New Roman, serif" font-size="68" '
            'font-weight="700">wildl-id</text>'
        )
    return "".join(parts) + "</svg>"
