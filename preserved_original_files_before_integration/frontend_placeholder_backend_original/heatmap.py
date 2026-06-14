from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw, ImageFilter


def generate_heatmap_base64(seed: str = "deeptrace") -> str:
    """Generate a GradCAM-style suspicion heatmap placeholder as base64 PNG."""
    width, height = 320, 240
    img = Image.new("RGB", (width, height), (15, 20, 30))
    draw = ImageDraw.Draw(img)

    # Simulated hot regions
    regions = [(80, 60, 180, 160), (200, 100, 280, 200)]
    for x1, y1, x2, y2 in regions:
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.ellipse([x1, y1, x2, y2], fill=(255, 60, 60, 90))
        overlay = overlay.filter(ImageFilter.GaussianBlur(18))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw.rectangle([0, 0, width - 1, height - 1], outline=(0, 209, 255), width=1)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
