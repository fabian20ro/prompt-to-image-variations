"""Installable Studio shell. No access to generated files or queue state."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageDraw

router = APIRouter(include_in_schema=False)


@router.get("/manifest.webmanifest")
def manifest():
    return JSONResponse({
        "id": "/index",
        "name": "Image Prompt Studio",
        "short_name": "Studio",
        "start_url": "/index",
        "scope": "/",
        "display": "standalone",
        "background_color": "#101416",
        "theme_color": "#101416",
        "icons": [
            {"src": f"/studio-{size}.png", "sizes": f"{size}x{size}", "type": "image/png",
             "purpose": "any maskable"}
            for size in (192, 512)
        ],
    }, media_type="application/manifest+json")


@lru_cache(maxsize=3)
def _icon(size: int) -> bytes:
    # Render the favicon's concentric diamonds inside the maskable safe area.
    image = Image.new("RGB", (1024, 1024), "#101416")
    draw = ImageDraw.Draw(image)
    for radius, color in [(400, "#91e7c4"), (230, "#101416"), (110, "#91e7c4")]:
        draw.polygon([(512, 512 - radius), (512 + radius, 512),
                      (512, 512 + radius), (512 - radius, 512)], fill=color)
    output = BytesIO()
    image.resize((size, size), Image.Resampling.LANCZOS).save(output, "PNG")
    return output.getvalue()


@router.get("/studio-{size}.png")
def icon(size: int):
    if size not in (180, 192, 512):
        raise HTTPException(404)
    return Response(_icon(size), media_type="image/png")


@router.get("/studio-sw.js")
def service_worker():
    return FileResponse(Path(__file__).with_name("studio-sw.js"),
                        media_type="text/javascript", headers={"Cache-Control": "no-cache"})
