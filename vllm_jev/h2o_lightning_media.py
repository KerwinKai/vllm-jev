"""Inline images and literal asset references in H2O-Lightning requests."""

from __future__ import annotations

import base64
import binascii
import io
import re
import struct
from dataclasses import dataclass

from PIL import Image

MAX_IMAGES = 4
_MAX_FILE = 16 * 1024 * 1024
_MAX_BASE64 = 4 * ((_MAX_FILE + 2) // 3)
_MAX_SOURCE_PIXELS = 32 * 1024 * 1024
_FORMATS = {
    "png": "PNG",
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "image/png": "PNG",
    "image/jpeg": "JPEG",
}
_IMAGE_TYPES = ("image", "input_image", "image_url", "base64")
_UNSUPPORTED = (
    "video",
    "video_url",
    "input_video",
    "audio",
    "audio_url",
    "input_audio",
    "file",
    "input_file",
    "image_file",
)
_SIGNATURES = ("iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR")


@dataclass(frozen=True)
class _Inline:
    data: str
    format: str | None


def _format(value):
    if not isinstance(value, str) or value.lower() not in _FORMATS:
        raise ValueError("images support PNG and JPEG only")
    return _FORMATS[value.lower()]


def _inline(value, declared=None):
    if isinstance(value, dict):
        kind = value.get("type")
        if kind is not None and kind not in _IMAGE_TYPES:
            raise ValueError("unsupported image part type")
        declarations = [
            _format(value[k])
            for k in ("format", "media_type", "mime_type")
            if k in value
        ]
        if declared:
            declarations.append(declared)
        if len(set(declarations)) > 1:
            raise ValueError("conflicting image format declarations")
        fields = [
            k
            for k in ("image_url", "image", "url", "data", "data_base64", "source")
            if k in value
        ]
        if len(fields) != 1 or "part" in value:
            raise ValueError("an image part requires one inline PNG/JPEG payload")
        return _inline(value[fields[0]], declarations[0] if declarations else None)
    if not isinstance(value, str) or len(value) > _MAX_BASE64 + 32:
        raise ValueError("image must be inline base64 within 16 MiB")
    if value[:5].lower() == "data:":
        header, sep, value = value.partition(",")
        if not sep or header.lower() not in (
            "data:image/jpeg;base64",
            "data:image/png;base64",
        ):
            raise ValueError("expected a base64 PNG or JPEG data URI")
        mime = _format(header[5:-7])
        if declared and declared != mime:
            raise ValueError("image format differs from the data URI")
        declared = mime
    if not value or len(value) > _MAX_BASE64:
        raise ValueError("invalid image or image exceeds 16 MiB")
    return _Inline(value, declared)


def _decode(item):
    try:
        data = base64.b64decode(item.data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("expected inline PNG/JPEG base64") from exc
    if len(data) > _MAX_FILE:
        raise ValueError("image exceeds 16 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        magic = "PNG"
    elif data.startswith(b"\xff\xd8\xff"):
        magic = "JPEG"
    else:
        raise ValueError("unrecognized image signature, expected PNG or JPEG")
    if item.format and item.format != magic:
        raise ValueError("declared image format does not match its contents")
    if (magic == "JPEG" and b"\xff\xd9" not in data[-2:]) or (
        magic == "PNG" and not data.endswith(b"IEND\xaeB`\x82")
    ):
        raise ValueError("truncated PNG/JPEG image")
    try:
        with Image.open(io.BytesIO(data), formats=(magic,)) as image:
            width, height = image.size
            pixel_limit = _MAX_SOURCE_PIXELS
            if Image.MAX_IMAGE_PIXELS is not None:
                pixel_limit = min(pixel_limit, Image.MAX_IMAGE_PIXELS)
            if (
                image.format != magic
                or getattr(image, "n_frames", 1) != 1
                or width * height > pixel_limit
                or max(width, height) > 32768
                or max(width, height) > 200 * min(width, height)
            ):
                raise ValueError("unsupported image format, frames or dimensions")
            image.verify()
        with Image.open(io.BytesIO(data), formats=(magic,)) as image:
            image.load()
            return image.convert("RGB")
    except (
        OSError,
        SyntaxError,
        struct.error,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError("invalid or unsafe PNG/JPEG image") from exc


def _is_media(value):
    if isinstance(value, str):
        return value[:5].lower() == "data:" or value.startswith(_SIGNATURES)
    if isinstance(value, dict):
        kind = value.get("type")
        if kind in _UNSUPPORTED or (
            isinstance(kind, str) and kind.startswith(("video/", "audio/", "image/"))
        ):
            raise ValueError("unsupported inline media type")
        return kind in _IMAGE_TYPES
    return False


def bind_images(state, questions, images, assets, check_text):
    """Bind top-level images, distinct referenced assets, then in-state image parts."""
    if images is not None and not isinstance(images, list):
        raise ValueError("images must be a list")
    if assets is not None and not isinstance(assets, dict):
        raise ValueError("assets must map names to inline images")
    assets = assets or {}
    if len(images or []) + len(assets) > MAX_IMAGES:
        raise ValueError("H2O-Lightning supports at most four images")
    ordered = [_inline(image) for image in images or []]
    references = {}
    for name, spec in assets.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("asset names must be nonempty strings")
        check_text(name)
        if (
            not isinstance(spec, dict)
            or spec.get("type") != "image"
            or not isinstance(spec.get("data_base64"), str)
            or set(spec) - {"type", "data_base64", "format"}
        ):
            raise ValueError("assets require type image and one inline data_base64")
        references[name] = _inline(spec)
    names = sorted(references, key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, names))) if names else None
    markers = {}

    def replace(match):
        name = match.group()
        if name not in markers:
            ordered.append(references[name])
            markers[name] = f"[image {len(ordered)}]"
        return markers[name]

    declared_count = len(ordered) + len(references)
    embedded_count = 0

    def visit(value, in_state):
        nonlocal embedded_count
        if in_state and _is_media(value):
            embedded_count += 1
            if declared_count + embedded_count > MAX_IMAGES:
                raise ValueError("H2O-Lightning supports at most four images")
            return _inline(value)
        if isinstance(value, str):
            check_text(value)
            return pattern.sub(replace, value) if pattern else value
        if isinstance(value, dict):
            for key in value:
                check_text(key)
            return {k: visit(v, in_state) for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, in_state) for v in value]
        return value

    state = visit(state, True)
    bound = {}
    for name, question in questions.items():
        bound[name] = dict(question)
        for key in ("instructions", "criteria"):
            if key in question:
                bound[name][key] = visit(question[key], False)
    if len(references) != len(markers):
        raise ValueError("all assets must be referenced by state or questions")

    def lift(value):
        if isinstance(value, _Inline):
            ordered.append(value)
            return f"[image {len(ordered)}]"
        if isinstance(value, dict):
            return {k: lift(v) for k, v in value.items()}
        if isinstance(value, list):
            return [lift(v) for v in value]
        return value

    state = lift(state)
    return state, bound, [_decode(item) for item in ordered]
