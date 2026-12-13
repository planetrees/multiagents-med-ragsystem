"""Modality router for the merged Q&A page.

The upstream multi-agent assistant classifies images with a vision LLM and then
runs DenseNet / segmentation weights. Those weights are not in this repo, and
its brain-tumor file is only a ``# TBD`` stub. This router therefore does one
honest, runnable job: read the pixels and route the image to a modality bucket,
then hand a low-confidence or non-diagnostic result to the knowledge-graph channel.

It is not a diagnostic model.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "api" / "static" / "samples"

# confidence below this means "do not pretend we know the modality"; the API
# asks the knowledge-graph channel to take the text question instead.
HANDOFF_THRESHOLD = 0.6

MODALITY_NOTES = {
    "CHEST_XRAY": "已分到胸片通道。上游 DenseNet（covid/normal）权重未打包，这里不出 covid 结论。",
    "BRAIN_MRI": "已分到颅脑 MRI 通道。上游 brain_tumor_inference.py 只有 TBD，没有可用模型。",
    "SKIN_LESION": "已分到皮肤病灶通道。上游分割权重未打包，这里不出良恶性结论。",
    "OTHER": "不像这三种预设模态。文本问题改走知识图谱。",
    "NON_MEDICAL": "像素不像灰度医学影像，也不像高饱和皮肤照片。",
}


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(width: int, height: int, rgb: list[tuple[int, int, int]]) -> bytes:
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b = rgb[y * width + x]
            raw.extend((r & 255, g & 255, b & 255))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _chunk(b"IEND", b"")


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png(data: bytes) -> tuple[int, int, list[tuple[int, int, int]]]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("不是 PNG")
    pos = 8
    width = height = color = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit, color, comp, filt, inter = struct.unpack(">IIBBBBB", chunk)
            if bit != 8 or comp != 0 or filt != 0 or inter != 0 or color not in (0, 2):
                raise ValueError("只接受 8-bit 非隔行灰度或 RGB PNG")
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if not width or not height or color is None:
        raise ValueError("PNG 缺少 IHDR")
    raw = zlib.decompress(bytes(idat))
    bpp = 1 if color == 0 else 3
    stride = width * bpp
    rows: list[bytearray] = []
    i = 0
    prev = bytearray(stride)
    for _ in range(height):
        if i >= len(raw):
            raise ValueError("PNG 数据截断")
        filter_type = raw[i]
        i += 1
        row = bytearray(raw[i:i + stride])
        i += stride
        if len(row) != stride:
            raise ValueError("PNG 行长度不对")
        for x in range(stride):
            left = row[x - bpp] if x >= bpp else 0
            up = prev[x]
            ul = prev[x - bpp] if x >= bpp else 0
            if filter_type == 0:
                val = row[x]
            elif filter_type == 1:
                val = row[x] + left
            elif filter_type == 2:
                val = row[x] + up
            elif filter_type == 3:
                val = row[x] + ((left + up) // 2)
            elif filter_type == 4:
                val = row[x] + _paeth(left, up, ul)
            else:
                raise ValueError(f"不支持的 PNG 滤波器 {filter_type}")
            row[x] = val & 255
        prev = row
        rows.append(row)
    pixels: list[tuple[int, int, int]] = []
    for row in rows:
        if color == 0:
            pixels.extend((px, px, px) for px in row)
        else:
            pixels.extend((row[x], row[x + 1], row[x + 2]) for x in range(0, stride, 3))
    return width, height, pixels


def classify_png(data: bytes) -> dict:
    width, height, pixels = decode_png(data)
    if width < 8 or height < 8:
        raise ValueError("图片太小")
    step = max(1, (len(pixels) // 4000))
    sample = pixels[::step] or pixels
    sat = 0.0
    gray_n = 0
    for r, g, b in sample:
        spread = abs(r - g) + abs(g - b) + abs(b - r)
        sat += spread
        if spread < 18:
            gray_n += 1
    sat /= len(sample)
    gray_ratio = gray_n / len(sample)
    aspect = width / height
    if gray_ratio > 0.85 and aspect >= 1.15:
        modality, confidence = "CHEST_XRAY", 0.9
    elif gray_ratio > 0.85 and 0.85 <= aspect <= 1.15:
        modality, confidence = "BRAIN_MRI", 0.88
    elif sat >= 80 and gray_ratio < 0.5:
        modality, confidence = "SKIN_LESION", 0.86
    elif gray_ratio < 0.4 and sat < 40:
        modality, confidence = "NON_MEDICAL", 0.55
    else:
        modality, confidence = "OTHER", 0.42
    handoff = confidence < HANDOFF_THRESHOLD
    return {
        "modality": modality,
        "confidence": confidence,
        "width": width,
        "height": height,
        "gray_ratio": round(gray_ratio, 3),
        "mean_color_spread": round(sat, 1),
        "router": "pixel_heuristic",
        "handoff": "knowledge_graph" if handoff else None,
        "vision_weights": "not_bundled",
        "brain_tumor_model": "upstream_tbd",
        "note": MODALITY_NOTES[modality],
        "diagnostic": False,
    }


def _paint(width: int, height: int, fn) -> bytes:
    rgb = [fn(x, y) for y in range(height) for x in range(width)]
    return encode_png(width, height, rgb)


def build_samples() -> dict[str, bytes]:
    chest = _paint(180, 120, lambda x, y: (40 + x // 3, 40 + x // 3, 42 + x // 3))
    brain = _paint(128, 128, lambda x, y: ((80 + (x * y) // 80) % 200,) * 3)
    skin = _paint(
        120, 120,
        lambda x, y: (180 + (x % 40), 90 + (y % 50), 70 + ((x + y) % 30)),
    )
    # Portrait and mixed: not a confident chest / brain / skin match.
    ambiguous = _paint(
        90, 150,
        lambda x, y: (80, 80, 80) if (x + y) % 2 == 0 else (140, 70, 90),
    )
    return {
        "chest_xray": chest,
        "brain_mri": brain,
        "skin_lesion": skin,
        "ambiguous": ambiguous,
    }


def ensure_samples() -> dict[str, Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, blob in build_samples().items():
        path = SAMPLE_DIR / f"{name}.png"
        if not path.exists() or path.stat().st_size < 32:
            path.write_bytes(blob)
        written[name] = path
    return written


def load_sample(sample_id: str) -> bytes:
    samples = ensure_samples()
    path = samples.get(sample_id)
    if path is None:
        raise KeyError(sample_id)
    return path.read_bytes()
