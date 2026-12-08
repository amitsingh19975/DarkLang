import math

def add(a: int, b: int) -> int:
    return a + b

def greet(name: str) -> str:
    return f"Hello from embedded CPython 3, {name}!"

def make_wave_bytes(count: int):
    """Returns a bytearray of sine-wave samples (0..255) readable zero-copy from Dark."""
    return bytearray(int(127.5 + 127.5 * math.sin(i * 0.4)) for i in range(count))

def render_svg_chart(path: str, values_count: int) -> int:
    """Renders a colorful SVG sine-wave chart to `path` and returns the number of bars drawn."""
    w, h = 640, 260
    bars = []
    for i in range(values_count):
        v = 0.5 + 0.45 * math.sin(i * 0.45)
        bh = int(v * (h - 60))
        bx = 24 + i * ((w - 48) // values_count)
        bw = max(6, ((w - 48) // values_count) - 4)
        by = h - 30 - bh
        hue = int(190 + (i / max(1, values_count - 1)) * 130)
        bars.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="hsl({hue},85%,60%)"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="#0d1117"/>'
        f'<text x="24" y="26" fill="#e6edf3" font-family="monospace" font-size="14">'
        f'Dark + Embedded Python 3 — Sine Wave Chart</text>'
        + "".join(bars)
        + "</svg>\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    return values_count
