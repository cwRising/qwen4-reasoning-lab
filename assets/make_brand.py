"""Generate the logo, banner and social-preview SVGs (original artwork).  python assets/make_brand.py assets"""
import html
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, 'Liberation Mono', monospace"


def defs(p):
    """Gradients and filters, ids prefixed so several marks can share one document."""
    return f"""
    <linearGradient id="{p}bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#111b38"/><stop offset="1" stop-color="#04070f"/>
    </linearGradient>
    <linearGradient id="{p}ink" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0" stop-color="#38bdf8"/><stop offset="0.55" stop-color="#22d3ee"/><stop offset="1" stop-color="#34d399"/>
    </linearGradient>
    <radialGradient id="{p}glow" cx="0.78" cy="0.24" r="0.7">
      <stop offset="0" stop-color="#34d399" stop-opacity="0.30"/><stop offset="1" stop-color="#34d399" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="{p}halo" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#6ee7b7" stop-opacity="0.55"/><stop offset="1" stop-color="#6ee7b7" stop-opacity="0"/>
    </radialGradient>
    <pattern id="{p}dots" width="40" height="40" patternUnits="userSpaceOnUse">
      <circle cx="20" cy="20" r="2.2" fill="#cbd5e1" fill-opacity="0.10"/>
    </pattern>
    <clipPath id="{p}clip"><rect x="16" y="16" width="480" height="480" rx="112"/></clipPath>"""


def mark(p):
    """The logo mark in a 512 x 512 box: a reasoning tree whose verified path draws a check."""
    A, B, C, E = (124, 270), (212, 356), (300, 268), (398, 160)
    faint = [((124, 270), (204, 170)), ((212, 356), (302, 432)), ((300, 268), (392, 348)), ((204, 170), (290, 112))]
    dead = [(204, 170), (302, 432), (392, 348), (290, 112)]
    lines = "".join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>' for a, b in faint)
    deadn = "".join(f'<circle cx="{x}" cy="{y}" r="15"/>' for x, y in dead)
    path = f"M{A[0]} {A[1]} L{B[0]} {B[1]} L{C[0]} {C[1]} L{E[0]} {E[1]}"
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="23"/>' for x, y in (A, B, C))
    return f"""
    <rect x="16" y="16" width="480" height="480" rx="112" fill="url(#{p}bg)"/>
    <g clip-path="url(#{p}clip)">
      <rect x="16" y="16" width="480" height="480" fill="url(#{p}dots)"/>
      <rect x="16" y="16" width="480" height="480" fill="url(#{p}glow)"/>
    </g>
    <rect x="18" y="18" width="476" height="476" rx="110" fill="none" stroke="#ffffff" stroke-opacity="0.09" stroke-width="4"/>
    <g stroke="#7c8aa5" stroke-opacity="0.38" stroke-width="10" stroke-linecap="round">{lines}</g>
    <g fill="#0b1226" stroke="#7c8aa5" stroke-opacity="0.55" stroke-width="7">{deadn}</g>
    <path d="{path}" fill="none" stroke="url(#{p}ink)" stroke-width="36" stroke-linecap="round" stroke-linejoin="round"/>
    <g fill="#0a1224" stroke="url(#{p}ink)" stroke-width="11">{nodes}</g>
    <circle cx="{E[0]}" cy="{E[1]}" r="74" fill="url(#{p}halo)"/>
    <circle cx="{E[0]}" cy="{E[1]}" r="35" fill="url(#{p}ink)"/>
    <circle cx="{E[0]}" cy="{E[1]}" r="12" fill="#ecfeff"/>"""


def logo():
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-labelledby="t">
  <title id="t">Qwen4 Reasoning Lab</title>
  <defs>{defs("l")}</defs>{mark("l")}
</svg>
"""


def chips(items, x, y, size=16, gap=12, pad=16, char=9.2):
    out, cx = [], x
    for label in items:
        w = pad * 2 + int(len(html.unescape(label)) * char)
        out.append(f'<rect x="{cx}" y="{y}" width="{w}" height="{size + 20}" rx="{(size + 20) // 2}" fill="#ffffff" '
                   f'fill-opacity="0.06" stroke="#7dd3fc" stroke-opacity="0.28"/>'
                   f'<text x="{cx + w / 2}" y="{y + size + 7}" text-anchor="middle" font-size="{size}" fill="#cbd5e1" '
                   f'font-family="{FONT}" font-weight="500">{label}</text>')
        cx += w + gap
    return "".join(out)


def card(w, h, mark_x, mark_y, mark_size, text_x, title_y, title_size, sub_y, chip_y, footer_y):
    s = mark_size / 512
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t d">
  <title id="t">Qwen4 Reasoning Lab</title>
  <desc id="d">Verifiable-reward fine-tuning of Qwen4-35B-A3B, measured with paired statistics and audited graders.</desc>
  <defs>{defs("b")}
    <linearGradient id="card" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#050913"/><stop offset="0.55" stop-color="#0b1430"/><stop offset="1" stop-color="#071d26"/>
    </linearGradient>
    <radialGradient id="blobA" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#10b981" stop-opacity="0.32"/><stop offset="1" stop-color="#10b981" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="blobB" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#0ea5e9" stop-opacity="0.26"/><stop offset="1" stop-color="#0ea5e9" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="titleInk" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#f8fafc"/><stop offset="0.6" stop-color="#e2e8f0"/><stop offset="1" stop-color="#a7f3d0"/>
    </linearGradient>
    <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M32 0H0V32" fill="none" stroke="#94a3b8" stroke-opacity="0.07" stroke-width="1"/>
    </pattern>
    <clipPath id="cardclip"><rect width="{w}" height="{h}" rx="28"/></clipPath>
  </defs>
  <g clip-path="url(#cardclip)">
    <rect width="{w}" height="{h}" fill="url(#card)"/>
    <rect width="{w}" height="{h}" fill="url(#grid)"/>
    <circle cx="{w - 140}" cy="40" r="{h * 0.85:.0f}" fill="url(#blobA)"/>
    <circle cx="120" cy="{h - 20}" r="{h * 0.7:.0f}" fill="url(#blobB)"/>
  </g>
  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="27" fill="none" stroke="#ffffff" stroke-opacity="0.08" stroke-width="2"/>
  <g transform="translate({mark_x} {mark_y}) scale({s:.4f})">{mark("b")}</g>
  <text x="{text_x}" y="{title_y}" font-family="{FONT}" font-size="{title_size}" font-weight="800" letter-spacing="-1.5" fill="url(#titleInk)">Qwen4 Reasoning Lab</text>
  <text x="{text_x + 2}" y="{sub_y}" font-family="{FONT}" font-size="25" fill="#9fb0c8">Verifiable-reward fine-tuning of Qwen4-35B-A3B,</text>
  <text x="{text_x + 2}" y="{sub_y + 36}" font-family="{FONT}" font-size="25" fill="#9fb0c8">measured with paired statistics and audited graders.</text>
  {chips(["LoRA SFT + async GRPO", "Rule-based verifiers", "Paired bootstrap &amp; McNemar"], text_x + 2, chip_y)}
  <text x="{text_x + 2}" y="{footer_y}" font-family="{MONO}" font-size="16" fill="#64748b">GSM8K  ·  MATH-500  ·  ARC-Challenge  ·  LogiQA   —   open code, open outputs, null results published</text>
</svg>
"""


(OUT / "logo.svg").write_text(logo())
(OUT / "banner.svg").write_text(card(1280, 400, 56, 64, 272, 368, 162, 70, 214, 284, 362))
(OUT / "social-preview.svg").write_text(card(1280, 640, 64, 184, 272, 376, 282, 70, 334, 404, 482))
print("written:", *sorted(p.name for p in OUT.iterdir()))
