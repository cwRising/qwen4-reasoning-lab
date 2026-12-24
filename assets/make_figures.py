"""Generate the explanatory figures used in the READMEs (original artwork, stdlib only).

    python assets/make_figures.py assets/figures

Every number drawn here is copied from the README tables; change the data below, not the SVGs.
Each figure is written in two languages (zh, en) and two themes (light, dark), for the
<picture> / prefers-color-scheme pattern. Chinese files keep their original names
(e.g. ci-light.svg); English files carry an -en infix (e.g. ci-en-light.svg).
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONT = ("Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, "
        "'PingFang SC', 'Microsoft YaHei', sans-serif")

THEMES = {
    "light": dict(fg="#0f172a", muted="#64748b", grid="#e2e8f0", card="#f8fafc", border="#cbd5e1",
                  a="#0891b2", b="#059669", c="#6366f1", d="#94a3b8", raw="#e2e8f0", on="#ffffff"),
    "dark": dict(fg="#e2e8f0", muted="#94a3b8", grid="#1e293b", card="#0f1a33", border="#1e3a5f",
                 a="#22d3ee", b="#34d399", c="#a5b4fc", d="#475569", raw="#1e293b", on="#0b1226"),
}

LABELS = {
    "zh": dict(
        ci_title="四套测试集前 50 题的基线",
        ci_sub="圆点为准确率，线段为 95% 置信区间",
        think="思考", direct="直接回答",
        cleaning_title="训练数据清理",
        cleaning_sub="浅色为官方训练集原始条数，深色为清理后保留的条数",
        cleaning_kept=lambda kept, removed: f"{kept:,}（删除 {removed}）",
        cleaning_footer="清理后抽取 9,000 道训练题和 1,000 道验证题",
        decision_base="原版模型基线：思考 vs 直接回答",
        decision_cards=[
            ("差距 ≥ 3 个百分点", ["训练直接回答，", "追上思考模式"]),
            ("差距更小，思考仍可提升", ["训练思考模式"]),
            ("准确率已无提升空间", ["目标改为长度：", "用更少 token 答对同样多的题"]),
        ],
        budget_title=lambda total: f"H200 GPU 小时分配（合计 {total} 小时）",
        budget_sub="基线之后的全部训练与比较预算",
        budget_names=["采样和 SFT", "异步 GRPO", "比较", "预留 25%"],
        budget_footer="约 $362–$559（按 Lium 价格）。任一阶段未通过检查即停止花费。",
    ),
    "en": dict(
        ci_title="Baseline on the first 50 problems per benchmark",
        ci_sub="Dots: accuracy. Bars: 95% confidence interval.",
        think="Thinking", direct="Direct answer",
        cleaning_title="Training data after cleaning",
        cleaning_sub="Light: original official rows. Dark: rows kept. (-n) = rows removed.",
        cleaning_kept=lambda kept, removed: f"{kept:,} (-{removed})",
        cleaning_footer="From what remains: 9,000 training and 1,000 validation problems",
        decision_base="Baseline: thinking vs direct answer",
        decision_cards=[
            ("Gap of 3 points or more", ["Train direct answers", "to catch up with thinking"]),
            ("Small gap, room to grow", ["Train thinking mode"]),
            ("No room left to improve", ["Optimize length:", "same accuracy, fewer tokens"]),
        ],
        budget_title=lambda total: f"H200 GPU hours by stage ({total} h total)",
        budget_sub="Full training and comparison budget after the baseline",
        budget_names=["Sampling & SFT", "Async GRPO", "Comparison", "Reserve 25%"],
        budget_footer="About $362–$559 at Lium prices. Stop spending if any stage fails its check.",
    ),
}


class Svg:
    def __init__(self, w, h, t):
        self.w, self.h, self.t = w, h, t
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=14, color=None, weight=400, anchor="start"):
        c = color or self.t["fg"]
        self.add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{c}" text-anchor="{anchor}">{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, rx=10, stroke=None, sw=1.5):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}/>')

    def line(self, x1, y1, x2, y2, color, sw=1.5):
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"/>')

    def path(self, d, color, sw=1.8, marker=None):
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                 f'stroke-linejoin="round" stroke-linecap="round"{m}/>')

    def circle(self, x, y, r, fill):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"/>')

    def arrow_marker(self, mid, color):
        self.add(f'<defs><marker id="{mid}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto">'
                 f'<path d="M0,0 L9,4.5 L0,9 z" fill="{color}"/></marker></defs>')

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}" role="img">\n' + "\n".join(self.parts) + "\n</svg>\n")


def header(s, title, subtitle):
    s.text(28, 40, title, size=19, weight=700)
    s.text(28, 62, subtitle, size=13, color=s.t["muted"])


# 1. Baseline: accuracy with 95% CI, thinking vs direct, per benchmark ------------------------
BASELINE = [
    # name, (think acc, lo, hi), (direct acc, lo, hi)
    ("GSM8K", (96.0, 86.5, 98.9), (100.0, 92.9, 100.0)),
    ("MATH-500", (98.0, 89.5, 99.6), (96.0, 86.5, 98.9)),
    ("ARC-Challenge", (100.0, 92.9, 100.0), (100.0, 92.9, 100.0)),
    ("LogiQA", (86.0, 73.8, 93.0), (76.0, 62.6, 85.7)),
]


def ci_figure(t, L):
    s = Svg(780, 420, t)
    header(s, L["ci_title"], L["ci_sub"])
    s.circle(560, 36, 6, t["a"])
    s.text(572, 41, L["think"], size=13)
    s.circle(640, 36, 6, t["b"])
    s.text(652, 41, L["direct"], size=13)

    x0, x1 = 210, 700  # 60% .. 100%

    def X(p):
        return x0 + (p - 60) / 40 * (x1 - x0)

    top, bottom = 90, 370
    for tick in (60, 70, 80, 90, 100):
        s.line(X(tick), top, X(tick), bottom, t["grid"], sw=1)
        s.text(X(tick), bottom + 22, f"{tick}%", size=12, color=t["muted"], anchor="middle")

    for i, (name, think, direct) in enumerate(BASELINE):
        yc = 118 + i * 68
        if i:
            s.line(28, yc - 34, x1 + 40, yc - 34, t["grid"], sw=1)
        s.text(28, yc + 5, name, size=15, weight=600)
        for dy, (color, (p, lo, hi)) in ((-13, (t["a"], think)), (13, (t["b"], direct))):
            y = yc + dy
            s.line(X(lo), y, X(hi), y, color, sw=3)
            s.line(X(lo), y - 5, X(lo), y + 5, color, sw=2)
            s.line(X(hi), y - 5, X(hi), y + 5, color, sw=2)
            s.circle(X(p), y, 5.5, color)
            s.text(X(hi) + 12, y + 4, f"{p:.1f}%", size=12, color=t["muted"])
    return s.render()


# 2. Data cleaning: raw vs kept training rows ------------------------------------------------
CLEANING = [
    ("GSM8K", 7473, 7469),
    ("MATH", 7500, 7316),
    ("ARC-Challenge", 1119, 1109),
    ("LogiQA", 7376, 7327),
]


def cleaning_figure(t, L):
    s = Svg(780, 340, t)
    header(s, L["cleaning_title"], L["cleaning_sub"])
    x0, full = 190, 440
    scale = full / 7500
    for i, (name, raw, kept) in enumerate(CLEANING):
        y = 104 + i * 50
        s.text(28, y + 18, name, size=15, weight=600)
        s.rect(x0, y, raw * scale, 28, t["raw"], rx=6)
        s.rect(x0, y, kept * scale, 28, t["a"], rx=6)
        s.text(x0 + raw * scale + 12, y + 19, L["cleaning_kept"](kept, raw - kept), size=13, color=t["muted"])
    s.text(28, 318, L["cleaning_footer"], size=13, color=t["muted"])
    return s.render()


# 3. Decision rule: how the baseline picks the training target --------------------------------
TRUNK = {140: "M390,78 V128 H140 V182", 390: "M390,78 V182", 640: "M390,78 V128 H640 V182"}
CARD_COLORS = ["a", "b", "c"]


def decision_figure(t, L):
    s = Svg(780, 380, t)
    s.arrow_marker("ah", t["muted"])
    s.rect(240, 22, 300, 56, "none", rx=14, stroke=t["a"], sw=2)
    s.text(390, 56, L["decision_base"], size=15, weight=600, anchor="middle")

    for (cond, body), key, cx in zip(L["decision_cards"], CARD_COLORS, (140, 390, 640)):
        s.path(TRUNK[cx], t["muted"], sw=1.6, marker="ah")
    for (cond, body), key, cx in zip(L["decision_cards"], CARD_COLORS, (140, 390, 640)):
        color = t[key]
        x = cx - 115
        s.rect(x, 190, 230, 172, t["card"], rx=14, stroke=t["border"], sw=1.2)
        s.rect(x + 16, 190, 198, 5, color, rx=2.5)
        s.text(x + 16, 228, cond, size=14, weight=700, color=color)
        for j, line in enumerate(body):
            s.text(x + 16, 274 + j * 24, line, size=13, color=t["fg"])
    return s.render()


# 4. Budget: where the 97 H200 hours go ------------------------------------------------------
BUDGET = [(21, "a"), (42, "b"), (15, "c"), (19, "d")]


def budget_figure(t, L):
    s = Svg(780, 250, t)
    total = sum(h for h, _ in BUDGET)
    header(s, L["budget_title"](total), L["budget_sub"])
    x0, width = 28, 724
    scale = width / total
    y, h = 120, 56
    x = x0
    for name, (hours, key) in zip(L["budget_names"], BUDGET):
        w = hours * scale
        s.rect(x, y, w, h, t[key], rx=0)
        s.text(x + w / 2, y + 34, f"{hours} h · {hours / total:.0%}", size=13, weight=600,
               color=t["on"], anchor="middle")
        s.text(x + w / 2, y - 12, name, size=13, color=t["muted"], anchor="middle")
        x += w
    s.text(28, 220, L["budget_footer"], size=13, color=t["muted"])
    return s.render()


FIGURES = {
    "ci": ci_figure,
    "cleaning": cleaning_figure,
    "decision": decision_figure,
    "budget": budget_figure,
}

for name, fn in FIGURES.items():
    for lang, labels in LABELS.items():
        infix = "" if lang == "zh" else f"{lang}-"
        for theme, colors in THEMES.items():
            path = OUT / f"{name}-{infix}{theme}.svg"
            path.write_text(fn(colors, labels), encoding="utf-8")
            print(f"wrote {path}")
