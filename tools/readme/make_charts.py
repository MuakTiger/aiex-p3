"""Draw the README charts (SVG) from docs/results_tables.md, so the numbers are never typed twice.

Usage: python tools/readme/make_charts.py      (standard library only)
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "docs" / "results_tables.md").read_text(encoding="utf-8")
OUT = ROOT / "docs" / "images"
BG, LINE, FG, MUTED = "#160B2C", "#3A2A68", "#F1ECFF", "#A99BCE"
BAR, HI, HI2 = "#57429A", "#9046FF", "#C3A2FF"


def table(heading):
    """Rows (list of cell strings, bold marks removed) of the first table under a heading that starts with `heading`."""
    start = TEXT.index("\n### " + heading)
    rows = []
    for line in TEXT[start + 1:].split("\n")[1:]:
        if line.startswith("|"):
            rows.append([c.strip().replace("**", "") for c in line.strip("|").split("|")])
        elif rows:
            break
    return {r[0]: r for r in rows[2:]}


def num_ci(cell):
    m = re.match(r"([\d.]+)(?:\s*\[([\d.]+),\s*([\d.]+)\])?", cell)
    v = float(m.group(1))
    return (v, float(m.group(2)), float(m.group(3))) if m.group(2) else (v, None, None)


def txt(x, y, s, size=14, fill=FG, anchor="start", weight=400):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def svg(name, w, h, parts):
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">'
            f'<rect width="{w}" height="{h}" rx="18" fill="{BG}"/>')
    (OUT / name).write_text(head + "".join(parts) + "</svg>\n", encoding="utf-8")


def bars(x0, title, sub, items):
    p = [txt(x0, 42, title, 20, weight=700), txt(x0, 64, sub, 13, MUTED)]
    for i, (label, value, hi) in enumerate(items):
        y = 86 + i * 36
        bw = 330 * value / 0.85
        p.append(txt(x0, y + 15, label, 14, FG if hi else MUTED, weight=700 if hi else 400))
        p.append(f'<rect x="{x0 + 150}" y="{y}" width="330" height="20" rx="6" fill="#ffffff" opacity="0.05"/>')
        p.append(f'<rect x="{x0 + 150}" y="{y}" width="{bw:.1f}" height="20" rx="6" fill="{HI if hi else BAR}"/>')
        p.append(txt(x0 + 540, y + 15, f"{value:.3f}", 14, HI2 if hi else MUTED, "end", 700 if hi else 400))
    return p


def seg_chart():
    liver, pan = table("간 종양 분할"), table("췌장 종양 분할")
    pick = lambda t, rows: [(label, float(t[key][2]), key == "T4L") for label, key in rows]
    left = pick(liver, [("T1 사전학습 그대로", "T1"), ("T2 처음부터 100ep", "T2"), ("T3 미세조정 100ep", "T3"),
                        ("R1 RepConTUR", "R1"), ("T2L 처음부터 500ep", "T2L"), ("T3L 미세조정 500ep", "T3L"),
                        ("T4L 간+췌장 500ep", "T4L")])
    right = pick(pan, [("T1 사전학습 그대로", "T1"), ("T4 간+췌장 100ep", "T4"), ("R2 RepConTUR+판독문", "R2"),
                       ("R1 RepConTUR", "R1"), ("T4L 간+췌장 500ep", "T4L")])
    p = bars(36, "간 종양 Dice", "테스트 병변 스캔 260개 평균", left)
    p += bars(628, "췌장 종양 Dice", "테스트 병변 스캔 79개 평균", right)
    p.append(f'<line x1="602" y1="30" x2="602" y2="330" stroke="{LINE}"/>')
    svg("chart_seg.svg", 1200, 348, p)


def forest(x0, title, sub, rows, best):
    lo, hi = 0.35, 1.0
    ax = lambda v: x0 + 170 + 300 * (min(max(v, lo), hi) - lo) / (hi - lo)
    p = [txt(x0, 42, title, 20, weight=700), txt(x0, 64, sub, 13, MUTED)]
    bottom = 88 + len(rows) * 36
    for v in (0.5, 0.7, 0.9):
        dash = ' stroke-dasharray="4 5"' if v == 0.5 else ""
        p.append(f'<line x1="{ax(v):.1f}" y1="80" x2="{ax(v):.1f}" y2="{bottom}" stroke="{LINE}"{dash}/>')
        p.append(txt(ax(v), bottom + 20, f"{v:.1f}", 12, MUTED, "middle"))
    for i, (label, (v, a, b)) in enumerate(rows):
        y = 98 + i * 36
        on = i == best
        color = HI2 if on else "#8C78C8"
        p.append(txt(x0, y + 5, label, 14, FG if on else MUTED, weight=700 if on else 400))
        p.append(f'<line x1="{ax(a):.1f}" y1="{y}" x2="{ax(b):.1f}" y2="{y}" stroke="{HI if on else BAR}" stroke-width="4" stroke-linecap="round"/>')
        p.append(f'<circle cx="{ax(v):.1f}" cy="{y}" r="7" fill="{color}"/>')
        p.append(txt(x0 + 540, y + 5, f"{v:.3f}", 14, color, "end", 700 if on else 400))
    return p


def pred_chart():
    keys = [("병변 크기·변화", "G1"), ("+ 밝기·질감", "G1+G2"), ("+ 임상 정보", "G1+G2+G3"),
            ("+ 판독문 키워드", "G1+G2+G3+G4"), ("+ 판독문 LLM", "G1+G2+G3+G4llm"), ("+ 판독문 임베딩", "G1+G2+G3+G4emb")]
    p = []
    for x0, organ, sub, best in ((36, "간", "테스트 방문 쌍 167개 · 95% 신뢰구간", 1), (628, "췌장", "테스트 방문 쌍 37개 · 95% 신뢰구간", 5)):
        t = table(f"다음 방문 PD 예측: {organ}")
        p += forest(x0, f"{organ} 다음 방문 진행 예측 AUROC", sub, [(a, num_ci(t[k][2])) for a, k in keys], best)
    p.append(f'<line x1="602" y1="30" x2="602" y2="310" stroke="{LINE}"/>')
    svg("chart_pred.svg", 1200, 340, p)


def exp5_chart():
    t = table("실험 5")
    rows = [("전문가가 그린 마스크", "전문가 마스크", True), ("T3L+pp 자동 마스크", "T3L+pp 자동 마스크", False),
            ("R1+pp 자동 마스크", "R1+pp 자동 마스크 (RepConTUR, 수정 후)", False),
            ("T2 자동 마스크", "T2 자동 마스크 (후처리 없음)", False)]
    p = [txt(36, 42, "분할이 흔들리면 예측도 흔들린다", 20, weight=700),
         txt(36, 64, "같은 예측 모델에 마스크만 바꿔 넣은 결과 (간, 테스트 방문 쌍 167개, AUROC)", 13, MUTED)]
    for i, (label, key, hi) in enumerate(rows):
        v = num_ci(t[key][1])[0]
        y = 86 + i * 36
        p.append(txt(36, y + 15, label, 14, FG if hi else MUTED, weight=700 if hi else 400))
        p.append(f'<rect x="250" y="{y}" width="860" height="20" rx="6" fill="#ffffff" opacity="0.05"/>')
        p.append(f'<rect x="250" y="{y}" width="{860 * v / 0.8:.1f}" height="20" rx="6" fill="{HI if hi else BAR}"/>')
        p.append(txt(1164, y + 15, f"{v:.3f}", 14, HI2 if hi else MUTED, "end", 700 if hi else 400))
    x = 250 + 860 * 0.5 / 0.8
    p.append(f'<line x1="{x:.1f}" y1="80" x2="{x:.1f}" y2="228" stroke="{MUTED}" stroke-dasharray="4 5"/>')
    p.append(txt(x, 246, "0.5 = 우연 수준", 12, MUTED, "middle"))
    svg("chart_exp5.svg", 1200, 262, p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seg_chart()
    pred_chart()
    exp5_chart()
    print("wrote", sorted(f.name for f in OUT.glob("*.svg")))
