"""README images from real, redistributable CT: TCIA HCC-TACE-Seg (CC BY 4.0).

Usage: python tools/readme/render_public.py <publicdemo dir> [hero,gif,compare,viewer,chart]
<publicdemo dir> is the output of jobs/submit_publicdemo.ps1: metrics.json, bundle/ and cases/<id>_<pre|post>/.
Needs numpy, scipy, nibabel, Pillow, playwright (uses the installed Microsoft Edge).
"""
import base64
import io
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_charts  # noqa: E402  (SVG helpers, same colours as the other charts)
from mesh import surface_nets  # noqa: E402

SRC = Path(sys.argv[1])
OUT = ROOT / "docs" / "images"
METRICS = json.loads((SRC / "metrics.json").read_text(encoding="utf-8"))
BY_ID = {r["patient"]: r for r in METRICS["records"]}
RENDER_JS = (ROOT / "tools" / "readme" / "render.js").read_text(encoding="utf-8")
HERO, SECOND = "HCC_004", "HCC_007"  # selected examples (high Dice); every case is listed in the chart
CREDIT = "영상: TCIA HCC-TACE-Seg (CC BY 4.0) · 창 조정과 마스크 표시를 더함"

CSS = """
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI','Malgun Gothic',system-ui,sans-serif;color:#F4EFFF;background:#0D0718;overflow:hidden}
.bg{position:relative;width:100vw;height:100vh;background:
 radial-gradient(60% 75% at 72% 48%,rgba(144,70,255,.28),transparent 70%),
 radial-gradient(40% 50% at 8% 100%,rgba(144,70,255,.18),transparent 70%),
 linear-gradient(135deg,#0D0718 0%,#140A28 55%,#1A0D36 100%)}
canvas{position:absolute;display:block}
img{display:block}
.pill{display:inline-block;border:1px solid rgba(180,138,255,.55);background:rgba(144,70,255,.18);color:#D9C6FF;border-radius:999px;font-weight:600}
.note{position:absolute;color:#A996D6;font-size:13px}
"""
BONE_STYLE = {"bones": {"alpha": 0.20}, "body": {"alpha": 0.07}, "liver": {"alpha": 0.50}, "pancreas": {"alpha": 0.55}}


def load(path):
    img = nib.as_closest_canonical(nib.load(str(path)))
    return np.asanyarray(img.dataobj), np.array(img.header.get_zooms()[:3], float), img.affine


def largest(mask):
    lab, n = ndimage.label(mask)
    if n < 2:
        return mask
    return lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))


def scene_for(pid, when, scene):
    """Add meshes of one scan (from the 2.5 mm bundle) to the scene; returns the liver centre in world mm."""
    n = 1 if when == "pre" else 2
    b = SRC / "bundle"
    ct, sp, aff = load(b / f"{pid}_V{n}_ct.nii.gz")
    organ, _, _ = load(b / f"{pid}_V{n}_organ.nii.gz")
    lesion, _, _ = load(b / f"{pid}_V{n}_t4l.nii.gz")
    origin = aff[:3, 3]
    body = largest(ndimage.binary_opening(ct > -350, iterations=2))
    body = np.stack([ndimage.binary_fill_holes(body[:, :, k]) for k in range(body.shape[2])], axis=2)
    core = ndimage.binary_erosion(body, iterations=3)
    bones = (ct > 230) & core & ~ndimage.binary_dilation(organ > 0, iterations=4)
    # oral contrast in the bowel is as bright as bone: keep only the body wall (ribs) and the area around the spine
    depth = ndimage.distance_transform_edt(body, sampling=sp)
    ix, iy, _ = np.indices(ct.shape)
    bx, by = np.argwhere(body)[:, :2].mean(0)
    spine = (np.abs(ix - bx) * sp[0] < 55) & ((iy - by) * sp[1] < -25)  # +y is anterior
    bones &= (depth < 35) | spine
    lab, num = ndimage.label(bones)
    if num:
        sizes = np.bincount(lab.ravel())
        bones = sizes[lab] >= 120
        bones &= lab > 0
    liver = largest(organ == 1)
    parts = {"body": (body, 3), "bones": (bones, 1), "liver": (liver, 2), "pancreas": (organ == 2, 2)}
    for name, (mask, rounds) in parts.items():
        scene["static"][f"{when}:{name}"] = surface_nets(mask, sp, origin, rounds)
    scene["visits"][when] = {"lesions": [{"new": False, **surface_nets(lesion == 1, sp, origin, 1, 0.45)}]}
    return (np.argwhere(liver).mean(0) * sp + origin).tolist()


def parts_for(when):
    return [f"{when}:{n}" for n in ("body", "bones", "liver", "pancreas")] + ["lesions"]


def view(a, k):
    return a[::-1, ::-1, k].T  # axial, radiological orientation


def slice_image(pid, when, show, size=380, lo=-75, hi=235):
    """Axial slice with the largest lesion, cropped to the body. show: subset of {'expert', 'model'}."""
    d = SRC / "cases" / f"{pid}_{when}"
    ct, _, _ = load(d / "ct.nii.gz")
    pred, _, _ = load(d / "t4lpp.nii.gz")
    expert = load(d / "expert.nii.gz")[0] if (d / "expert.nii.gz").exists() else None
    ref = expert > 0 if expert is not None else pred == 1
    k = int(np.argmax(ref.sum((0, 1))))
    g = np.clip((view(ct, k).astype(float) - lo) / (hi - lo), 0, 1) * 255
    rgb = np.stack([g] * 3, -1)
    if "model" in show:
        m = view(pred, k) == 1
        rgb[m] = rgb[m] * 0.55 + np.array([144, 70, 255]) * 0.45
        rgb[m & ~ndimage.binary_erosion(m, iterations=2)] = [196, 148, 255]
    if "expert" in show and expert is not None:
        m = view(expert, k) > 0
        rgb[m & ~ndimage.binary_erosion(m, iterations=2)] = [255, 190, 40]
    body = largest(ndimage.binary_opening(view(ct, k) > -350, iterations=4))
    rows, cols = np.where(body)
    cy, cx = (rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2
    half = max(rows.max() - rows.min(), cols.max() - cols.min()) / 2 + 6
    rgb[~ndimage.binary_dilation(body, iterations=3)] = 0  # drop the scanner table
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return Image.fromarray(rgb.astype(np.uint8)).crop(box).resize((size, size), Image.LANCZOS)


def data_uri(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def new_page(browser, w, h, scale, body, scene=None):
    page = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale).new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.set_content(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}<script>{RENDER_JS}</script></body></html>")
    if scene is not None:
        page.evaluate("s => { window.SCENE = s; }", scene)
    return page


def draw(page, canvas_id, opts):
    page.evaluate("([id, o]) => window.Phantom.render(document.getElementById(id), window.SCENE, o)", [canvas_id, opts])


def shot(page, width):
    img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    return img if img.width == width else img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)


def hero(browser):
    scene = {"static": {}, "visits": {}}
    target = scene_for(HERO, "pre", scene)
    m = BY_ID[HERO]["pre"]["metrics"]
    chips = [("간 종양 Dice", "0.759"), ("췌장 종양 Dice", "0.553"), ("간 · 다음 방문 PD AUROC", "0.69")]
    chip_html = "".join(
        f"<div style='border:1px solid rgba(180,138,255,.35);background:rgba(255,255,255,.045);border-radius:14px;padding:13px 18px'>"
        f"<div style='font-size:32px;font-weight:700;color:#C7A6FF;line-height:1.1'>{v}</div>"
        f"<div style='font-size:13px;color:#C9BCE8;margin-top:4px'>{k}</div></div>" for k, v in chips)
    inset = data_uri(slice_image(HERO, "pre", {"expert", "model"}, 500))
    body = f"""<div class='bg'>
<canvas id='c' style='left:640px;top:0;width:700px;height:680px'></canvas>
<div style='position:absolute;right:34px;top:178px;width:290px'>
 <img src='{inset}' style='width:290px;height:290px;border-radius:14px;border:1px solid rgba(180,138,255,.5)'>
 <div style='font-size:14px;color:#D9C6FF;margin-top:10px;text-align:center'><span style='color:#FFBE28'>━</span> 전문가&nbsp;&nbsp;<span style='color:#A970FF'>■</span> 모델(T4L) · Dice {m['dice_t4lpp']:.2f}</div></div>
<div style='position:absolute;left:64px;top:96px;width:620px'>
 <span class='pill' style='font-size:14px;padding:7px 15px'>SKKU × AWS AIEX · P3 Team 03 · Medical Imaging</span>
 <div style='font-size:60px;font-weight:800;line-height:1.15;margin-top:28px;letter-spacing:-1.5px'>간·췌장 종양<br><span style='color:#A970FF'>3D 추적</span>과 진행 예측</div>
 <div style='font-size:18px;color:#C9BCE8;margin-top:20px'>종단 CT에서 종양을 찾고, 변화를 재고, 다음 방문을 내다봅니다</div>
 <div style='display:flex;gap:12px;margin-top:36px'>{chip_html}</div>
 <div style='font-size:12.5px;color:#8F7DBE;margin-top:12px'>수치: CancerVerse 테스트 환자 196명 기준</div>
</div>
<div class='note' style='left:64px;bottom:20px'>실제 CT · {CREDIT} · 환자 {HERO}</div></div>"""
    page = new_page(browser, 1600, 680, 2, body, scene)
    draw(page, "c", {"yaw": -24, "pitch": 12, "dist": 960, "target": target, "parts": parts_for("pre"), "visit": "pre", "style": BONE_STYLE})
    time.sleep(0.6)
    shot(page, 1600).save(OUT / "hero.png", optimize=True)
    assert not page.errors, page.errors
    page.context.close()


def rotate_gif(browser):
    scene = {"static": {}, "visits": {}}
    targets = {w: scene_for(HERO, w, scene) for w in ("pre", "post")}
    r = BY_ID[HERO]
    labels = {"pre": ("색전술 전", f"모델 병변 {r['pre']['metrics']['t4lpp_ml']:.0f} mL · 전문가와 Dice {r['pre']['metrics']['dice_t4lpp']:.2f}"),
              "post": (f"{r['interval_days']}일 후", f"모델 병변 {r['post']['metrics']['t4lpp_ml']:.0f} mL · 시술 후 정답 라벨 없음")}
    body = f"""<div class='bg'><canvas id='c' style='left:0;top:0;width:800px;height:560px'></canvas>
<div id='lab' style='position:absolute;left:24px;top:20px'></div>
<div class='note' style='left:24px;bottom:14px'>실제 CT · TCIA HCC-TACE-Seg (CC BY 4.0) · {HERO}</div></div>"""
    page = new_page(browser, 800, 560, 1.5, body, scene)
    frames, n = [], 60
    for f in range(n):
        when = "pre" if f < n // 2 else "post"
        title, sub = labels[when]
        page.evaluate("h => { document.getElementById('lab').innerHTML = h; }",
                      f"<div style='font-size:24px;font-weight:800'>{title}</div><div style='font-size:15px;color:#D9C6FF;margin-top:4px'>{sub}</div>")
        phase = 2 * math.pi * (f % (n // 2)) / (n // 2)
        draw(page, "c", {"yaw": 42 * math.sin(phase), "pitch": 12, "dist": 900, "target": targets[when], "parts": parts_for(when),
                         "visit": when, "style": BONE_STYLE})
        frames.append(shot(page, 800))
    assert not page.errors, page.errors
    page.context.close()
    sheet = Image.new("RGB", (800, 560 * 4))
    for i, k in enumerate((n // 8, 5 * n // 8, 7 * n // 8)):
        sheet.paste(frames[k], (0, 560 * i))
    for x in range(800):  # keep the few lesion pixels from being merged away in the shared palette
        s = 0.25 + 1.05 * x / 799
        for row, rgb in enumerate(((255, 179, 41), (240, 150, 40), (144, 70, 255), (240, 234, 255))):
            col = tuple(min(255, int(c * s + max(0.0, s - 1) * 255 * 0.8)) for c in rgb)
            sheet.paste(col, (x, 560 * 3 + row * 140, x + 1, 560 * 3 + (row + 1) * 140))
    palette = sheet.quantize(colors=256, method=Image.MEDIANCUT)
    q = [fr.quantize(palette=palette, dither=Image.NONE) for fr in frames]
    q[0].save(OUT / "demo.gif", save_all=True, append_images=q[1:], duration=115, loop=0, optimize=True, disposal=1)


def compare(browser):
    cols = [("pre", set(), "색전술 전 CT"), ("pre", {"expert"}, "전문가"), ("pre", {"expert", "model"}, "모델(T4L) + 전문가"),
            ("post", {"model"}, "시술 후 · 모델(T4L)")]
    rows = ""
    for j, pid in enumerate((HERO, SECOND)):
        r = BY_ID[pid]
        cells = "".join(f"<img src='{data_uri(slice_image(pid, w, show, 372))}' style='position:absolute;left:{24 + i * 390}px;top:{104 + j * 430}px;border-radius:12px'>"
                        for i, (w, show, _) in enumerate(cols))
        pm = r["pre"]["metrics"]
        info = (f"<div style='position:absolute;left:24px;top:{484 + j * 430}px;font-size:16px;color:#C9BCE8'>"
                f"<b style='color:#F4EFFF'>{pid}</b> · 전문가 {pm['expert_ml']:.0f} mL · 모델 {pm['t4lpp_ml']:.0f} mL · "
                f"<b style='color:#C7A6FF'>Dice {pm['dice_t4lpp']:.2f}</b> · 시술 후({r['interval_days']}일) 모델 {r['post']['metrics']['t4lpp_ml']:.0f} mL</div>")
        rows += cells + info
    heads = "".join(f"<div style='position:absolute;left:{24 + i * 390}px;top:74px;width:372px;text-align:center;font-size:16px;font-weight:700;color:#D9C6FF'>{c[2]}</div>"
                    for i, c in enumerate(cols))
    body = f"""<div class='bg'>
<div style='position:absolute;left:24px;top:22px;font-size:27px;font-weight:800'>실제 CT에서 본 분할 결과</div>
<div style='position:absolute;right:24px;top:32px;font-size:15px;color:#C9BCE8'><span style='color:#FFBE28'>━</span> 전문가 윤곽&nbsp;&nbsp;<span style='color:#A970FF'>■</span> 모델 · 15명 중 Dice가 높은 2명을 고른 예시</div>
{heads}{rows}
<div class='note' style='left:24px;bottom:12px'>{CREDIT} · 시술 후 CT에는 정답 라벨이 없음</div></div>"""
    page = new_page(browser, 1600, 990, 1, body)
    time.sleep(0.5)
    shot(page, 1600).save(OUT / "compare.png", optimize=True)
    page.context.close()


def viewer_shot(browser):
    vdir = ROOT / "build" / "publicviewer"
    if vdir.exists():
        shutil.rmtree(vdir)
    shutil.copytree(ROOT / "web", vdir, ignore=shutil.ignore_patterns("data"))
    shutil.copytree(SRC / "bundle", vdir / "data")
    data = json.loads((vdir / "data" / "data.json").read_text(encoding="utf-8"))
    for p in data["patients"]:
        p["cohort"] = "HCC"
    (vdir / "data" / "data.json").write_text(json.dumps(data), encoding="utf-8")
    server = subprocess.Popen([sys.executable, "-m", "http.server", "8765", "--bind", "127.0.0.1", "--directory", str(vdir)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        page = browser.new_context(viewport={"width": 1600, "height": 940}).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:8765/?p={HERO}&pair=1&clip=1&win=abd", wait_until="load")
        page.wait_for_selector('body[data-ready="1"]', state="attached", timeout=150000)  # the viewer CSP forbids eval
        time.sleep(8)
        page.screenshot(path=str(OUT / "viewer.png"))
        print("viewer status:", page.inner_text("#status") or "ok", "errors:", errors)
        page.context.close()
    finally:
        server.terminate()


def chart():
    """Every processed patient, in id order: T4L vs the pretrained model as released."""
    recs = METRICS["records"]
    n = len(recs)
    mc = make_charts
    pm = [r["pre"]["metrics"] for r in recs]
    med = METRICS["summary_pre"]["dice_t4lpp"]["median"]
    med1 = METRICS["summary_pre"]["dice_t1_pretrained"]["median"]
    p = [mc.txt(36, 42, "공개 데이터 HCC-TACE-Seg에서의 간 종양 Dice (색전술 전 CT)", 20, weight=700),
         mc.txt(36, 64, f"환자 ID 순 첫 {n}명 전체 · 중앙값: 우리 모델 T4L {med:.2f}, 사전학습 모델 그대로 {med1:.2f}", 13, mc.MUTED)]
    x0, y0, w, h = 70, 92, 1100, 200
    for v in (0.0, 0.5, 1.0):
        y = y0 + h * (1 - v)
        p.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="{mc.LINE}"/>')
        p.append(mc.txt(x0 - 10, y + 4, f"{v:.1f}", 12, mc.MUTED, "end"))
    step = w / n
    for i, r in enumerate(recs):
        x = x0 + i * step + step / 2
        hi = r["patient"] in (HERO, SECOND)
        for dx, val, color in ((-22, pm[i]["dice_t1_pretrained"] or 0, mc.BAR), (1, pm[i]["dice_t4lpp"] or 0, mc.HI)):
            bh = max(h * val, 1.5)
            p.append(f'<rect x="{x + dx:.1f}" y="{y0 + h - bh:.1f}" width="21" height="{bh:.1f}" rx="3" fill="{color}"/>')
        p.append(mc.txt(x + 11.5, y0 + h - h * (pm[i]["dice_t4lpp"] or 0) - 6, f"{pm[i]['dice_t4lpp'] or 0:.2f}", 11, mc.HI2, "middle", 700 if hi else 400))
        p.append(mc.txt(x, y0 + h + 18, r["patient"][4:], 12, mc.FG if hi else mc.MUTED, "middle", 700 if hi else 400))
    p.append(f'<rect x="{x0}" y="{y0 + h + 30}" width="12" height="12" rx="3" fill="{mc.HI}"/>')
    p.append(mc.txt(x0 + 18, y0 + h + 41, "T4L (+후처리)", 12, mc.FG))
    p.append(f'<rect x="{x0 + 130}" y="{y0 + h + 30}" width="12" height="12" rx="3" fill="{mc.BAR}"/>')
    p.append(mc.txt(x0 + 148, y0 + h + 41, "AtlasNet-Tumors 그대로", 12, mc.MUTED))
    p.append(mc.txt(x0 + w, y0 + h + 41, "굵은 글씨 = 위 이미지에 쓴 예시 · 아래 숫자는 환자 번호", 12, mc.MUTED, "end"))
    mc.svg("chart_public.svg", 1200, 348, p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = set((sys.argv[2] if len(sys.argv) > 2 else "hero,gif,compare,viewer,chart").split(","))
    if "chart" in only:
        chart()
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="msedge", headless=True,
                                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        for name, fn in (("hero", hero), ("compare", compare), ("gif", rotate_gif), ("viewer", viewer_shot)):
            if name in only:
                t0 = time.time()
                fn(br)
                print(name, f"{time.time() - t0:.0f}s", flush=True)
        br.close()
    print("PUBLIC_RENDER_DONE")
