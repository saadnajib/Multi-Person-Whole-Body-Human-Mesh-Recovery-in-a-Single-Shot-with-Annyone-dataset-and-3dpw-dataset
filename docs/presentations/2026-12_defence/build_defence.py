"""Build the master's thesis defence deck on top of the author's final supervisor presentation.

Run from anywhere:   python3 docs/presentations/2026-12_defence/build_defence.py [--pdf]

Base deck (never modified):  source/final_supervisor_presentation.pptx  (the author's own look: master, theme,
                             slides, rehearsed speaker notes and the embedded walking video)
Content and edits:           slide_content.json  (talk order; for each kept slide the exact edits, for each new
                             slide its elements; speaker notes; the source of every number on every slide)
Other inputs:                docs/thesis/thesis_draft_2026-11-13.pdf (submitted thesis: figure crops and number check),
                             docs/thesis/numbers*.tex, docs/thesis/data/*, docs/thesis/figures/img/*
Outputs (this folder):       Najib_defence.pptx, figures/*.png|jpg, Speaker_notes.md, README.md, validation.txt;
                             with --pdf also Najib_defence.pdf (soffice --headless --convert-to pdf)
The build is deterministic and re-runnable: it always starts again from the unchanged base deck.
"""
from pathlib import Path
import copy, csv, json, re, shutil, subprocess, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
THESIS = REPO / "docs/thesis"
IMG = THESIS / "figures/img"
PDF_SUBMITTED = THESIS / "thesis_draft_2026-11-13.pdf"
BASE = HERE / "source/final_supervisor_presentation.pptx"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
CONTENT = json.loads((HERE / "slide_content.json").read_text(encoding="utf-8"))

# The base deck's visual language (read from its slide XML): Aptos text, navy 142D45, ink 20374B, teal 087F8C,
# muted 526779, white rounded cards (corner 0.12), tables with a navy header row and FFFFFF / E6EFF3 rows.
FONT = "Aptos"
NAVY, INK, TEAL, MUTED, WHITE, ROW2 = "142D45", "20374B", "087F8C", "526779", "FFFFFF", "E6EFF3"
TAG = "B34700"                     # frame of the box tagged "Result obtained after submission"
HILITE = "D5ECEE"                  # highlighted table row (light teal)
C_TEACHER, C_STUDENT, C_GREEN, C_GREY = "#0072B2", "#D55E00", "#009E73", "#555555"

# chart font: Inter (what LibreOffice shows for Aptos here), else Carlito, else DejaVu Sans
for d in ("/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/crosextra"):
    for f in sorted(Path(d).glob("*.[ot]tf")) if Path(d).exists() else []:
        if f.stem in ("Inter-Regular", "Inter-Bold", "Carlito-Regular", "Carlito-Bold"):
            font_manager.fontManager.addfont(str(f))
_names = {f.name for f in font_manager.fontManager.ttflist}
CHART_FONT = "Inter" if "Inter" in _names else ("Carlito" if "Carlito" in _names else "DejaVu Sans")
plt.rcParams.update({"font.family": CHART_FONT, "font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#444444", "savefig.dpi": 200})
INK_HEX = "#" + INK

prs = Presentation(str(BASE))
SRC = list(prs.slides)                       # the author's slides, numbered from 1 as in the base deck
LAYOUT = {l.name: l for l in prs.slide_layouts}
IMAGES_USED = []                             # (slide id, path, note)
CHART_INFO = {}


def rgb(s):
    return RGBColor.from_string(s)


# ---------------------------------------------------------------- primitive shapes in the base deck's style
def _runs(p, text, size, color, bold):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if not part:
            continue
        r = p.add_run()
        b = part.startswith("**")
        r.text = part[2:-2] if b else part
        f = r.font
        f.name = FONT; f.size = Pt(size); f.bold = bold or b; f.color.rgb = rgb(color)


def add_text(s, text, x, y, w, h, size=18, color=INK, bold=False, align="l", name=None, space=6, anchor=None):
    lines = text if isinstance(text, list) else [text]
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(22860)   # as in the base deck
    if anchor:
        tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _runs(p, line, size, color, bold)
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.space_after = Pt(space)
    return sh


def add_card(s, x, y, w, h, fill=WHITE, line=None, line_w=2.0, name=None):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.12 if min(w, h) > 1.2 else 0.18
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line); sh.line.width = Pt(line_w)
    else:
        sh.line.fill.background()
    if name:
        sh.name = name
    return sh


def add_table(s, rows, x, y, w, cols, row_h=0.45, size=15, highlight=(), left=False, tight=False, head_h=None):
    nr, nc = len(rows), len(rows[0])
    head_h = head_h or row_h
    gs = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(head_h + row_h * (nr - 1)))
    tb = gs.table
    tb.first_row = True; tb.horz_banding = False
    tot = float(sum(cols))
    for c, cw in enumerate(cols):
        tb.columns[c].width = Inches(w * cw / tot)
    for r in range(nr):
        tb.rows[r].height = Inches(head_h if r == 0 else row_h)
        for c in range(nc):
            cell = tb.cell(r, c)
            cell.margin_left = cell.margin_right = Emu(62346)
            cell.margin_top = cell.margin_bottom = Emu(12000 if tight else 31173)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            hdr = r == 0
            fill = NAVY if hdr else (HILITE if r in highlight else (WHITE if r % 2 else ROW2))
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(fill)
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            _runs(p, str(rows[r][c]), size, WHITE if hdr else INK, hdr or (r in highlight and c == 0))
            p.alignment = PP_ALIGN.LEFT if (left or c == 0) else PP_ALIGN.CENTER
    return gs


def add_picture(s, path, x, y, w, h, align="c", sid=None, note=""):
    path = Path(path)
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); ww, hh = iw * sc, ih * sc
    xx = {"c": x + (w - ww) / 2, "l": x, "r": x + w - ww}[align]
    IMAGES_USED.append((sid, path, note))
    return s.shapes.add_picture(str(path), Inches(xx), Inches(y + (h - hh) / 2), width=Inches(ww), height=Inches(hh))


# ---------------------------------------------------------------- images and charts
def pdf_crop(name, page, x, y, w, h):
    subprocess.run(["pdftoppm", "-r", "300", "-f", str(page), "-l", str(page), "-x", str(x), "-y", str(y), "-W", str(w),
                    "-H", str(h), "-png", "-singlefile", str(PDF_SUBMITTED), str(FIG / name)], check=True)
    return FIG / f"{name}.png"


def crop(src, name, box):
    out = FIG / name
    Image.open(IMG / src).convert("RGB").crop(box).save(out, quality=92)
    return out


def prepare_images():
    return {
        # TikZ figure of the submitted thesis, cut from PDF page 35 at 300 dpi (Figure 4.4, caption excluded)
        "neck": pdf_crop("thesis_fig4-4_neck_chain", 35, 440, 1420, 1700, 712),
        # thesis montages with their printed label band removed (it carried internal run names)
        "holdout": crop("F12_holdout_579862_img_gt_base_final.jpg", "holdout_579862_panels.jpg", (0, 22, 2400, 597)),
        "smpl": IMG / "F24_smpl_mesh_crop.jpg",
        "anny": IMG / "F24_anny_mesh_crop.jpg",
    }


def _save(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return out


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)


def chart_cost(w, h, el):
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.axhline(93.7, color=C_TEACHER, ls=":", lw=2)
    ax.text(8, 92.3, "95 % threshold: 93.7 mm", color=C_TEACHER, fontsize=14, va="top")
    for x, y, c, m in ((318.38, 89.0, C_TEACHER, "o"), (101.38, 110.1, C_STUDENT, "s"), (380.94, 126.9, C_GREY, "D")):
        ax.scatter([x], [y], s=160, color=c, marker=m, zorder=3)
    ax.annotate("Student\n110.1 mm", (101.38, 110.1), (128, 112), fontsize=15, color=C_STUDENT, va="center")
    ax.annotate("Teacher 89.0 mm", (318.38, 89.0), (175, 84.5), fontsize=15, color=C_TEACHER, va="center")
    ax.annotate("Released baseline\n126.9 mm", (380.94, 126.9), (205, 125.5), fontsize=15, color=C_GREY, va="center")
    ax.set_xlim(0, 420); ax.set_ylim(80, 135)
    ax.set_xlabel("Parameters (millions)"); ax.set_ylabel("3DPW test PVE (mm)")
    _grid(ax)
    return _save(fig, "chart_cost_vs_pve.png")


def chart_temperature(w, h, el):
    rows = list(csv.DictReader(open(THESIS / "data/sweep_validation_table.csv")))
    rows = [r for r in rows if r["run"].endswith("_sweep")]
    T = [float(r["temperature"]) for r in rows]; V = [float(r["val3dpw_pve"]) for r in rows]
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.plot(T, V, color=C_TEACHER, marker="o", ms=9, lw=2, label="temperature sweep")
    ax.scatter([4], [87.7], s=140, marker="s", color=C_STUDENT, zorder=3, label="reported student (T = 4)")
    for t, v in zip(T, V):
        ax.text(t, v - 0.3, f"{v:.1f}", ha="center", va="top", fontsize=14, color=C_TEACHER)
    ax.text(4.4, 87.7, "87.7", ha="left", va="center", fontsize=14, color=C_STUDENT)
    ax.annotate("", xy=(5.8, 87.7), xytext=(5.8, 86.2), arrowprops=dict(arrowstyle="<->", color=C_GREY, lw=1.5))
    ax.text(6.3, 86.95, "T = 4 twice:\n1.5 mm apart", fontsize=14, color=C_GREY, va="center")
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.minorticks_off(); ax.set_ylim(84, 88.8); ax.set_xlim(0.8, 22)
    ax.set_xlabel("Distillation temperature T"); ax.set_ylabel("3DPW validation PVE (mm)")
    _grid(ax); ax.legend(frameon=False, loc="lower left")
    return _save(fig, "chart_temperature_validation.png")


def chart_recall(w, h, el):
    rows = [r for r in csv.DictReader(open(THESIS / "data/rh_recall_by_crowd.csv")) if r["model"] == "final"]
    lab = {"One": "1", "Two": "2", "ThreeFour": "3\u20134", "FiveEight": "5\u20138", "NinePlus": "9 or more"}
    xs = [f"{lab.get(r['bin'], r['bin'])}\n({r['images']} images)" for r in rows]
    ys = [100 * float(r["recall"]) for r in rows]
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.bar(range(len(ys)), ys, color=C_TEACHER, width=0.62)
    for i, y in enumerate(ys):
        ax.text(i, y + 1.5, f"{y:.1f} %", ha="center", va="bottom", fontsize=16, color=INK_HEX)
    ax.set_xticks(range(len(ys))); ax.set_xticklabels(xs)
    ax.set_ylim(0, 100); ax.set_ylabel("Teacher recall (%)"); ax.set_xlabel("Labelled people per image")
    _grid(ax)
    CHART_INFO["recall"] = ys
    return _save(fig, "chart_recall_by_crowd.png")


def chart_depth(w, h, el):
    import numpy as np
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    fits = {}
    for model, lab, c, m in (("base", "Initial model", C_GREEN, "o"), ("final", "Teacher", C_TEACHER, "s")):
        rows = [r for r in csv.DictReader(open(THESIS / f"data/holdout_per_person_{model}.csv"))
                if r["variant"] == "V1_eval_masked"]
        x = np.array([float(r["gt_depth_m"]) for r in rows]); y = np.array([float(r["pred_depth_m"]) for r in rows])
        a, b = np.polyfit(x, y, 1); fits[model] = (float(a), float(b), len(rows))
        ax.scatter(x, y, s=18, color=c, marker=m, alpha=0.5, linewidths=0)
        ax.plot([0, 4], [b, 4 * a + b], color=c, lw=2.5, label=f"{lab}: slope {a:.2f}")
    ax.plot([0, 4], [0, 4], color=C_GREY, ls="--", lw=1.5, label="ideal (slope 1)")
    ax.set_xlim(0, 4); ax.set_ylim(0, 4.2)
    ax.set_xlabel("True depth (m)"); ax.set_ylabel("Predicted depth (m)")
    ax.legend(frameon=False, loc="lower right"); ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
    CHART_INFO["depth_fits"] = fits
    return _save(fig, "chart_depth_scatter.png")


def chart_curves(w, h, el):
    fig, axes = plt.subplots(1, 2, figsize=(w, h), constrained_layout=True, sharey=True)
    for ax, tag, title in zip(axes, ("e30", "e60"), ("Student, 30 epochs (reported)", "60-epoch student")):
        rows = [r for r in csv.DictReader(open(THESIS / f"data/loss_curves_student_{tag}.csv")) if r["val_annyone_holdout_1_pve"]]
        ep = [int(r["epoch"]) for r in rows]
        ax.plot(ep, [float(r["val_annyone_holdout_1_pve"]) for r in rows], color=C_TEACHER, marker="o", lw=2,
                label="AnnyOne holdout (monitor)")
        ax.plot(ep, [float(r["val_threedpw_anny_validation_1_pve"]) for r in rows], color=C_STUDENT, marker="s",
                ls="--", lw=2, label="3DPW validation")
        ax.set_title(title, loc="left", fontsize=15); ax.set_xlabel("Epoch"); _grid(ax)
    axes[0].set_ylabel("PVE during training (mm)"); axes[0].set_ylim(75, 185)
    axes[1].legend(frameon=False, loc="upper right")
    return _save(fig, "chart_training_curves.png")


def chart_pheno(w, h, el):
    data = [tuple(d) for d in el["data"]]
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    names = [d[0] for d in data][::-1]; vals = [d[1] for d in data][::-1]
    ax.barh(range(len(vals)), vals, color=C_TEACHER, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=14, color=INK_HEX)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(names)
    ax.set_xlim(0, 1); ax.set_xlabel("Correlation of prediction with label (Pearson r)"); _grid(ax, "x")
    return _save(fig, "chart_phenotype_correlation.png")



def chart_smpl_skel(w, h, el):
    """SMPL's 24 joints with their names (schematic T-pose; positions illustrative, as in thesis Figure 2.2b)."""
    J = {"pelvis": (0, 0), "left_hip": (.06, -.09), "right_hip": (-.06, -.09), "spine1": (0, .11),
         "left_knee": (.11, -.47), "right_knee": (-.11, -.47), "spine2": (0, .24), "left_ankle": (.08, -.87),
         "right_ankle": (-.08, -.87), "spine3": (0, .30), "left_foot": (.12, -.94), "right_foot": (-.12, -.94),
         "neck": (0, .51), "left_collar": (.08, .43), "right_collar": (-.08, .43), "head": (0, .62),
         "left_shoulder": (.18, .45), "right_shoulder": (-.18, .45), "left_elbow": (.44, .44),
         "right_elbow": (-.44, .44), "left_wrist": (.68, .44), "right_wrist": (-.68, .44), "left_hand": (.77, .43),
         "right_hand": (-.77, .43)}
    par = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
    P = list(J.values())
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")
    for c, q in enumerate(par):
        if q >= 0:
            ax.plot([P[q][0], P[c][0]], [P[q][1], P[c][1]], color="#142D45", lw=2.2, zorder=1)
    ax.add_patch(plt.Circle((0, .72), .1, fill=False, ec="#526779", lw=1.2, ls="--"))
    for x, y in P:
        ax.scatter(x, y, s=46, color="#C48835", edgecolor="#142D45", linewidth=1.0, zorder=3)
    # label: (text x, text y, ha, joint, leader end x, leader end y); arm labels climb like stairs so none overlap
    lab = {"head": (-.20, .80, "right", "head", -.18, .78), "neck": (-.20, .62, "right", "neck", -.18, .61),
           "spine3": (-.22, .30, "right", "spine3", -.20, .30), "spine2": (-.22, .13, "right", "spine2", -.20, .14),
           "spine1": (-.22, -.04, "right", "spine1", -.20, -.02), "pelvis": (-.22, -.21, "right", "pelvis", -.20, -.19),
           "collar": (.14, .25, "left", "left_collar", .13, .29), "shoulder": (.16, .93, "left", "left_shoulder", .18, .86),
           "elbow": (.42, .77, "left", "left_elbow", .44, .70), "wrist": (.66, .61, "left", "left_wrist", .68, .54),
           "hand": (.85, .43, "left", "left_hand", .83, .43), "hip": (.22, -.12, "left", "left_hip", .20, -.11),
           "knee": (.24, -.47, "left", "left_knee", .22, -.47), "ankle": (.22, -.78, "left", "left_ankle", .20, -.80),
           "foot": (.24, -.98, "left", "left_foot", .22, -.97)}
    for name, (tx, ty, ha, j, ex, ey) in lab.items():
        jx, jy = J[j]
        ax.plot([jx, ex], [jy, ey], color="#9aa7b3", lw=0.9, zorder=0)
        ax.text(tx, ty, name, fontsize=14, ha=ha, va="center", color=INK_HEX)
    ax.text(-1.5, -.62, "right side:\nthe same\n9 joints", fontsize=14, color="#526779", ha="left", va="center")
    span = 2.12; half_w = span * w / h / 2
    ax.set_ylim(-1.08, 1.04); ax.set_xlim(-.05 - half_w, -.05 + half_w)
    return _save(fig, "chart_smpl_skeleton.png")


def chart_anny_skel(w, h, el):
    """Anny's 163-bone rest rig coloured by region (data and colours as in thesis Figure 2.2d)."""
    import json as _json
    from matplotlib.lines import Line2D
    d = _json.load(open(REPO / "docs/presentations/2026-10-22_supervisor/figures/anny_rest_skeleton.json"))
    H, reg, par, names = d["bone_heads_body_frame_m"], d["bone_region"], d["bone_parents"], d["bone_names"]
    col = {"root": "#1f2d3d", "spine": "#0b8a8f", "neck_head": "#7b4fb0", "face": "#d4a017", "breast": "#c06c9b",
           "arm": "#2e8b57", "hand": "#d9543f", "leg": "#3d6ecc", "toe": "#8c8c8c"}
    lab = {"root": "root", "spine": "spine", "neck_head": "neck, head", "face": "face", "breast": "breasts",
           "arm": "arms", "hand": "hands", "leg": "legs", "toe": "toes"}
    cnt = d["region_counts"]
    matched = {names.index(a) for _, a in d["smpl_to_anny_name_mapping"]}
    CHART_INFO["anny_regions"] = dict(cnt); CHART_INFO["anny_matched"] = len(matched)
    fig = plt.figure(figsize=(w, h))
    sk = h * (1.24 / 1.82) / w
    ax = fig.add_axes([0, 0, sk, 1]); ax.set_aspect("equal"); ax.axis("off")
    for c, q in enumerate(par):
        if q >= 0:
            ax.plot([H[q][0], H[c][0]], [H[q][2], H[c][2]], color=col[reg[c]], lw=1.6, zorder=1)
    for i, hd in enumerate(H):
        if i not in matched:
            ax.scatter(hd[0], hd[2], s=9, color=col[reg[i]], zorder=2, linewidth=0)
    for i in matched:
        ax.scatter(H[i][0], H[i][2], s=60, color=col[reg[i]], edgecolor="#20374b", linewidth=1.0, zorder=3)
    ax.set_xlim(-.62, .62); ax.set_ylim(-.92, .90)
    order = ["root", "spine", "neck_head", "face", "breast", "arm", "hand", "leg", "toe"]
    hs = [Line2D([], [], color=col[k], lw=4) for k in order] + \
         [Line2D([], [], marker="o", ls="", mfc="white", mec="#20374b", mew=1.2, ms=9)]
    ls = [f"{lab[k]} ({cnt[k]})" for k in order] + [f"{len(matched)} fitted to SMPL"]
    lax = fig.add_axes([sk, 0, 1 - sk, 1]); lax.axis("off")
    lax.legend(hs, ls, loc="center left", fontsize=14, frameon=False, handlelength=1.1, handletextpad=0.5,
               labelspacing=0.12, borderaxespad=0, borderpad=0)
    return _save(fig, "chart_anny_skeleton.png")


CHARTS = {"cost": chart_cost, "temperature": chart_temperature, "recall": chart_recall, "depth": chart_depth,
          "curves": chart_curves, "pheno": chart_pheno, "smpl_skel": chart_smpl_skel,
          "anny_skel": chart_anny_skel}


# ---------------------------------------------------------------- elements (new content, in the base deck's style)
def render_element(s, el, sid, P):
    t = el["t"]
    if t == "message":
        add_text(s, el["text"], 0.6, 2.42, 12.13, 0.5, 20, NAVY, True, "c", name="message")
    elif t == "text":
        add_text(s, el["text"], el["x"], el["y"], el["w"], el["h"], el.get("size", 18), el.get("color", INK),
                 el.get("bold", False), el.get("align", "l"))
    elif t == "card":
        x, y, w, h = el["x"], el["y"], el["w"], el["h"]
        add_card(s, x, y, w, h)
        al = el.get("align", "c"); hx = x + 0.2
        if el.get("num"):
            add_text(s, el["num"], x + 0.2, y + 0.15, 0.6, 0.65, 30, TEAL, True)
            hx = x + 0.8
        if el.get("head"):
            add_text(s, el["head"], hx, y + 0.18, x + w - 0.2 - hx, 0.5, el.get("head_size", 20), TEAL, True,
                     "l" if el.get("num") else al)
        if el.get("body") is not None:
            top = 0.75 if el.get("head") else 0.2
            if el.get("head") and h < 1.4:
                top = 0.55
            add_text(s, el["body"], hx if el.get("num") else x + 0.2, y + top,
                     (x + w - 0.2 - hx) if el.get("num") else w - 0.4, h - top - 0.1, el.get("size", 18), INK,
                     False, "l" if el.get("num") else al, space=8)
    elif t == "table":
        add_table(s, el["rows"], el["x"], el["y"], el["w"], el["cols"], el.get("row_h", 0.45), el.get("size", 15),
                  tuple(el.get("highlight", ())), el.get("left", False), el.get("tight", False),
                  el.get("head_h"))
    elif t == "image":
        add_picture(s, P[el["key"]], el["x"], el["y"], el["w"], el["h"], el.get("align", "c"), sid, el.get("note", ""))
    elif t == "chart":
        path = CHARTS[el["name"]](el["w"], el["h"], el)
        add_picture(s, path, el["x"], el["y"], el["w"], el["h"], "c", sid, el.get("note", ""))
    elif t == "caveat":
        add_card(s, el["x"], el["y"], el["w"], el["h"], fill="FDF1E8", line="D55E00", line_w=1.5)
        add_text(s, el["text"], el["x"] + 0.2, el["y"] + 0.08, el["w"] - 0.4, el["h"] - 0.12, el.get("size", 16), INK,
                 anchor=MSO_ANCHOR.MIDDLE)
    elif t == "tag":
        x, y, w, h = el["x"], el["y"], el["w"], el["h"]
        add_card(s, x, y, w, h, line=TAG, line_w=2.25, name="after_submission_box")
        add_card(s, x + 0.25, y + 0.18, w - 0.5, 0.5, fill=TAG, name="after_submission_pill")
        add_text(s, el["label"], x + 0.25, y + 0.21, w - 0.5, 0.45, 18, WHITE, True, "c", name="after_submission_tag")
        add_text(s, el["sub"], x + 0.25, y + 0.8, w - 0.5, 0.42, 16, INK, True, "c")
        add_table(s, el["rows"], x + 0.25, y + 1.28, w - 0.5, el["cols"], 0.42, 14)
        add_text(s, el["note"], x + 0.25, y + h - 0.5, w - 0.5, 0.4, 14, MUTED, False, "c")
    elif t == "answer":
        y = el["y"]
        add_card(s, 0.6, y, 12.13, 0.85)
        add_text(s, el["num"], 0.8, y + 0.12, 0.5, 0.6, 26, TEAL, True, "c")
        add_text(s, el["head"], 1.45, y + 0.2, 2.65, 0.5, 18, TEAL, True)
        add_text(s, el["text"], 4.1, y + 0.2, 8.5, 0.55, 18, INK)
    else:
        raise ValueError(f"unknown element type {t}")


# ---------------------------------------------------------------- edits of the author's shapes
def find_shape(s, name):
    hits = [sh for sh in s.shapes if sh.name == name]
    if len(hits) != 1:
        raise KeyError(f"shape '{name}' found {len(hits)} times")
    return hits[0]


def set_frame_text(tf, text):
    p0 = tf.paragraphs[0]
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    runs = p0.runs
    if not runs:
        p0.add_run().text = text; return
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def replace_in_frame(tf, old, new):
    for p in tf.paragraphs:
        for r in p.runs:
            if old in r.text:
                r.text = r.text.replace(old, new); return True
        joined = "".join(r.text for r in p.runs)
        if old in joined:
            p.runs[0].text = joined.replace(old, new)
            for r in p.runs[1:]:
                r._r.getparent().remove(r._r)
            return True
    return False


def apply_op(s, op):
    sh = find_shape(s, op["shape"])
    kind = op["op"]
    if kind == "set_text":
        set_frame_text(sh.text_frame, op["text"])
        if "bold" in op:
            for r in sh.text_frame.paragraphs[0].runs:
                r.font.bold = op["bold"]
    elif kind == "replace":
        if not replace_in_frame(sh.text_frame, op["old"], op["new"]):
            raise ValueError(f"'{op['old']}' not found in {op['shape']}")
    elif kind == "table_replace":
        hit = False
        for row in sh.table.rows:
            for c in row.cells:
                if "".join(r.text for p in c.text_frame.paragraphs for r in p.runs) == op["old"]:
                    hit = replace_in_frame(c.text_frame, op["old"], op["new"]) or hit
        if not hit:
            raise ValueError(f"cell '{op['old']}' not found in {op['shape']}")
    elif kind == "table_cell":
        set_frame_text(sh.table.cell(op["r"], op["c"]).text_frame, op["text"])
    elif kind == "table_rows":
        for row in sh.table.rows:
            row.height = Inches(op["h"])
        sh.height = Inches(op["h"] * len(sh.table.rows))
    elif kind == "move":
        sh.left, sh.top = Inches(op["x"]), Inches(op["y"])
        if "w" in op:
            sh.width, sh.height = Inches(op["w"]), Inches(op["h"])
    elif kind == "delete":
        sh._element.getparent().remove(sh._element)
    else:
        raise ValueError(kind)


def set_notes(s, text):
    s.notes_slide.notes_text_frame.text = text.strip()


def notes_text(s):
    return s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""


# ---------------------------------------------------------------- build
def build():
    P = prepare_images()
    final = []
    for sd in CONTENT["slides"]:
        sid = sd["id"]
        if "src" in sd:
            s = SRC[sd["src"] - 1]
            for op in sd.get("ops", []):
                apply_op(s, op)
            if "notes" in sd:
                set_notes(s, sd["notes"])
            elif sd.get("notes_edits"):
                txt = notes_text(s)
                for old, new in sd["notes_edits"]:
                    if old not in txt:
                        raise ValueError(f"{sid}: notes text '{old[:40]}' not found")
                    txt = txt.replace(old, new)
                set_notes(s, txt)
        else:
            layout = LAYOUT["Title Slide" if sd.get("layout") == "title" else "Title and Content"]
            s = prs.slides.add_slide(layout)
            s.shapes.title.text = sd["title"]
            for ph in list(s.placeholders):
                if ph.placeholder_format.type not in (1, 3):          # keep TITLE and CENTER_TITLE only
                    ph._element.getparent().remove(ph._element)
            set_notes(s, sd["notes"])
        for el in sd.get("elements", []):
            render_element(s, el, sid, P)
        if sd.get("contribution"):                      # thread tag: which contribution this slide details
            add_card(s, 9.13, 0.3, 3.9, 0.44, fill=TEAL, name="contribution_tag")
            add_text(s, sd["contribution"], 9.13, 0.34, 3.9, 0.38, 14, WHITE, True, "c", name="contribution_tag_text")
        final.append((sd, s))
    # talk order
    lst = prs.slides._sldIdLst
    by_slide = {sl.slide_id: el for sl, el in zip(prs.slides, list(lst))}
    wanted = [by_slide[s.slide_id] for sd, s in final]
    for el in list(lst):
        lst.remove(el)
    for el in wanted:
        lst.append(el)
    # slide numbers on every slide
    for n, (sd, s) in enumerate(final, 1):
        add_text(s, str(n), 12.25, 7.1, 0.85, 0.36, 14, MUTED, False, "r", name="slideno")
    return final


# ---------------------------------------------------------------- checks
def load_macros():
    vals = {}
    for f in sorted(THESIS.glob("numbers*.tex")):
        src = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in f.read_text(encoding="utf-8").splitlines())
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{", src):
            i, depth = m.end(), 1
            while depth and i < len(src):
                depth += {"{": 1, "}": -1}.get(src[i], 0); i += 1
            v = src[m.end():i - 1].replace("\\ensuremath{", "").replace("}", "").replace("{", "")
            vals.setdefault(m.group(1), (v.strip(), f.name))
    return vals


def norm(v):
    return re.sub(r"[,\s~+\-\u2212]", "", v)


NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def slide_strings(s):
    out = []
    for sh in s.shapes:
        if sh.name == "slideno":
            continue
        if sh.has_text_frame:
            out.append(sh.text_frame.text)
        if sh.has_table:
            out += [c.text_frame.text for row in sh.table.rows for c in row.cells]
    return out


def check_numbers(final):
    macros = load_macros()
    ttext = norm(subprocess.run(["pdftotext", "-layout", str(PDF_SUBMITTED), "-"], capture_output=True, text=True,
                                check=True).stdout)
    files, problems, records = {}, [], []
    for n, (sd, s) in enumerate(final, 1):
        declared = set()
        for v, src in sd.get("numbers", []):
            declared.add(norm(v))
            kind, _, ref = src.partition(":")
            where, status = src, "submitted thesis"
            if kind in ("macro", "numberfile"):
                if ref not in macros:
                    problems.append(f"slide {n}: macro {ref} not found"); continue
                mv, mf = macros[ref]
                if norm(mv) != norm(v):
                    problems.append(f"slide {n}: {v} differs from macro {ref} = {mv}")
                where = f"\\{ref} ({mf})"
            elif kind == "file":
                path = REPO / ref
                if norm(v) not in norm(files.setdefault(path, path.read_text(encoding="utf-8"))):
                    problems.append(f"slide {n}: {v} not found in {ref}")
                where = ref
            in_thesis = norm(v) in ttext
            if kind == "file" and sd.get("after_submission"):
                status = "after submission (tagged box only)"
            elif kind == "numberfile":
                status = "number file only (not printed in the thesis)"
            elif not in_thesis:
                problems.append(f"slide {n}: {v} not found in the submitted thesis text"); status = "NOT FOUND"
            records.append((n, v, where, status))
        for st in slide_strings(s):
            for tok in NUM_RE.findall(st):
                t = norm(tok)
                if t in declared or (t.isdigit() and int(t) <= 10):
                    continue
                problems.append(f"slide {n}: number '{tok}' has no declared source")
    return problems, records


def eff_size(p, r):
    if r.font.size is not None:
        return r.font.size.pt
    d = p._p.find(qn("a:pPr") + "/" + qn("a:defRPr"))
    if d is not None and d.get("sz"):
        return int(d.get("sz")) / 100
    return None


def check_layout(final):
    issues, small_author = [], []
    W, H = prs.slide_width, prs.slide_height
    for n, (sd, s) in enumerate(final, 1):
        if not notes_text(s).strip():
            issues.append(f"slide {n}: no speaker notes")
        for sh in s.shapes:
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > W + 9525 or sh.top + sh.height > H + 9525:
                issues.append(f"slide {n}: shape '{sh.name}' extends beyond the slide")
            frames = [sh.text_frame] if sh.has_text_frame else []
            if sh.has_table:
                frames += [c.text_frame for row in sh.table.rows for c in row.cells]
            for tf in frames:
                for p in tf.paragraphs:
                    for r in p.runs:
                        pt = eff_size(p, r)
                        if pt is not None and r.text.strip() and pt < 14:
                            (small_author if "src" in sd else issues).append(f"slide {n}: {pt:g} pt '{r.text.strip()[:32]}'")
    return issues, small_author


# ---------------------------------------------------------------- text outputs
def write_notes(final):
    L = ["# Speaker notes: master's thesis defence", "",
         "Muhammad Saad Najib, *Multi-Person Human Mesh Recovery with the Anny Body Model*. Generated by "
         "`build_defence.py`; the same text is stored as each slide's speaker notes in `Najib_defence.pptx`. "
         "Slides kept from the supervisor presentation keep their rehearsed notes, with the edits listed in "
         "`README.md`. Main slides: about 60 to 90 seconds each; backup slides only on request. On some kept slides the "
         "author's notes have a second part after a line of dashes: that part is optional detail for questions. "
         "The times below count only the part before the dashes, at about 120 words per minute; the main part adds "
         "up to about 23 minutes at that pace, so speak at a normal pace or shorten slides 12 and 20 if needed.", ""]
    for n, (sd, s) in enumerate(final, 1):
        title = s.shapes.title.text if s.shapes.title is not None else sd["id"]
        words = len(re.split(r"\n-{5,}", notes_text(s))[0].split())
        origin = f"kept from the supervisor presentation (its slide {sd['src']})" if "src" in sd else "new"
        part = {"main": "main", "backup": "backup", "divider": "divider"}[sd["part"]]
        L += [f"## Slide {n}: {title}", "", f"*{part}, {origin}; {words} words, about {round(words / 2.0 / 5) * 5} s.*", ""]
        L += [notes_text(s).strip(), ""]
    (HERE / "Speaker_notes.md").write_text("\n".join(L), encoding="utf-8")


def write_readme(final, records, small_author):
    L = ["# Master's thesis defence, December 2026", "",
         "Defence talk for *Multi-Person Human Mesh Recovery with the Anny Body Model* (master's thesis, Muhammad Saad "
         "Najib, RPTU University Kaiserslautern-Landau, Department of Computer Science; reviewers Prof. Dr. Didier "
         "Stricker and Muhammad Saif Ullah Khan). The deck is built on the author's final supervisor presentation "
         "(`source/final_supervisor_presentation.pptx`), keeping its master, theme, slides, speaker notes and video, "
         "and adds the slides the defence needs in the same visual language.", "",
         f"Planned for 20 minutes: {sum(1 for sd, _ in final if sd['part'] == 'main')} main slides, a backup divider "
         f"and {sum(1 for sd, _ in final if sd['part'] == 'backup')} backup slides.", "",
         "## Files", "", "| File | What it is |", "|---|---|",
         "| `build_defence.py` | generator: opens the base deck, applies the edits, adds slides, reorders, checks |",
         "| `slide_content.json` | talk order, edits of kept slides, elements of new slides, notes, number sources |",
         "| `source/final_supervisor_presentation.pptx` | the author's base deck (input, never modified) |",
         "| `Najib_defence.pptx` / `Najib_defence.pdf` | the defence deck (16:9) and its PDF export |",
         "| `Speaker_notes.md` | what to say on each slide (same text as the slide notes) |",
         "| `Likely_questions.md` | 22 likely examiner questions in three groups (method, experimental design, results), with short answers and thesis sections |",
         "| `figures/` | charts and image crops written by the generator |",
         "| `validation.txt` | result of the last build's checks |", "",
         "## How to rebuild", "", "From the repository root:", "", "```bash",
         "python3 docs/presentations/2026-12_defence/build_defence.py          # pptx, figures, notes, README",
         "python3 docs/presentations/2026-12_defence/build_defence.py --pdf    # also the PDF",
         "```", "",
         "`--pdf` runs `soffice --headless --convert-to pdf --outdir docs/presentations/2026-12_defence "
         "docs/presentations/2026-12_defence/Najib_defence.pptx`. Requirements: python-pptx 1.0.2, matplotlib, numpy, "
         "Pillow, poppler-utils (`pdftoppm`, `pdftotext`), LibreOffice. Every build starts again from the unchanged "
         "base deck, so it can be re-run any number of times. To change text, edit `slide_content.json` and rebuild. "
         "The deck uses the base deck's font (Aptos); LibreOffice substitutes Inter when Aptos is not installed, so "
         "check the final look in PowerPoint.", "",
         "Checks run on every build (results in `validation.txt`): every number printed on a slide must be declared in "
         "`slide_content.json` with its source; a declared macro must have exactly that value in "
         "`docs/thesis/numbers*.tex`; and the value must occur in the text of the submitted thesis "
         "(`docs/thesis/thesis_draft_2026-11-13.pdf`). Exceptions: the box tagged \"Result obtained after submission\" "
         "(slide " + str(next(n for n, (sd, _) in enumerate(final, 1) if sd.get('after_submission'))) + "), whose student "
         "values come from `docs/thesis/data/rh_summary_student.txt` and the \"30 Nov 2026\" section of "
         "`docs/thesis/data/CLUSTER_ANSWERS.md`; and one value marked \"number file only\" below. Integers up to 10 are "
         "not checked. Also checked: shapes inside the slide, speaker notes on every slide, text of new slides at "
         "14 pt or more.", "",
         "## Slides", "", "| No. | Title | Part | Origin |", "|---|---|---|---|"]
    for n, (sd, s) in enumerate(final, 1):
        title = s.shapes.title.text if s.shapes.title is not None else sd["id"]
        origin = f"supervisor deck slide {sd['src']}" if "src" in sd else "new"
        L.append(f"| {n} | {title} | {sd['part']} | {origin} |")
    L += ["", "## Changes to the author's existing slides", "",
          "Every kept slide also received a slide number (bottom right); nothing else changed unless listed here. "
          "Slides of the base deck that are not listed with changes are unchanged apart from their position.", ""]
    for n, (sd, s) in enumerate(final, 1):
        if "src" not in sd:
            continue
        ch = sd.get("changes") or ["unchanged"]
        L.append(f"- **Slide {n}** (base deck slide {sd['src']}): " + " ".join(ch))
    moved = sorted(sd["src"] for sd, _ in final if "src" in sd and sd["part"] == "backup")
    L += ["", "Moved: base slides " + ", ".join(map(str, moved)) + " to the backup part; the dataset block (base "
          "slides 14, 15, 17) before the training slides. No slide of the base deck was deleted.", ""]
    if small_author:
        L += ["Text below 14 pt that the base deck already had and that was left as the author made it: "
              + "; ".join(small_author) + ".", ""]
    L += ["## Sources of the numbers", "",
          "Slide, value as printed, source (macro and its file in `docs/thesis/`, or a data file), status.", "",
          "| Slide | Value | Source | Status |", "|---|---|---|---|"]
    for n, v, where, status in records:
        L.append(f"| {n} | {v} | {where} | {status} |")
    L += ["", "## Images used", "", "| Slide | File | What it shows |", "|---|---|---|"]
    ids = {sd["id"]: n for n, (sd, _) in enumerate(final, 1)}
    for sid, path, note in IMAGES_USED:
        L.append(f"| {ids[sid]} | `{path.relative_to(REPO)}` | {note} |")
    L += ["", "Images already in the base deck (photo comparison, label check, video, equations) are kept as they are. "
          "`figures/thesis_fig4-4_neck_chain.png` is cut at 300 dpi from page 35 of the submitted PDF; "
          "`figures/holdout_579862_panels.jpg` is thesis Figure 5.6 with its printed label band removed (it carried "
          "internal run names). Charts are drawn by the generator at 200 dpi with colour-blind-safe colours "
          "(#0072B2, #D55E00, #009E73, #555555).", ""]
    (HERE / "README.md").write_text("\n".join(L), encoding="utf-8")


def export_pdf():
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(HERE / "Najib_defence.pptx")],
                   check=True, timeout=900)


if __name__ == "__main__":
    final = build()
    prs.core_properties.title = "Multi-Person Human Mesh Recovery with the Anny Body Model"
    prs.core_properties.subject = "Master's thesis defence"
    prs.save(str(HERE / "Najib_defence.pptx"))
    problems, records = check_numbers(final)
    issues, small_author = check_layout(final)
    fits = CHART_INFO.get("depth_fits", {})
    def _words(s_, full):
        t = notes_text(s_)
        return len((t if full else re.split(r"\n-{5,}", t)[0]).split())
    main_full = sum(_words(s_, True) for sd, s_ in final if sd["part"] == "main")
    main_spoken = sum(_words(s_, False) for sd, s_ in final if sd["part"] == "main")
    report = [f"Main-slide speaker notes: {main_full} words in full, {main_spoken} words before the authors' "
              f"'-----' detail sections (about {main_spoken / 120:.1f} min at 120 words per minute).",
              f"{len(final)} slides: {sum(1 for sd, _ in final if sd['part'] == 'main')} main, 1 backup divider, "
              f"{sum(1 for sd, _ in final if sd['part'] == 'backup')} backup.",
              f"Number check: {len(records)} declared values, {len(problems)} problems.",
              f"Layout check (bounds, speaker notes, new text >= 14 pt): {len(issues)} problems.",
              f"Base-deck text below 14 pt left unchanged: {len(small_author)} runs.",
              "Depth-chart fits recomputed from the CSVs: " + ", ".join(
                  f"{k} slope {a:.3f} intercept {b:.3f} n={m}" for k, (a, b, m) in fits.items())]
    report += problems + issues + small_author
    (HERE / "validation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_notes(final)
    write_readme(final, records, small_author)
    print("\n".join(report))
    if "--pdf" in sys.argv:
        export_pdf()
