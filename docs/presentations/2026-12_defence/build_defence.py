"""Build the master's thesis defence deck (Najib_defence.pptx), its speaker notes and the README.

Run from anywhere:  python3 docs/presentations/2026-12_defence/build_defence.py [--pdf]

Inputs (all inside the repository):
  slide_content.json                      titles, body text, tables, speaker notes, number sources (this folder)
  docs/thesis/thesis_draft_2026-11-13.pdf the submitted thesis: figure crops and the number check
  docs/thesis/numbers*.tex                macros with source comments (number check)
  docs/thesis/data/*.csv, *.md, *.txt     data behind the charts and the after-submission result
  docs/thesis/figures/img/*               photographs and montages
Outputs (this folder): Najib_defence.pptx, figures/*.png, Speaker_notes.md, README.md, validation.txt;
  with --pdf also Najib_defence.pdf (soffice --headless --convert-to pdf).
The build is deterministic: the same inputs give the same slides, charts and text files.
"""
from pathlib import Path
import csv, json, re, subprocess, sys, shutil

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
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
CONTENT = json.loads((HERE / "slide_content.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- style (look of the October supervisor deck)
NAVY, TEAL, INK, MUTED, BG, WHITE, LIGHT = "142D45", "087F8C", "20374B", "4A5D6E", "F6F8FA", "FFFFFF", "E6EFF3"
ORANGE_TAG = "B34700"           # tag colour of the after-submission box (dark orange, readable on white)
FONT = "Calibri"
C_TEACHER, C_STUDENT, C_GREEN, C_GREY = "#0072B2", "#D55E00", "#009E73", "#555555"
SW, SH = 13.333, 7.5
MIN_BODY, MIN_TABLE = 18, 14

for f in ("Carlito-Regular.ttf", "Carlito-Bold.ttf"):
    p = Path("/usr/share/fonts/truetype/crosextra") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
CHART_FONT = "Carlito" if any(f.name == "Carlito" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": CHART_FONT, "font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#444444", "svg.hashsalt": "defence",
                     "savefig.dpi": 200})


def rgb(s):
    return RGBColor.from_string(s)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
prs.core_properties.title = "Multi-Person Human Mesh Recovery with the Anny Body Model"
prs.core_properties.author = "Muhammad Saad Najib"
prs.core_properties.subject = "Master's thesis defence"
prs.core_properties.keywords = ""
BLANK = prs.slide_layouts[6]
IMAGES_USED = []   # (slide, file, note)


# ---------------------------------------------------------------- drawing helpers
def box(s, x, y, w, h, fill, line=None, rounded=False, name=None):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                            Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line); sh.line.width = Pt(2)
    else:
        sh.line.fill.background()
    if rounded:
        sh.adjustments[0] = 0.08
    sh.shadow.inherit = False
    if name:
        sh.name = name
    return sh


def para_runs(p, text, size, color, bold):
    """Text with **bold** segments as separate runs."""
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for part in parts:
        if not part:
            continue
        r = p.add_run()
        b = part.startswith("**")
        r.text = part[2:-2] if b else part
        r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold or b; r.font.color.rgb = rgb(color)


def text(s, lines, x, y, w, h, size=20, color=INK, bold=False, align=None, bullets=False, anchor=None,
         space=8, name=None, italic=False):
    if isinstance(lines, str):
        lines = lines.split("\n")
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.03)
    if anchor:
        tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para_runs(p, line, size, color, bold)
        if italic:
            for r in p.runs:
                r.font.italic = True
        p.space_after = Pt(space)
        if align is not None:
            p.alignment = align
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.32))); pPr.set("indent", str(-Inches(0.32)))
            bu = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}); pPr.append(bu)
            bc = pPr.makeelement(qn("a:buChar"), {"char": "\u2022"}); pPr.append(bc)
    return sh


def pic(s, path, x, y, w, h, align="center", slide_no=None, note=""):
    path = Path(path)
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); ww, hh = iw * sc, ih * sc
    xx = x + (w - ww) / 2 if align == "center" else (x if align == "left" else x + w - ww)
    yy = y + (h - hh) / 2
    IMAGES_USED.append((slide_no, path, note))
    return s.shapes.add_picture(str(path), Inches(xx), Inches(yy), width=Inches(ww), height=Inches(hh))


def table(s, rows, x, y, w, col_w, size=16, row_h=0.46, header=True, bold_first_col=False, highlight=None,
          align_num=True, header_size=None):
    nr, nc = len(rows), len(rows[0])
    sh = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tb = sh.table
    tblPr = tb._tbl.tblPr
    for child in list(tblPr):           # no built-in table style banding
        if child.tag == qn("a:tableStyleId"):
            tblPr.remove(child)
    tb.first_row = header; tb.horz_banding = False
    tot = sum(col_w)
    for c, cw in enumerate(col_w):
        tb.columns[c].width = Inches(w * cw / tot)
    for r in range(nr):
        tb.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tb.cell(r, c)
            cell.margin_left = Inches(0.10); cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04); cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            hdr = header and r == 0
            fill = NAVY if hdr else ("FCE9DC" if highlight and r in highlight else (WHITE if r % 2 else LIGHT))
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(fill)
            tf = cell.text_frame; tf.word_wrap = True
            val = str(rows[r][c])
            for i, line in enumerate(val.split("\n")):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para_runs(p, line, header_size if (hdr and header_size) else size, WHITE if hdr else INK,
                          hdr or (bold_first_col and c == 0))
                if align_num and c > 0:
                    p.alignment = PP_ALIGN.CENTER
    return sh


def new_slide(sd, n, dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(NAVY if dark else BG)
    if not dark:
        if sd.get("section"):
            text(s, sd["section"].upper(), 0.55, 0.28, 9.0, 0.35, 14, TEAL, True, name="section")
        text(s, sd["title"], 0.55, 0.62, 12.25, 1.15, 28, NAVY, True, anchor=MSO_ANCHOR.TOP, space=0, name="title")
        if sd.get("source"):
            text(s, sd["source"], 0.55, 7.0, 10.6, 0.36, 14, MUTED, name="footer")
    text(s, str(n), 12.15, 6.98, 0.65, 0.38, 14, WHITE if dark else TEAL, True, PP_ALIGN.RIGHT, name="slideno")
    notes = sd["notes"].strip()
    s.notes_slide.notes_text_frame.text = notes
    return s


def callout(s, x, y, w, big, label, color=TEAL):
    box(s, x, y, w, 1.25, WHITE, rounded=True)
    text(s, big, x + 0.2, y + 0.08, w - 0.4, 0.65, 36, color, True)
    text(s, label, x + 0.2, y + 0.72, w - 0.4, 0.5, 18, INK)


def caption(s, t, x, y, w, h=0.4, size=16):
    return text(s, t, x, y, w, h, size, MUTED, italic=True)


# ---------------------------------------------------------------- image preparation (deterministic crops)
def pdf_crop(name, page, x, y, w, h):
    out = FIG / f"{name}.png"
    subprocess.run(["pdftoppm", "-r", "300", "-f", str(page), "-l", str(page), "-x", str(x), "-y", str(y),
                    "-W", str(w), "-H", str(h), "-png", "-singlefile", str(PDF_SUBMITTED), str(FIG / name)],
                   check=True)
    return out


def crop(src, name, boxc):
    out = FIG / name
    im = Image.open(IMG / src).convert("RGB")
    im.crop(boxc).save(out, quality=92) if out.suffix == ".jpg" else im.crop(boxc).save(out)
    return out


def prepare_images():
    P = {}
    # Thesis figures (TikZ) cropped from the submitted PDF at 300 dpi: page numbers of the PDF file.
    P["arch"] = pdf_crop("thesis_fig4-2_architecture", 30, 380, 1310, 1700, 930)
    P["kd"] = pdf_crop("thesis_fig4-1_distillation", 29, 440, 1290, 1650, 740)
    P["neck"] = pdf_crop("thesis_fig4-4_neck_chain", 35, 440, 1420, 1700, 740)
    # Photo montages: labelled bands with run names removed; plain labels are drawn on the slide instead.
    P["holdout"] = crop("F12_holdout_579862_img_gt_base_final.jpg", "holdout_579862_panels.jpg", (0, 22, 2400, 597))
    P["depth"] = crop("depth_before_after_579862.jpg", "depth_579862_panels.jpg", (0, 112, 2394, 872))
    P["stage"] = crop("F26_image_compare.jpg", "stage_photo_panels.jpg", (0, 68, 2016, 529))
    P["video"] = IMG / "F25_video_panels.jpg"
    P["label"] = IMG / "F14_label_check_downtown_walking_00771.jpg"
    P["smpl"] = IMG / "F24_smpl_mesh_crop.jpg"
    P["anny"] = IMG / "F24_anny_mesh_crop.jpg"
    P["annyskel"] = IMG / "F24_anny_skeleton.png"
    P["age"] = IMG / "F21_age_sweep.jpg"
    logo = FIG / "rptu_logo.png"
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(THESIS / "figures/RPTU-Logo-RGB.pdf"),
                    str(FIG / "rptu_logo")], check=True)
    P["logo"] = logo
    return P


# ---------------------------------------------------------------- charts (matplotlib, 200 dpi, placed at 1:1 size)
def savefig(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return out


def chart_cost(w, h):
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    pts = [("Teacher", 318.38, 89.0, C_TEACHER, "o"), ("Student", 101.38, 110.1, C_STUDENT, "s"),
           ("Released baseline", 380.94, 126.9, C_GREY, "D")]
    ax.axhline(93.7, color=C_TEACHER, ls=":", lw=2)
    ax.text(8, 92.2, "95 % threshold: 93.7 mm", color=C_TEACHER, fontsize=15, va="top")
    for lab, x, y, c, m in pts:
        ax.scatter([x], [y], s=170, color=c, marker=m, zorder=3)
    ax.annotate("Student\n110.1 mm", (101.38, 110.1), (130, 112), fontsize=16, color=C_STUDENT, va="center")
    ax.annotate("Teacher 89.0 mm", (318.38, 89.0), (190, 84.5), fontsize=16, color=C_TEACHER, va="center")
    ax.annotate("Released baseline\n126.9 mm", (380.94, 126.9), (215, 125.5), fontsize=16, color=C_GREY, va="center")
    ax.set_xlim(0, 420); ax.set_ylim(80, 135)
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("3DPW test PVE (mm), lower is better")
    ax.grid(axis="y", color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    return savefig(fig, "chart_cost_vs_pve.png")


def chart_temperature(w, h):
    rows = list(csv.DictReader(open(THESIS / "data/sweep_validation_table.csv")))
    T = [float(r["temperature"]) for r in rows if r["epochs"] == "30" and r["temperature"]]
    V = [float(r["val3dpw_pve"]) for r in rows if r["epochs"] == "30" and r["temperature"]]
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.plot(T, V, color=C_TEACHER, marker="o", ms=10, lw=2, label="temperature sweep")
    ax.scatter([4], [87.7], s=150, marker="s", color=C_STUDENT, zorder=3, label="reported student (T = 4)")
    for t, v in zip(T, V):
        ax.text(t, v - 0.35, f"{v:.1f}", ha="center", va="top", fontsize=15, color=C_TEACHER)
    ax.text(4.35, 87.7, "87.7", ha="left", va="center", fontsize=15, color=C_STUDENT)
    ax.annotate("", xy=(5.6, 87.7), xytext=(5.6, 86.2), arrowprops=dict(arrowstyle="<->", color=C_GREY, lw=1.6))
    ax.text(6.0, 86.95, "same T = 4,\ntwo runs: 1.5 mm", fontsize=15, color=C_GREY, va="center")
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.set_ylim(84, 88.6); ax.set_xlim(0.8, 20)
    ax.set_xlabel("Distillation temperature T")
    ax.set_ylabel("3DPW validation PVE (mm)")
    ax.grid(axis="y", color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    return savefig(fig, "chart_temperature_validation.png")


def chart_recall(w, h):
    rows = [r for r in csv.DictReader(open(THESIS / "data/rh_recall_by_crowd.csv")) if r["model"] == "final"]
    lab = {"One": "1", "Two": "2", "ThreeFour": "3\u20134", "FiveEight": "5\u20138", "NinePlus": "9 or more"}
    xs = [f"{lab.get(r['bin'], r['bin'])}\n({r['images']} images)" for r in rows]
    ys = [100 * float(r["recall"]) for r in rows]
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    ax.bar(range(len(ys)), ys, color=C_TEACHER, width=0.62)
    for i, y in enumerate(ys):
        ax.text(i, y + 1.5, f"{y:.1f} %", ha="center", va="bottom", fontsize=17, color=INK_HEX)
    ax.set_xticks(range(len(ys))); ax.set_xticklabels(xs)
    ax.set_ylim(0, 100); ax.set_ylabel("Teacher recall (%)")
    ax.set_xlabel("Labelled people per image")
    ax.grid(axis="y", color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    return savefig(fig, "chart_recall_by_crowd.png"), ys


def chart_depth(w, h):
    import numpy as np
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    fits = {}
    for model, lab, c, m in (("base", "Initial model", C_GREEN, "o"), ("final", "Teacher", C_TEACHER, "s")):
        rows = [r for r in csv.DictReader(open(THESIS / f"data/holdout_per_person_{model}.csv"))
                if r["variant"] == "V1_eval_masked"]
        x = np.array([float(r["gt_depth_m"]) for r in rows]); y = np.array([float(r["pred_depth_m"]) for r in rows])
        a, b = np.polyfit(x, y, 1); fits[model] = (a, b, len(rows))
        ax.scatter(x, y, s=22, color=c, marker=m, alpha=0.55, linewidths=0)
        xx = np.array([0, 4]); ax.plot(xx, a * xx + b, color=c, lw=2.5, label=f"{lab}: slope {a:.2f}")
    ax.plot([0, 4], [0, 4], color=C_GREY, ls="--", lw=1.6, label="ideal (slope 1)")
    ax.set_xlim(0, 4); ax.set_ylim(0, 4.2); ax.set_aspect("auto")
    ax.set_xlabel("True depth (m)"); ax.set_ylabel("Predicted depth (m)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
    return savefig(fig, "chart_depth_scatter.png"), fits


def chart_curves(w, h):
    fig, axes = plt.subplots(1, 2, figsize=(w, h), constrained_layout=True, sharey=True)
    for ax, tag, title in zip(axes, ("e30", "e60"), ("Student, 30 epochs (reported)", "60-epoch student")):
        rows = [r for r in csv.DictReader(open(THESIS / f"data/loss_curves_student_{tag}.csv"))
                if r["val_annyone_holdout_1_pve"]]
        ep = [int(r["epoch"]) for r in rows]
        ax.plot(ep, [float(r["val_annyone_holdout_1_pve"]) for r in rows], color=C_TEACHER, marker="o", lw=2,
                label="AnnyOne holdout (monitor)")
        ax.plot(ep, [float(r["val_threedpw_anny_validation_1_pve"]) for r in rows], color=C_STUDENT, marker="s",
                ls="--", lw=2, label="3DPW validation")
        ax.set_title(title, loc="left", fontsize=16)
        ax.set_xlabel("Epoch"); ax.grid(axis="y", color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("PVE during training (mm)")
    axes[0].set_ylim(75, 185)
    axes[1].legend(frameon=False, loc="upper right")
    return savefig(fig, "chart_training_curves.png")


def chart_pheno(w, h, data):
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    names = [d[0] for d in data][::-1]; vals = [d[1] for d in data][::-1]
    ax.barh(range(len(vals)), vals, color=C_TEACHER, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=15, color=INK_HEX)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(names)
    ax.set_xlim(0, 1); ax.set_xlabel("Correlation of prediction with label (Pearson r)")
    ax.grid(axis="x", color="#e3e3e3", lw=0.8); ax.set_axisbelow(True)
    return savefig(fig, "chart_phenotype_correlation.png")


INK_HEX = "#" + INK


# ---------------------------------------------------------------- slides
def build():
    P = prepare_images()
    S = {sd["id"]: sd for sd in CONTENT["slides"]}
    order = [sd["id"] for sd in CONTENT["slides"]]
    extra = {}
    for n, sid in enumerate(order, 1):
        sd = S[sid]
        fn = globals()["s_" + sid]
        fn(sd, n, P, extra)
    return order, extra


def s_title(sd, n, P, X):
    s = new_slide(sd, n, dark=True)
    box(s, 0, 0, 4.2, SH, WHITE)
    pic(s, P["logo"], 0.45, 2.6, 3.3, 1.6, slide_no=n, note="RPTU logo (thesis title page)")
    text(s, sd["title"], 4.75, 1.35, 8.1, 1.9, 36, WHITE, True, space=0)
    text(s, sd["author"], 4.75, 3.45, 8.0, 0.55, 26, WHITE, True)
    text(s, sd["kind"], 4.75, 4.0, 8.0, 0.5, 22, "BFE3E8")
    text(s, sd["university"], 4.75, 4.85, 8.0, 0.9, 20, WHITE)
    text(s, sd["reviewers"], 4.75, 5.8, 8.0, 0.9, 18, "BFE3E8")


def s_problem(sd, n, P, X):
    s = new_slide(sd, n)
    text(s, sd["bullets"], 0.6, 2.05, 6.1, 4.6, 22, INK, bullets=True, space=16)
    box(s, 7.0, 1.95, 5.8, 3.55, WHITE, rounded=True)
    pic(s, P["age"], 7.15, 2.15, 5.5, 2.4, slide_no=n, note="thesis Figure 2.1 (Anny, age varied)")
    for i, a in enumerate(["age 0", "0.2", "0.4", "0.6", "1"]):
        text(s, a, 7.15 + i * 1.1, 4.55, 1.1, 0.4, 16, MUTED, align=PP_ALIGN.CENTER)
    caption(s, sd["caption"], 7.1, 5.6, 5.7, 0.8)


def s_rq(sd, n, P, X):
    s = new_slide(sd, n)
    for i, (head, q) in enumerate(sd["questions"]):
        col, row = i % 2, i // 2
        x, y = 0.6 + col * 6.2, 2.0 + row * 2.35
        box(s, x, y, 5.95, 2.1, WHITE, rounded=True)
        box(s, x + 0.25, y + 0.3, 0.7, 0.7, TEAL, rounded=True)
        text(s, str(i + 1), x + 0.25, y + 0.33, 0.7, 0.6, 26, WHITE, True, PP_ALIGN.CENTER)
        text(s, head, x + 1.15, y + 0.28, 4.6, 0.5, 22, TEAL, True)
        text(s, q, x + 1.15, y + 0.82, 4.6, 1.2, 19, INK)


def s_bodymodels(sd, n, P, X):
    s = new_slide(sd, n)
    pic(s, P["smpl"], 0.6, 1.95, 1.9, 4.3, slide_no=n, note="thesis Figure 2.2(a): SMPL label of a 3DPW person")
    pic(s, P["anny"], 2.6, 1.95, 1.9, 4.3, slide_no=n, note="thesis Figure 2.2(c): converted Anny label, same person")
    text(s, "SMPL", 0.6, 6.25, 1.9, 0.4, 18, INK, True, PP_ALIGN.CENTER)
    text(s, "Anny", 2.6, 6.25, 1.9, 0.4, 18, INK, True, PP_ALIGN.CENTER)
    table(s, sd["table"], 4.9, 2.0, 7.9, [1.2, 1.6, 1.6], size=17, row_h=0.62)
    caption(s, sd["caption"], 4.9, 5.35, 7.9, 0.8)


def s_approach(sd, n, P, X):
    s = new_slide(sd, n)
    box(s, 0.55, 1.85, 8.55, 4.85, WHITE, rounded=True)
    pic(s, P["arch"], 0.7, 1.95, 8.25, 4.65, slide_no=n, note="thesis Figure 4.2 (architecture), cropped from the PDF")
    text(s, sd["bullets"], 9.4, 2.0, 3.45, 4.6, 19, INK, bullets=True, space=14)


def s_data(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.95, 12.15, [2.7, 1.9, 1.9, 3.6], size=17, row_h=0.6)
    text(s, sd["note"], 0.6, 5.85, 12.1, 0.8, 18, MUTED)


def s_conversion(sd, n, P, X):
    s = new_slide(sd, n)
    pic(s, P["label"], 0.55, 1.9, 5.6, 4.95, slide_no=n, note="thesis Figure 3.1: converted 3DPW label check")
    text(s, sd["bullets"], 6.5, 1.95, 6.3, 2.0, 20, INK, bullets=True, space=10)
    table(s, sd["table"], 6.5, 4.05, 6.3, [3.5, 1.7], size=16, row_h=0.5)
    caption(s, sd["caption"], 6.5, 6.15, 6.3, 0.7)


def s_teacher(sd, n, P, X):
    s = new_slide(sd, n)
    text(s, sd["bullets"], 0.6, 1.9, 6.1, 2.6, 19, INK, space=10)
    table(s, sd["table"], 6.95, 1.85, 5.85, [2.9, 1.5, 1.2], size=15, row_h=0.42)
    pic(s, P["holdout"], 0.6, 4.75, 9.2, 2.05, align="left", slide_no=n,
        note="thesis Figure 5.6 (holdout 579862): image, ground truth, initial model, teacher; tag band removed")
    for i, lab in enumerate(sd["panel_labels"]):
        text(s, lab, 0.6 + i * 2.3, 4.35, 2.3, 0.4, 16, INK, True, PP_ALIGN.CENTER)
    caption(s, sd["caption"], 9.95, 4.85, 2.85, 1.9, 15)


def s_student(sd, n, P, X):
    s = new_slide(sd, n)
    box(s, 0.55, 1.9, 8.1, 3.85, WHITE, rounded=True)
    pic(s, P["kd"], 0.7, 2.0, 7.8, 3.65, slide_no=n, note="thesis Figure 4.1 (teacher-student training), cropped")
    text(s, sd["body"], 0.6, 5.95, 8.0, 0.95, 18, INK)
    for i, (big, lab) in enumerate(sd["callouts"]):
        callout(s, 8.95, 1.9 + i * 1.45, 3.85, big, lab)
    caption(s, sd["caption"], 8.95, 6.25, 3.9, 0.6, 15)


def s_evaluation(sd, n, P, X):
    s = new_slide(sd, n)
    text(s, "Metrics", 0.6, 1.9, 6.0, 0.45, 20, TEAL, True)
    table(s, sd["metrics"], 0.6, 2.4, 6.1, [1.3, 4.0], size=16, row_h=0.62, header=False, bold_first_col=True,
          align_num=False)
    text(s, sd["testsets"], 0.6, 5.1, 6.1, 1.6, 18, INK, bullets=True, space=6)
    box(s, 7.05, 1.9, 5.75, 4.85, WHITE, rounded=True)
    text(s, "Fixed before training", 7.3, 2.05, 5.3, 0.45, 20, TEAL, True)
    text(s, sd["rules"], 7.3, 2.6, 5.3, 4.0, 19, INK, bullets=True, space=12)


def s_main(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.95, 12.15, [2.4, 1.2, 1.25, 1.25, 1.2, 1.25, 1.25], size=17, row_h=0.62,
          header_size=16)
    box(s, 0.6, 4.65, 12.15, 1.55, "FDF1E8", line=C_STUDENT[1:], rounded=True)
    text(s, sd["caveat"], 0.85, 4.75, 11.7, 1.4, 19, INK, space=4)
    caption(s, sd["caption"], 0.6, 6.3, 12.1, 0.6, 15)


def s_cost(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 6.3, 4.85
    X["cost"] = chart_cost(w, h)
    pic(s, X["cost"], 0.55, 1.9, w, h, slide_no=n, note="chart drawn by build_defence.py (thesis Table 5.1, 5.2)")
    table(s, sd["table"], 7.15, 1.95, 5.65, [2.5, 1.15, 1.35, 0.8], size=16, row_h=0.5)
    text(s, sd["body"], 7.15, 5.6, 5.65, 1.2, 18, INK)


def s_ablation(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.95, 12.15, [3.3, 1.5, 1.4, 1.35, 1.45, 1.45], size=17, row_h=0.6,
          highlight=[4], header_size=16)
    text(s, sd["bullets"], 0.6, 5.1, 12.1, 1.8, 19, INK, bullets=True, space=8)


def s_sensitivity(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 6.6, 4.4
    X["temp"] = chart_temperature(w, h)
    pic(s, X["temp"], 0.55, 1.9, w, h, slide_no=n, note="chart drawn by build_defence.py (thesis Table 5.5)")
    caption(s, sd["caption"], 0.6, 6.35, 6.5, 0.5, 15)
    text(s, "Training length", 7.45, 1.9, 5.3, 0.45, 20, TEAL, True)
    table(s, sd["table"], 7.45, 2.4, 5.35, [2.6, 1.2, 1.2], size=16, row_h=0.55)
    text(s, sd["body"], 7.45, 4.75, 5.35, 1.9, 18, INK, space=8)


def s_crowd(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 7.6, 4.85
    X["recall"], _ = chart_recall(w, h)
    pic(s, X["recall"], 0.55, 1.9, w, h, slide_no=n, note="chart drawn by build_defence.py (thesis Table 5.7)")
    text(s, sd["body"], 8.5, 2.0, 4.3, 1.5, 19, INK)
    text(s, "Not tested", 8.5, 3.75, 4.3, 0.45, 20, TEAL, True)
    text(s, sd["nottested"], 8.5, 4.25, 4.3, 2.5, 19, INK, bullets=True, space=8)


def s_shape(sd, n, P, X):
    s = new_slide(sd, n)
    text(s, "Teacher against the initial model (in the thesis)", 0.6, 1.9, 6.4, 0.45, 18, TEAL, True)
    table(s, sd["table"], 0.6, 2.4, 6.4, [3.2, 1.45, 1.45], size=15, row_h=0.55)
    text(s, sd["body"], 0.6, 5.3, 6.4, 1.5, 18, INK)
    box(s, 7.3, 1.9, 5.5, 4.95, WHITE, line=ORANGE_TAG, rounded=True, name="after_submission_box")
    box(s, 7.55, 2.05, 5.0, 0.5, ORANGE_TAG, rounded=True)
    text(s, sd["tag"], 7.55, 2.08, 5.0, 0.45, 18, WHITE, True, PP_ALIGN.CENTER, name="after_submission_tag")
    text(s, sd["tag_sub"], 7.55, 2.65, 5.0, 0.45, 16, INK, True)
    table(s, sd["tag_table"], 7.55, 3.1, 5.0, [2.4, 1.3, 1.3], size=15, row_h=0.5)
    text(s, sd["tag_note"], 7.55, 5.7, 5.0, 1.1, 15, MUTED)


def s_video(sd, n, P, X):
    s = new_slide(sd, n)
    pic(s, P["video"], 0.55, 1.9, 4.6, 4.95, slide_no=n, note="thesis Figure 5.5: frame 178 of the walking clip")
    table(s, sd["speed"], 5.45, 1.9, 7.35, [2.7, 2.2, 2.4], size=15, row_h=0.43)
    table(s, sd["filter"], 5.45, 4.2, 7.35, [3.4, 1.9, 2.0], size=15, row_h=0.43)
    text(s, sd["body"], 5.45, 6.0, 7.35, 0.9, 16, INK)


def s_qualitative(sd, n, P, X):
    s = new_slide(sd, n)
    pic(s, P["stage"], 0.55, 2.35, 12.25, 3.7, slide_no=n,
        note="thesis Figure 5.4 (stage photo): input, student, released baseline; label band removed")
    for i, lab in enumerate(sd["panel_labels"]):
        text(s, lab, 0.55 + i * 4.083, 1.9, 4.083, 0.45, 18, INK, True, PP_ALIGN.CENTER)
    text(s, sd["body"], 0.6, 6.15, 12.1, 0.8, 18, INK)


def s_limits(sd, n, P, X):
    s = new_slide(sd, n)
    for i, (head, sub) in enumerate(sd["items"]):
        col, row = i % 3, i // 3
        x, y = 0.6 + col * 4.1, 2.0 + row * 2.4
        box(s, x, y, 3.85, 2.15, WHITE, rounded=True)
        text(s, head, x + 0.22, y + 0.2, 3.45, 0.9, 21, NAVY, True, space=0)
        text(s, sub, x + 0.22, y + 1.15, 3.45, 0.95, 16, MUTED, space=0)


def s_conclusion(sd, n, P, X):
    s = new_slide(sd, n)
    for i, (head, ans) in enumerate(sd["answers"]):
        y = 1.95 + i * 1.0
        box(s, 0.6, y, 12.15, 0.88, WHITE, rounded=True)
        box(s, 0.75, y + 0.16, 0.56, 0.56, TEAL, rounded=True)
        text(s, str(i + 1), 0.75, y + 0.17, 0.56, 0.5, 20, WHITE, True, PP_ALIGN.CENTER)
        text(s, head, 1.5, y + 0.2, 2.6, 0.5, 19, TEAL, True)
        text(s, ans, 4.1, y + 0.2, 8.55, 0.55, 19, INK)
    text(s, sd["future"], 0.6, 6.05, 12.1, 0.8, 19, NAVY, True)


def s_backup(sd, n, P, X):
    s = new_slide(sd, n, dark=True)
    text(s, sd["title"], 0.9, 2.8, 11.5, 1.0, 44, WHITE, True)
    text(s, sd["subtitle"], 0.9, 3.9, 11.5, 0.8, 22, "BFE3E8")


def s_b_depth(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 5.6, 4.85
    X["depth"], X["depth_fits"] = chart_depth(w, h)
    pic(s, X["depth"], 0.55, 1.9, w, h, slide_no=n, note="chart drawn by build_defence.py (data/holdout_per_person_*.csv)")
    text(s, sd["body"], 6.45, 1.9, 6.35, 1.3, 18, INK)
    table(s, sd["table"], 6.45, 3.2, 6.35, [2.5, 1.9, 1.9], size=15, row_h=0.5)
    caption(s, sd["caption"], 6.45, 5.3, 6.35, 1.4, 15)


def s_b_neck(sd, n, P, X):
    s = new_slide(sd, n)
    box(s, 0.55, 1.9, 6.6, 3.1, WHITE, rounded=True)
    pic(s, P["neck"], 0.65, 1.97, 6.4, 2.95, slide_no=n, note="thesis Figure 4.4 (neck chain), cropped")
    text(s, sd["body"], 0.6, 5.2, 6.5, 1.6, 18, INK)
    table(s, sd["table"], 7.4, 1.9, 5.4, [2.1, 1.1, 1.15, 1.05], size=15, row_h=0.62)
    caption(s, sd["caption"], 7.4, 5.2, 5.4, 1.5, 15)


def s_b_curves(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 12.2, 3.9
    X["curves"] = chart_curves(w, h)
    pic(s, X["curves"], 0.55, 1.9, w, h, slide_no=n, note="chart drawn by build_defence.py (data/loss_curves_student_e30/e60.csv)")
    text(s, sd["body"], 0.6, 5.95, 12.1, 0.95, 18, INK)


def s_b_temptest(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.9, 12.15, [2.4, 1.3, 1.4, 1.2, 1.3, 1.4], size=15, row_h=0.46, header_size=15)
    text(s, sd["body"], 0.6, 6.05, 12.1, 0.85, 17, INK)


def s_b_pheno(sd, n, P, X):
    s = new_slide(sd, n)
    w, h = 7.2, 4.95
    X["pheno"] = chart_pheno(w, h, [tuple(x) for x in sd["data"]])
    pic(s, X["pheno"], 0.55, 1.85, w, h, slide_no=n, note="chart drawn by build_defence.py (thesis Table H.3)")
    text(s, sd["body"], 8.1, 2.0, 4.7, 4.6, 19, INK, space=14)


def s_b_labels(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.9, 12.15, [4.4, 2.6, 2.6], size=16, row_h=0.5)
    text(s, sd["body"], 0.6, 5.55, 12.1, 1.3, 18, INK)


def s_b_names(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.8, 12.15, [3.6, 1.0, 2.6, 5.2], size=14, row_h=0.5, align_num=False)


def s_b_protocols(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.95, 12.15, [3.4, 3.2, 3.2], size=16, row_h=0.6)
    text(s, sd["body"], 0.6, 5.2, 12.1, 1.6, 18, INK, bullets=True, space=8)


def s_b_costfull(sd, n, P, X):
    s = new_slide(sd, n)
    table(s, sd["table"], 0.6, 1.95, 12.15, [2.4, 1.3, 2.0, 1.3, 1.3, 1.9], size=16, row_h=0.62, header_size=15)
    text(s, sd["body"], 0.6, 4.65, 12.1, 2.1, 18, INK, bullets=True, space=8)


def s_b_selection(sd, n, P, X):
    s = new_slide(sd, n)
    for i, (head, items) in enumerate(sd["columns"]):
        x = 0.6 + i * 4.1
        box(s, x, 1.95, 3.85, 4.85, WHITE, rounded=True)
        text(s, head, x + 0.22, 2.1, 3.45, 0.5, 20, TEAL, True)
        text(s, items, x + 0.22, 2.7, 3.45, 4.0, 17, INK, bullets=True, space=10)


# ---------------------------------------------------------------- checks
def load_macros():
    vals = {}
    for f in sorted(THESIS.glob("numbers*.tex")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line.split("%")[0].strip())
            if m:
                v = m.group(2).replace("\\ensuremath{", "").replace("}", "").replace("{", "")
                vals.setdefault(m.group(1), (v.strip(), f.name))
    return vals


def norm(v):
    return v.replace(",", "").replace("\u2212", "-").replace("+", "").replace(" ", "").replace("~", "")


def thesis_text():
    out = subprocess.run(["pdftotext", "-layout", str(PDF_SUBMITTED), "-"], capture_output=True, text=True, check=True)
    return out.stdout


NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def slide_strings(slide):
    out = []
    for sh in slide.shapes:
        if sh.name == "slideno":
            continue
        if sh.has_text_frame:
            out.append(sh.text_frame.text)
        if sh.has_table:
            for row in sh.table.rows:
                for c in row.cells:
                    out.append(c.text_frame.text)
    return out


def check(order):
    macros = load_macros(); ttext = thesis_text()
    ttext_n = norm(ttext)
    extra_files = {}
    problems, records = [], []
    S = {sd["id"]: sd for sd in CONTENT["slides"]}
    for n, (sid, slide) in enumerate(zip(order, prs.slides), 1):
        sd = S[sid]
        declared = {}
        for v, src in sd.get("numbers", []):
            declared[norm(v)] = (v, src)
            if src.startswith("macro:"):
                name = src[6:]
                if name not in macros:
                    problems.append(f"slide {n}: macro {name} not found"); continue
                mv, mf = macros[name]
                if norm(mv) != norm(v):
                    problems.append(f"slide {n}: {v} differs from macro {name} = {mv}")
                where = f"\\{name} ({mf})"
            elif src.startswith("file:"):
                path = REPO / src[5:].split("#")[0]
                txt = extra_files.setdefault(path, path.read_text(encoding="utf-8"))
                if norm(v) not in norm(txt):
                    problems.append(f"slide {n}: {v} not found in {src[5:]}")
                where = src[5:]
            else:
                where = src
            in_thesis = norm(v) in ttext_n
            tagged = sd.get("after_submission") and src.startswith("file:")
            if not in_thesis and not tagged:
                problems.append(f"slide {n}: {v} not found in the submitted thesis text")
            records.append((n, sd["title"], v, where, "submitted thesis" if in_thesis else "after submission"))
        # every number printed on the slide must be declared (small structural integers excepted)
        for st in slide_strings(slide):
            for tok in NUM_RE.findall(st):
                t = norm(tok)
                if t in declared or (t.isdigit() and int(t) <= 10):
                    continue
                problems.append(f"slide {n}: number '{tok}' on the slide has no declared source")
    return problems, records


def check_layout():
    issues = []
    for n, s in enumerate(prs.slides, 1):
        if not s.has_notes_slide or not s.notes_slide.notes_text_frame.text.strip():
            issues.append(f"slide {n}: no speaker notes")
        for sh in s.shapes:
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > prs.slide_width + 10 or sh.top + sh.height > prs.slide_height + 10:
                issues.append(f"slide {n}: shape '{sh.name}' outside the slide")
            frames = []
            if sh.has_text_frame:
                frames.append(("text", sh.text_frame))
            if sh.has_table:
                frames += [("table", c.text_frame) for row in sh.table.rows for c in row.cells]
            for kind, tf in frames:
                for p in tf.paragraphs:
                    for r in p.runs:
                        if r.font.size is None or not r.text.strip():
                            continue
                        pt = r.font.size.pt
                        floor = MIN_TABLE if kind == "table" or sh.name in ("footer", "slideno", "section") else 14
                        if pt < floor:
                            issues.append(f"slide {n}: {pt} pt text '{r.text[:30]}'")
    return issues


def body_words(sd):
    keys = ["bullets", "body", "caveat", "note", "rules", "testsets", "nottested"]
    words = 0
    for k in keys:
        v = sd.get(k)
        if isinstance(v, list):
            v = " ".join(v)
        if v:
            words += len(re.findall(r"\S+", v.replace("**", "")))
    return words


# ---------------------------------------------------------------- text outputs
def write_notes(order):
    S = {sd["id"]: sd for sd in CONTENT["slides"]}
    L = ["# Speaker notes: master's thesis defence", "",
         "Muhammad Saad Najib, *Multi-Person Human Mesh Recovery with the Anny Body Model*. "
         "Generated by `build_defence.py` from `slide_content.json`; the same text is stored as each slide's "
         "speaker notes in `Najib_defence.pptx`. Main slides: about 60 to 90 seconds each; backup slides only on request.",
         ""]
    for n, sid in enumerate(order, 1):
        sd = S[sid]
        words = len(sd["notes"].split())
        L += [f"## Slide {n}: {sd['title']}", "", f"*About {round(words / 2.1 / 5) * 5} seconds ({words} words).*"
              if sd.get("part") == "main" else "*Backup slide.*", ""]
        L += [sd["notes"].strip(), ""]
    (HERE / "Speaker_notes.md").write_text("\n".join(L), encoding="utf-8")


def write_readme(order, records):
    S = {sd["id"]: sd for sd in CONTENT["slides"]}
    L = ["# Master's thesis defence, December 2026", "",
         "Defence talk for *Multi-Person Human Mesh Recovery with the Anny Body Model* (master's thesis, "
         "Muhammad Saad Najib, RPTU University Kaiserslautern-Landau; reviewers Prof. Dr. Didier Stricker and "
         "Muhammad Saif Ullah Khan). The talk is planned for 20 minutes: 20 main slides, a backup divider and "
         "10 backup slides.", "",
         "## Files", "",
         "| File | What it is |", "|---|---|",
         "| `build_defence.py` | generator (python-pptx and matplotlib); also checks numbers, fonts, bounds and notes |",
         "| `slide_content.json` | titles, body text, tables, speaker notes and the source of every number |",
         "| `Najib_defence.pptx` | the deck, 16:9, speaker notes on every slide |",
         "| `Najib_defence.pdf` | PDF export of the deck (LibreOffice) |",
         "| `Speaker_notes.md` | what to say on each slide (same text as the slide notes) |",
         "| `Likely_questions.md` | 15 likely examiner questions with short answers and thesis sections |",
         "| `figures/` | charts and image crops written by the generator |",
         "| `validation.txt` | result of the last build's checks |", "",
         "## How to rebuild", "",
         "From the repository root:", "", "```bash",
         "python3 docs/presentations/2026-12_defence/build_defence.py          # pptx, figures, notes, README",
         "python3 docs/presentations/2026-12_defence/build_defence.py --pdf    # also the PDF via soffice",
         "```", "",
         "The PDF step runs `soffice --headless --convert-to pdf --outdir docs/presentations/2026-12_defence "
         "docs/presentations/2026-12_defence/Najib_defence.pptx`. Requirements: python-pptx 1.0.2, matplotlib, "
         "Pillow, numpy, poppler-utils (`pdftoppm`, `pdftotext`), LibreOffice. Edit text in `slide_content.json`, "
         "not in the pptx, and rebuild; the generator refuses no build but writes every failed check to "
         "`validation.txt` and prints it.", "",
         "Each slide is checked against the submitted thesis (`docs/thesis/thesis_draft_2026-11-13.pdf`): "
         "every number printed on a slide must be declared in `slide_content.json` with its source, a declared macro "
         "must have exactly that value in `docs/thesis/numbers*.tex`, and the value must occur in the text of the "
         "submitted PDF. The only exception is the box tagged \"Result obtained after submission\" on slide 16, whose "
         "student values come from `docs/thesis/data/rh_summary_student.txt` and the \"30 Nov 2026\" section of "
         "`docs/thesis/data/CLUSTER_ANSWERS.md`. Small integers up to 10 (list numbers, counts such as \"four bones\") "
         "are not checked.", "",
         "## Slides", "", "| No. | Title | Part |", "|---|---|---|"]
    for n, sid in enumerate(order, 1):
        L.append(f"| {n} | {S[sid]['title']} | {S[sid].get('part', '')} |")
    L += ["", "## Sources of the numbers", "",
          "Slide, value as printed, source (macro and its file in `docs/thesis/`, or a thesis table or data file), and "
          "whether the value is in the submitted thesis.", "",
          "| Slide | Value | Source | In |", "|---|---|---|---|"]
    for n, title, v, where, inn in records:
        L.append(f"| {n} | {v} | {where} | {inn} |")
    L += ["", "## Images used", "", "| Slide | File | What it shows |", "|---|---|---|"]
    for n, path, note in IMAGES_USED:
        L.append(f"| {n} | `{path.relative_to(REPO)}` | {note} |")
    L += ["", "Crops: `figures/thesis_fig4-*.png` are cut at 300 dpi from pages 29, 30 and 35 of the submitted PDF; "
          "`figures/holdout_579862_panels.jpg`, `depth_579862_panels.jpg` and `stage_photo_panels.jpg` are the thesis "
          "montages with their printed label band removed (the bands carried internal run names); the slide adds "
          "plain labels instead. Charts are drawn by the generator at 200 dpi in colour-blind-safe colours "
          "(#0072B2, #D55E00, #009E73, #555555).", ""]
    (HERE / "README.md").write_text("\n".join(L), encoding="utf-8")


def export_pdf():
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(HERE / "Najib_defence.pptx")],
                   check=True, timeout=600)


if __name__ == "__main__":
    order, extra = build()
    out = HERE / "Najib_defence.pptx"
    prs.save(out)
    problems, records = check(order)
    layout = check_layout()
    S = {sd["id"]: sd for sd in CONTENT["slides"]}
    wc = [f"slide {n}: {body_words(S[sid])} body words" for n, sid in enumerate(order, 1)
          if S[sid].get("part") == "main" and body_words(S[sid]) > 40]
    fits = extra.get("depth_fits", {})
    report = [f"{len(prs.slides)} slides: {sum(1 for s in S.values() if s.get('part') == 'main')} main, "
              f"1 backup divider, {sum(1 for s in S.values() if s.get('part') == 'backup')} backup.",
              f"Speaker notes on every slide: {'yes' if not any('notes' in i for i in layout) else 'NO'}.",
              f"Number check: {len(records)} declared values, {len(problems)} problems.",
              f"Layout check (bounds, minimum font sizes): {len(layout)} problems.",
              "Depth-chart fits recomputed from the CSVs: " + ", ".join(f"{k} slope {a:.3f} intercept {b:.3f} n={m}"
                                                                      for k, (a, b, m) in fits.items()),
              "Main slides above 40 body words: " + ("none" if not wc else "; ".join(wc))]
    report += problems + layout
    (HERE / "validation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_notes(order)
    write_readme(order, records)
    print("\n".join(report))
    if "--pdf" in sys.argv:
        export_pdf()
