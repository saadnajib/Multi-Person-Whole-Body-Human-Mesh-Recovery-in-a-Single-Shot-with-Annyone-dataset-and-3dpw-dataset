#!/usr/bin/env python3
"""Build two zip files for the supervisor: the converted 3DPW-Anny labels and the model checkpoints of the thesis.

Run from the repository root on the cluster:
    python scripts/tools/package_for_supervisor.py --check          # lists every file, its size and what is missing
    python scripts/tools/package_for_supervisor.py --out /netscratch/najib/thesis_release

Output (in --out):
    3DPW-Anny_labels_v23.zip      converted labels (no images: the 3DPW images keep their own licence)
    thesis_checkpoints.zip        one folder per model, named "<identifier>_<descriptive name>" as in thesis Table A.1
    MANIFEST.txt                  what is in each zip, source paths, sizes and SHA-256 sums (also inside each zip)

Checkpoints are stored without compression (they do not compress); ZIP64 is used, so files over 4 GB are fine.
Nothing is deleted or moved; the script only reads the run folders and writes into --out.
"""
import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

# (folder name in the zip, thesis identifier, main-text name, checkpoint path, run folder with its correction files)
MODELS = [
    ("Base_initial-model", "Base", "the initial model",
     "logs/anny_model/anny_s2_shape_v5/checkpoints/00099.pt", "logs/anny_model/anny_s2_shape_v5"),
    ("Control_uncorrected-teacher", "Control", "the teacher without corrections",
     "results/experiments/exp7_final_model/v5_root_dist1_nofix_v23_e10/train/checkpoints/00009.pt",
     "results/experiments/exp7_final_model/v5_root_dist1_nofix_v23_e10"),
    ("Final_teacher", "Final", "the teacher",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10/train/checkpoints/00009.pt",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10"),
    ("Final-masked_teacher-full-shape-mask", "Final-masked", "the teacher with full shape mask",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10_shpmask/train/checkpoints/00009.pt",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10_shpmask"),
    ("Final-partial-mask_teacher-partial-shape-mask", "Final-partial-mask", "the teacher with partial shape mask",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10_shpmask_noage/train/checkpoints/00009.pt",
     "results/experiments/exp7_final_model/v5_pc_dist5_bonefix_v23_e10_shpmask_noage"),
    ("Student_student", "Student", "the student",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30/train/checkpoints/00029.pt",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30"),
    ("Student-60_60-epoch-student", "Student-60", "the 60-epoch student",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e60/train/checkpoints/00059.pt",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e60"),
    ("Student-noKD_student-without-distillation-losses", "Student-noKD", "the student without distillation losses",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_nokd/train/checkpoints/00029.pt",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_nokd"),
    ("ViT-B-noTeacher_vit-b-model-without-teacher", "ViT-B-noTeacher", "the ViT-B model without teacher",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_supervised/train/checkpoints/00029.pt",
     "results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_supervised"),
]
# temperature sweep, only with --with-sweep (five more ViT-B checkpoints)
SWEEP = [(f"Student-T{t}_student-temperature-{t}", f"Student, T={t}", f"the student at temperature {t}",
          f"results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_kdT{t}_sweep/train/checkpoints/00029.pt",
          f"results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30_kdT{t}_sweep")
         for t in (1, 2, 4, 8, 16)]
# small files kept next to each checkpoint: the bone corrections needed to use it, and the run's recorded settings
SIDE_FILES = ("bone_fix.json", "teacher_bone_fix.json", "student_fix_arg.txt", "settings.txt", "final_table.json")
# the teacher's own correction at inference, as the student runs measured and stored it
EXTRA = {"Base": [],
         "Final": [("results/experiments/exp8_distill_vitb/student_vitb_from_v5_pc_dist5_bonefix_v23_e10_00009_e30/"
                    "teacher_bone_fix.json", "bone_fix_at_inference.json")]}
LABELS = "threedpw_anny_v23/labels"


def bone_fix_from_settings(settings, root):
    """Return the JSON passed as --bone_fix in a run's recorded train.py command, if it exists."""
    if not settings.is_file():
        return None
    words = settings.read_text(errors="replace").replace("=", " ").split()
    for i, w in enumerate(words[:-1]):
        if w == "--bone_fix" and words[i + 1].endswith(".json"):
            q = Path(words[i + 1].strip("'\""))
            q = q if q.is_absolute() else root / q
            return q if q.is_file() else None
    return None
RELEASED = ("Multi-HMR-Anny_released-baseline", "Multi-HMR-Anny", "the released baseline",
            "models/multiHMR/multiHMR_672_L_anny.pt", None)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def gb(n):
    return f"{n / 1e9:.2f} GB"


def model_readme(entries):
    lines = ["Model checkpoints of the master's thesis 'Multi-Person Human Mesh Recovery with the Anny Body Model'",
             "(Muhammad Saad Najib). Folder names: <identifier used in the thesis appendix>_<name used in the main text>.",
             "Each folder holds the checkpoint and, where the run produced them, its bone correction (bone_fix.json,",
             "needed at inference for the teacher and the students), the recorded settings and the final result table.",
             "Teacher runs: bone_fix_used_in_training.json is the correction they were trained with; for Final,",
             "bone_fix_at_inference.json is the correction used when it is evaluated. Base's own correction is the",
             "file Final was trained with (estimated on Base), so it is the same as Final's bone_fix_used_in_training.json.",
             "", "Folder | thesis identifier | main-text name | source path on the cluster"]
    lines += [f"{e[0]} | {e[1]} | {e[2]} | {e[3]}" for e in entries]
    lines += ["", "Models are described in thesis Table A.1 (model names and run identifiers) and Table A.2 (runs).",
              "Load them with this repository's model.py / train.py (see README, 'Student image and video comparisons')."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/netscratch/najib/thesis_release")
    ap.add_argument("--check", action="store_true", help="only list files, sizes and missing items")
    ap.add_argument("--with-sweep", action="store_true", help="also add the five temperature-sweep checkpoints")
    ap.add_argument("--with-released", action="store_true", help="also add NAVER's released checkpoint")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 sums (faster)")
    a = ap.parse_args()

    root = Path.cwd()
    if not (root / "train.py").exists():
        sys.exit("REFUSED: run this from the repository root (train.py not found)")
    entries = MODELS + (SWEEP if a.with_sweep else []) + ([RELEASED] if a.with_released else [])

    # ---- collect
    missing, ckpt_files, total_ckpt = [], [], 0
    for folder, ident, name, ckpt, run in entries:
        p = root / ckpt
        if not p.is_file():
            missing.append(f"{ident}: {ckpt}")
            continue
        files = [(p, f"{folder}/{p.name}")]
        if run:
            for s in SIDE_FILES:
                q = root / run / s
                if q.is_file():
                    files.append((q, f"{folder}/{s}"))
            # the bone correction a teacher run was trained with is recorded only as a --bone_fix path in settings.txt
            bf = bone_fix_from_settings(root / run / "settings.txt", root)
            if bf is not None:
                files.append((bf, f"{folder}/bone_fix_used_in_training.json"))
        for src, arc in EXTRA.get(ident, ()):
            q = root / src
            if q.is_file():
                files.append((q, f"{folder}/{arc}"))
        for q, _ in files:
            total_ckpt += q.stat().st_size
        ckpt_files.append((folder, ident, name, ckpt, files))
    lab = root / LABELS
    label_files = sorted(q for q in lab.rglob("*") if q.is_file()) if lab.is_dir() else []
    if not label_files:
        missing.append(f"labels: {LABELS}")
    total_lab = sum(q.stat().st_size for q in label_files)

    print(f"== checkpoints: {len(ckpt_files)} of {len(entries)} models found, {gb(total_ckpt)}")
    for folder, ident, name, ckpt, files in ckpt_files:
        print(f"   {folder:52s} {gb(sum(q.stat().st_size for q, _ in files)):>9s}  ({len(files)} files)")
    print(f"== labels: {len(label_files)} files in {LABELS}, {gb(total_lab)}")
    if missing:
        print("== MISSING (not packed):")
        for m in missing:
            print("   " + m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True) if not a.check else None
    if a.check:
        st = os.statvfs(out if out.exists() else out.parent)
        print(f"== free space at {out if out.exists() else out.parent}: {gb(st.f_bavail * st.f_frsize)}; "
              f"needed about {gb(total_ckpt + total_lab)}")
        print("Nothing written (--check).")
        return

    for z in ("thesis_checkpoints.zip", "3DPW-Anny_labels_v23.zip"):
        if (out / z).exists():
            sys.exit(f"REFUSED: {out / z} already exists; choose another --out or remove it yourself")

    manifest = ["thesis_checkpoints.zip", "folder/file | size (bytes) | sha256 | source"]
    with zipfile.ZipFile(out / "thesis_checkpoints.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr("README.txt", model_readme([e[:4] for e in ckpt_files]))
        for folder, ident, name, ckpt, files in ckpt_files:
            for q, arc in files:
                print(f"   adding {arc}", flush=True)
                z.write(q, arc)
                manifest.append(f"{arc} | {q.stat().st_size} | {'-' if a.no_hash else sha256(q)} | {q.relative_to(root)}")
        if missing:
            z.writestr("MISSING.txt", "\n".join(missing) + "\n")

    lab_readme = ("Converted 3DPW labels in the Anny body model (label set v2.3, 'converted 3DPW' in the thesis).\n"
                  "Per-image label files in AnnyOne format and the split index files (index_train/validation/test.txt):\n"
                  "5,882 training, 2,622 validation and 8,190 test images. Each person was fitted once per sequence\n"
                  "(pose per sampled frame, one shared body shape; age fixed at 0.55), see thesis Chapter 3 and Appendix G.\n"
                  "The images are NOT included: they belong to 3DPW (von Marcard et al., ECCV 2018) and keep its licence;\n"
                  "download 3DPW separately. The labels are derived from 3DPW and subject to the same licence terms.\n")
    manifest += ["", "3DPW-Anny_labels_v23.zip", f"{len(label_files)} files from {LABELS}, {total_lab} bytes"]
    with zipfile.ZipFile(out / "3DPW-Anny_labels_v23.zip", "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr("README.txt", lab_readme)
        for q in label_files:
            z.write(q, "3DPW-Anny_labels_v23/" + str(q.relative_to(lab)))
    (out / "MANIFEST.txt").write_text("\n".join(manifest) + "\n")
    for zname in ("thesis_checkpoints.zip", "3DPW-Anny_labels_v23.zip"):
        with zipfile.ZipFile(out / zname) as z:
            bad = z.testzip()
        print(f"== {out / zname}: {gb((out / zname).stat().st_size)}, check {'OK' if bad is None else 'FAILED at ' + bad}")
    print(f"== {out / 'MANIFEST.txt'}")


if __name__ == "__main__":
    main()
