#!/usr/bin/env bash
# Bring a second checkout (the supervisor's repository) in line with this one, without deleting anything:
#   1. copies the README and the five files whose note paths changed (docs/notes/...);
#   2. adds the thesis source AS SUBMITTED (commit THESIS_COMMIT) under docs/thesis/, without internal
#      revision notes, old drafts and old PDFs;
#   3. moves figure zips and old figure folders from the repository root into archive/outputs/ (git mv).
# It stages the changes in the target and prints what to run next. It never commits, pushes or deletes.
#
# Usage (from the root of this repository):
#   bash scripts/tools/sync_supervisor_repo.sh /netscratch/najib/m_github/multi-hmr
set -euo pipefail

TARGET="${1:?usage: sync_supervisor_repo.sh <path of the other checkout>}"
THESIS_COMMIT="${THESIS_COMMIT:-f9a136a}"   # thesis source of 13 Nov 2026, the submitted state
SRC="$(git rev-parse --show-toplevel)"

[ -d "$TARGET/.git" ] || { echo "REFUSED: $TARGET is not a git checkout"; exit 1; }
[ "$(cd "$TARGET" && pwd -P)" != "$(cd "$SRC" && pwd -P)" ] || { echo "REFUSED: target is this repository"; exit 1; }
git -C "$SRC" cat-file -e "${THESIS_COMMIT}^{commit}" 2>/dev/null \
  || { echo "REFUSED: commit $THESIS_COMMIT not found here; run 'git fetch origin' first"; exit 1; }

echo "== 1. README and files with updated note paths"
for f in README.md docs/model_names.md docs/experiments_plan.md slurm/experiments/exp7_final_model.sh \
         slurm/diagnostics/eval_relative_human.sh scripts/diagnostics/eval_relative_human.py; do
  mkdir -p "$TARGET/$(dirname "$f")"
  cp "$SRC/$f" "$TARGET/$f"
  git -C "$TARGET" add -- "$f"
  echo "   copied $f"
done

echo "== 2. thesis source as submitted (commit $THESIS_COMMIT)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git -C "$SRC" archive "$THESIS_COMMIT" docs/thesis | tar -x -C "$TMP"
( cd "$TMP/docs/thesis"
  rm -rf draft_2026-10_original
  rm -f REVISION_BRIEF_2026-11-12.md REVIEW_LOG.md REWRITE_PLAN.md STYLE_GUIDE.md \
        EDITORIAL_REVISION_2026-11-08.md SUPERVISOR_REVISION_2026-10-22.md validation_2026-11-08.txt \
        thesis_2026-10-19.pdf thesis_long_2026-10-19.pdf thesis_draft_2026-11-08.pdf \
        Najib_thesis_Overleaf_complete.zip README.md tables/draft_*.tex )
mkdir -p "$TARGET/docs/thesis"
( cd "$TMP" && find docs/thesis -type f -print0 ) | while IFS= read -r -d '' f; do
  mkdir -p "$TARGET/$(dirname "$f")"
  cp "$TMP/$f" "$TARGET/$f"
  git -C "$TARGET" add -f -- "$f"
done
echo "   $(cd "$TMP" && find docs/thesis -type f | wc -l) thesis files copied and staged"

echo "== 3. figure zips and old figure folders -> archive/outputs/"
for p in thesis_figs_batch1.zip thesis_figs_batch2.zip thesis_figs_batch2a.zip thesis_figs_batch2b.zip \
         thesis_figs_batch2c.zip thesis_fig_holdout thesis_fig_holdout_v1 compare_depth; do
  if [ -e "$TARGET/$p" ] && [ -n "$(git -C "$TARGET" ls-files -- "$p" | head -1)" ]; then
    mkdir -p "$TARGET/archive/outputs"
    git -C "$TARGET" mv -- "$p" "archive/outputs/$p"
    echo "   moved $p"
  else
    echo "   skipped $p (not tracked there)"
  fi
done

echo
echo "== staged in $TARGET:"
git -C "$TARGET" status -s | grep -v '^??' | awk '{print $1}' | sort | uniq -c
echo
echo "Nothing was committed. If the summary looks right, run:"
echo "  cd $TARGET"
echo "  git commit -m \"Thesis source as submitted, README with the ablation result, root tidied\""
echo "  git push origin main"
