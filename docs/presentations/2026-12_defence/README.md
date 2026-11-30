# Master's thesis defence, December 2026

Defence talk for *Multi-Person Human Mesh Recovery with the Anny Body Model* (master's thesis, Muhammad Saad Najib, RPTU University Kaiserslautern-Landau, Department of Computer Science; reviewers Prof. Dr. Didier Stricker and Muhammad Saif Ullah Khan). The deck is built on the author's final supervisor presentation (`source/final_supervisor_presentation.pptx`), keeping its master, theme, slides, speaker notes and video, and adds the slides the defence needs in the same visual language.

Planned for 20 minutes: 22 main slides, a backup divider and 15 backup slides.

## Files

| File | What it is |
|---|---|
| `build_defence.py` | generator: opens the base deck, applies the edits, adds slides, reorders, checks |
| `slide_content.json` | talk order, edits of kept slides, elements of new slides, notes, number sources |
| `source/final_supervisor_presentation.pptx` | the author's base deck (input, never modified) |
| `Najib_defence.pptx` / `Najib_defence.pdf` | the defence deck (16:9) and its PDF export |
| `Speaker_notes.md` | what to say on each slide (same text as the slide notes) |
| `Likely_questions.md` | 15 likely examiner questions with short answers and thesis sections |
| `figures/` | charts and image crops written by the generator |
| `validation.txt` | result of the last build's checks |

## How to rebuild

From the repository root:

```bash
python3 docs/presentations/2026-12_defence/build_defence.py          # pptx, figures, notes, README
python3 docs/presentations/2026-12_defence/build_defence.py --pdf    # also the PDF
```

`--pdf` runs `soffice --headless --convert-to pdf --outdir docs/presentations/2026-12_defence docs/presentations/2026-12_defence/Najib_defence.pptx`. Requirements: python-pptx 1.0.2, matplotlib, numpy, Pillow, poppler-utils (`pdftoppm`, `pdftotext`), LibreOffice. Every build starts again from the unchanged base deck, so it can be re-run any number of times. To change text, edit `slide_content.json` and rebuild. The deck uses the base deck's font (Aptos); LibreOffice substitutes Inter when Aptos is not installed, so check the final look in PowerPoint.

Checks run on every build (results in `validation.txt`): every number printed on a slide must be declared in `slide_content.json` with its source; a declared macro must have exactly that value in `docs/thesis/numbers*.tex`; and the value must occur in the text of the submitted thesis (`docs/thesis/thesis_draft_2026-11-13.pdf`). Exceptions: the box tagged "Result obtained after submission" (slide 19), whose student values come from `docs/thesis/data/rh_summary_student.txt` and the "30 Nov 2026" section of `docs/thesis/data/CLUSTER_ANSWERS.md`; and one value marked "number file only" below. Integers up to 10 are not checked. Also checked: shapes inside the slide, speaker notes on every slide, text of new slides at 14 pt or more.

## Slides

| No. | Title | Part | Origin |
|---|---|---|---|
| 1 | Multi-Person Human Mesh Recovery with the Anny Body Model | main | supervisor deck slide 1 |
| 2 | Problem statement | main | supervisor deck slide 2 |
| 3 | Research questions | main | new |
| 4 | SMPL and Anny | main | new |
| 5 | Baseline model architecture (Multi-HMR) | main | supervisor deck slide 3 |
| 6 | Dataset | main | supervisor deck slide 14 |
| 7 | How the 3DPW labels were converted | main | supervisor deck slide 15 |
| 8 | Converted labels on a real frame | main | supervisor deck slide 17 |
| 9 | Teacher corrections | main | new |
| 10 | student - teacher Architecture | main | supervisor deck slide 5 |
| 11 | Training Losses: What the Model Learns | main | supervisor deck slide 7 |
| 12 | EVALUATION METRICS | main | supervisor deck slide 10 |
| 13 | Results: a real photograph | main | supervisor deck slide 11 |
| 14 | Results: accuracy | main | supervisor deck slide 12 |
| 15 | Results: accuracy against cost | main | new |
| 16 | Ablation: what the teacher contributes | main | new |
| 17 | Sensitivity on validation data | main | new |
| 18 | Several people per image | main | new |
| 19 | Body shape on real photographs | main | new |
| 20 | Video: temporal filtering | main | supervisor deck slide 18 |
| 21 | Limitations | main | new |
| 22 | Conclusion | main | supervisor deck slide 19 |
| 23 | Backup | divider | new |
| 24 | Training process (knowledge distillation) | backup | supervisor deck slide 4 |
| 25 | Training process of student (knowledge distillation) | backup | supervisor deck slide 6 |
| 26 | Loss Functions | backup | supervisor deck slide 8 |
| 27 | at inference  | backup | supervisor deck slide 9 |
| 28 | Conversion: virtual joints | backup | supervisor deck slide 16 |
| 29 | Results: model cost | backup | supervisor deck slide 13 |
| 30 | Backup: depth placement | backup | new |
| 31 | Backup: neck and bone correction | backup | new |
| 32 | Backup: training curves | backup | new |
| 33 | Backup: temperature, test set | backup | new |
| 34 | Backup: shape on synthetic images | backup | new |
| 35 | Backup: label-set history | backup | new |
| 36 | Backup: model names | backup | new |
| 37 | Backup: evaluation protocols | backup | new |
| 38 | Backup: selection protocol | backup | new |

## Changes to the author's existing slides

Every kept slide also received a slide number (bottom right); nothing else changed unless listed here. Slides of the base deck that are not listed with changes are unchanged apart from their position.

- **Slide 1** (base deck slide 1): Title set to the thesis title (was 'multi-person human mesh recovery with the Anny body model, AnnyOne and 3DPW'). Title box made shorter; author, 'Master's thesis defence', university and reviewers added below it. Speaker notes added (the slide had none).
- **Slide 2** (base deck slide 2): unchanged
- **Slide 5** (base deck slide 3): Title typo fixed: 'Baseline model architecture (original mutihmr)' -> 'Baseline model architecture (Multi-HMR)'. Notes: 'our external reference is specifically NAVER's released Anny checkpoint' -> uses the thesis name 'the released baseline'.
- **Slide 6** (base deck slide 14): Moved before the training slides. '100-image  holdout' -> '100-image holdout (222 people, no children)'. Line added under the cards: Relative Human validation (635 photographs, 2,130 people), evaluation only. Speaker notes added (the slide had none).
- **Slide 7** (base deck slide 15): Title shortened to 'How the 3DPW labels were converted' (the old title did not fit its box or repeated on three slides).
- **Slide 8** (base deck slide 17): Line added under the result: what the converted labels cannot constrain (gender from 3DPW, age fixed at 0.55, 8 constant shape values, hands and upper neck at rest). Speaker notes added (the slide had none). Title shortened to 'Converted labels on a real frame' (the old title did not fit its box or repeated on three slides).
- **Slide 10** (base deck slide 5): Line added under the diagram: the student's cost against the teacher (3.14x fewer parameters, 3.19x fewer FLOPs, 2.10x faster).
- **Slide 11** (base deck slide 7): unchanged
- **Slide 12** (base deck slide 10): unchanged
- **Slide 13** (base deck slide 11): Picture made smaller to make room for a message line and a caption. Message line added: both models find all three people. Caption added: no ground truth; the image label 'Original Multi-HMR-Anny (NAVER)' is the released baseline. Speaker notes added (the slide had none).
- **Slide 14** (base deck slide 12): Title 'Results (PVE/PA-pve)' -> 'Results: accuracy'. Model names: 'Teacher (Final, ViT-L)' -> 'Teacher (ViT-L)' (run name removed); 'Original NAVER baseline' -> 'Released baseline'. 3DPW recall '99.0%' / '97.0%' -> '99%' / '97%', the rounding of thesis Table 5.1. Rows made lower; message line and a fairness box added (different training data, baseline holdout value potentially in-sample, a lower PVE does not show a better architecture). Speaker notes rewritten: 'improves PVE and joint accuracy over the original baseline' -> 'has a lower PVE and MPJPE than the released baseline', plus the fairness caveat.
- **Slide 20** (base deck slide 18): Video made smaller; two small tables added below it: speed (model inference against per-frame time with preprocessing) and smoothness (raw against filtered), with the statement that nothing is end-to-end and no real-time claim is made. Notes: typo 'We it reduce the sudden size changes.' -> 'It reduces the sudden size changes.'; one paragraph on speed and the missing real-time claim added. Title shortened to 'Video: temporal filtering' (the old title did not fit its box or repeated on three slides).
- **Slide 22** (base deck slide 19): Content replaced: the old paragraph ('Multi-HMR reconstructs multiple complete human bodies ... a smaller distilled student ...') is replaced by the four research questions with a one-line answer each and one line of future work. Speaker notes added (the slide had none).
- **Slide 24** (base deck slide 4): Moved to backup. Notes: stray '(Yes)' removed.
- **Slide 25** (base deck slide 6): Moved to backup (the freeze is explained on the student-teacher slide).
- **Slide 26** (base deck slide 8): Moved to backup (one loss slide stays in the main part). Notes: 'Your code also supports' -> 'The code also supports'.
- **Slide 27** (base deck slide 9): Moved to backup.
- **Slide 28** (base deck slide 16): Moved to backup. Title shortened to 'Conversion: virtual joints' (the old title did not fit its box or repeated on three slides).
- **Slide 29** (base deck slide 13): Moved to backup as the full cost table (the main part shows cost on the student-teacher slide and the accuracy-against-cost slide). Title 'Results' -> 'Results: model cost'. 'Original baseline (NAVER Anny)' -> 'Released baseline'; compute 'Not measured*' -> '≥ 1,917.2 GFLOPs*' with the footnote '*Backbone only', as in thesis Table 5.2. 'Student compared with teacher' -> '... (L40S, same job)'. 'Student vs original baseline: 3.76x fewer parameters; speedup not measured.' -> '*Backbone only. Vs released baseline: 3.76x fewer parameters; 2.16x faster on video (A40).' (the only speed comparison with the baseline in the thesis). Speaker notes added (the slide had none).

Moved: base slides 4, 6, 8, 9, 13 and 16 to the backup part; the dataset block (base slides 14, 15, 17) before the training slides. No slide of the base deck was deleted.

Text below 14 pt that the base deck already had and that was left as the author made it: slide 10: 12 pt 'FROZEN: no weight updates'.

## Sources of the numbers

Slide, value as printed, source (macro and its file in `docs/thesis/`, or a data file), status.

| Slide | Value | Source | Status |
|---|---|---|---|
| 4 | 24 | \BgSmplJoints (numbers_background.tex) | submitted thesis |
| 4 | 163 | \BgAnnyBones (numbers_background.tex) | submitted thesis |
| 4 | 11 | \BgAnnyPhenotypes (numbers_background.tex) | submitted thesis |
| 4 | 2.0 | thesis | submitted thesis |
| 5 | 672 | \BgInputRes (numbers_background.tex) | submitted thesis |
| 6 | 579,860 | \DataAnnyOneTrainImages (numbers_data.tex) | submitted thesis |
| 6 | 100 | \DataHoldoutImages (numbers_data.tex) | submitted thesis |
| 6 | 222 | \DiagHoldoutPeople (numbers_diagnostics.tex) | submitted thesis |
| 6 | 70 | \DataMixAnnyOne (numbers_data.tex) | submitted thesis |
| 6 | 5,882 | \DataThreeDPWTrainImages (numbers_data.tex) | submitted thesis |
| 6 | 2,622 | \DataThreeDPWValImages (numbers_data.tex) | submitted thesis |
| 6 | 8,190 | \DataThreeDPWTestImages (numbers_data.tex) | submitted thesis |
| 6 | 30 | \DataMixThreeDPW (numbers_data.tex) | submitted thesis |
| 6 | 635 | \DataRHValImages (numbers_data.tex) | submitted thesis |
| 6 | 2,130 | \DataRHValPeople (numbers_data.tex) | submitted thesis |
| 8 | 14.1 | \DataCheckJointsNew (numbers_data.tex) | submitted thesis |
| 8 | 0.55 | \DataFixedAge (numbers_data.tex) | submitted thesis |
| 8 | 8 | \DataConstantCount (numbers_data.tex) | submitted thesis |
| 9 | 1402 | \ControlRootErr (numbers_results.tex) | submitted thesis |
| 9 | 728 | \FinalRootErr (numbers_results.tex) | submitted thesis |
| 9 | 0.59 | \ControlSize (numbers_results.tex) | submitted thesis |
| 9 | 0.78 | \FinalSize (numbers_results.tex) | submitted thesis |
| 9 | 175.8 | \ControlNeckTwo (numbers_results.tex) | submitted thesis |
| 9 | 4.8 | \FinalNeckTwo (numbers_results.tex) | submitted thesis |
| 9 | 0.464 | \ControlGirth (numbers_results.tex) | submitted thesis |
| 9 | 0.996 | \FinalGirth (numbers_results.tex) | submitted thesis |
| 9 | 17.4 | \ControlFingers (numbers_results.tex) | submitted thesis |
| 9 | 8.3 | \FinalFingers (numbers_results.tex) | submitted thesis |
| 9 | 77.4 | \ControlPVE (numbers_results.tex) | submitted thesis |
| 9 | 73.7 | \FinalPVE (numbers_results.tex) | submitted thesis |
| 10 | 1,024 | \BgProjOut (numbers_background.tex) | submitted thesis |
| 10 | 768 | \BgProjIn (numbers_background.tex) | submitted thesis |
| 10 | 3.14 | \ParamRatioStudent (numbers_results.tex) | submitted thesis |
| 10 | 3.19 | \FlopRatioStudent (numbers_results.tex) | submitted thesis |
| 10 | 2.10 | \SpeedRatioStudent (numbers_results.tex) | submitted thesis |
| 14 | 73.7 | \FinalPVE (numbers_results.tex) | submitted thesis |
| 14 | 50.3 | \FinalPAPVE (numbers_results.tex) | submitted thesis |
| 14 | 77.9 | \FinalMPJPE (numbers_results.tex) | submitted thesis |
| 14 | 87.0 | \FinalRecall (numbers_results.tex) | submitted thesis |
| 14 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 14 | 80.8 | \StudentPAPVE (numbers_results.tex) | submitted thesis |
| 14 | 127.2 | \StudentMPJPE (numbers_results.tex) | submitted thesis |
| 14 | 85.4 | \StudentRecall (numbers_results.tex) | submitted thesis |
| 14 | 60.3 | \NAVERAnnyOne (numbers_results.tex) | submitted thesis |
| 14 | 44.6 | \NAVERPAAnnyOne (numbers_results.tex) | submitted thesis |
| 14 | 63.3 | \MethodNaverHoldoutMPJPE (numbers_method.tex) | number file only (not printed in the thesis) |
| 14 | 89.0 | \NAVERRecallAnnyOne (numbers_results.tex) | submitted thesis |
| 14 | 89.0 | \FinalThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 57.6 | \FinalPAThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 88.3 | \FinalMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 99 | \FinalRecallThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 110.1 | \StudentThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 71.8 | \StudentPAThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 112.0 | \StudentMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 126.9 | \NAVERThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 68.8 | \NAVERPAThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 129.4 | \NAVERMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 14 | 97 | \NAVERRecallThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 3.14 | \ParamRatioStudent (numbers_results.tex) | submitted thesis |
| 15 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 15 | 77.6 | \BarPVE (numbers_results.tex) | submitted thesis |
| 15 | 127.2 | \StudentMPJPE (numbers_results.tex) | submitted thesis |
| 15 | 82.0 | \BarMPJPE (numbers_results.tex) | submitted thesis |
| 15 | 110.1 | \StudentThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 93.7 | \BarThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 112.0 | \StudentMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 92.9 | \BarMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 0.95 | \MethodRuleFactor (numbers_method.tex) | submitted thesis |
| 15 | 89.0 | \FinalThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 126.9 | \NAVERThreeDPW (numbers_results.tex) | submitted thesis |
| 15 | 318.38 | \FinalParams (numbers_results.tex) | submitted thesis |
| 15 | 101.38 | \StudentParams (numbers_results.tex) | submitted thesis |
| 15 | 380.94 | \NAVERParams (numbers_results.tex) | submitted thesis |
| 16 | 110.1 | \StudentThreeDPW (numbers_results.tex) | submitted thesis |
| 16 | 112.0 | \StudentMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 16 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 16 | 111.5 | \KDFourTPMPJPE (numbers_nov.tex) | submitted thesis |
| 16 | 117.1 | \KDFourHold (numbers_nov.tex) | submitted thesis |
| 16 | 110.0 | \AblNoKDTP (numbers_rev.tex) | submitted thesis |
| 16 | 111.6 | \AblNoKDTPMPJPE (numbers_rev.tex) | submitted thesis |
| 16 | 118.2 | \AblNoKDHold (numbers_rev.tex) | submitted thesis |
| 16 | 116.7 | \AblNoTeachTP (numbers_rev.tex) | submitted thesis |
| 16 | 123.1 | \AblNoTeachTPMPJPE (numbers_rev.tex) | submitted thesis |
| 16 | 122.6 | \AblNoTeachHold (numbers_rev.tex) | submitted thesis |
| 16 | 6.6 | \AblNoTeachDiffTP (numbers_rev.tex) | submitted thesis |
| 17 | 300 | \DataValImagesPerEpoch (numbers_data.tex) | submitted thesis |
| 17 | 87.7 | \SelThirtyValPVE (numbers_rev.tex) | submitted thesis |
| 17 | 86.0 | \SelSixtyValPVE (numbers_rev.tex) | submitted thesis |
| 17 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 17 | 107.7 | \StudentSixtyPVE (numbers_nov.tex) | submitted thesis |
| 17 | 110.1 | \StudentThreeDPW (numbers_results.tex) | submitted thesis |
| 17 | 110.9 | \StudentSixtyThreeDPW (numbers_nov.tex) | submitted thesis |
| 17 | 2.6 | \SwValSpread (numbers_rev.tex) | submitted thesis |
| 17 | 1.5 | \AblRunDiffVal (numbers_rev.tex) | submitted thesis |
| 17 | 30 | \StudentEpochs (numbers_results.tex) | submitted thesis |
| 17 | 60 | \StudentSixtyEpochs (numbers_nov.tex) | submitted thesis |
| 17 | 86.7 | \SwOneVal (numbers_rev.tex) | submitted thesis |
| 17 | 87.7 | \SwTwoVal (numbers_rev.tex) | submitted thesis |
| 17 | 86.2 | \SwFourVal (numbers_rev.tex) | submitted thesis |
| 17 | 85.2 | \SwEightVal (numbers_rev.tex) | submitted thesis |
| 17 | 85.5 | \SwSixteenVal (numbers_rev.tex) | submitted thesis |
| 18 | 0.3 | \MethodRHIoU (numbers_method.tex) | submitted thesis |
| 18 | 76.2 | \CrowdFinalOneRec (numbers_rev.tex) | submitted thesis |
| 18 | 78.5 | \CrowdFinalTwoRec (numbers_rev.tex) | submitted thesis |
| 18 | 67.8 | \CrowdFinalThreeFourRec (numbers_rev.tex) | submitted thesis |
| 18 | 56.6 | \CrowdFinalFiveEightRec (numbers_rev.tex) | submitted thesis |
| 18 | 45.3 | \CrowdFinalNinePlusRec (numbers_rev.tex) | submitted thesis |
| 18 | 21 | \CrowdOneImages (numbers_rev.tex) | submitted thesis |
| 18 | 314 | \CrowdTwoImages (numbers_rev.tex) | submitted thesis |
| 18 | 190 | \CrowdThreeFourImages (numbers_rev.tex) | submitted thesis |
| 18 | 82 | \CrowdFiveEightImages (numbers_rev.tex) | submitted thesis |
| 18 | 28 | \CrowdNinePlusImages (numbers_rev.tex) | submitted thesis |
| 19 | 46.5 | \RHGenderBase (numbers_results.tex) | submitted thesis |
| 19 | 64.2 | \RHGenderFinal (numbers_results.tex) | submitted thesis |
| 19 | 0.535 | \RHMenGenderBase (numbers_results.tex) | submitted thesis |
| 19 | 0.551 | \RHWomenGenderBase (numbers_results.tex) | submitted thesis |
| 19 | 0.861 | \RHWomenGenderFinal (numbers_results.tex) | submitted thesis |
| 19 | 0.606 | \RHAUCBase (numbers_results.tex) | submitted thesis |
| 19 | 0.719 | \RHAUCFinal (numbers_results.tex) | submitted thesis |
| 19 | 2.6 | \RHBabiesBelowBase (numbers_results.tex) | submitted thesis |
| 19 | 49.3 | \RHBabiesBelowFinal (numbers_results.tex) | submitted thesis |
| 19 | 0.5 | thesis | submitted thesis |
| 19 | 64.7 | \RHRecallFinal (numbers_results.tex) | submitted thesis |
| 19 | 67.1 | docs/thesis/data/CLUSTER_ANSWERS.md | after submission (tagged box only) |
| 19 | 0.678 | docs/thesis/data/rh_summary_student.txt | after submission (tagged box only) |
| 19 | 45.6 | docs/thesis/data/CLUSTER_ANSWERS.md | after submission (tagged box only) |
| 19 | 0.580 | docs/thesis/data/rh_summary_student.txt | after submission (tagged box only) |
| 19 | 0.570 | docs/thesis/data/rh_summary_student.txt | after submission (tagged box only) |
| 20 | 356 | \VideoFrames (numbers_video.tex) | submitted thesis |
| 20 | 354 | \VideoBaselineMatched (numbers_video.tex) | submitted thesis |
| 20 | 18.3 | \VideoStudentRawFPS (numbers_nov.tex) | submitted thesis |
| 20 | 15.4 | \VideoStudentPipeFPS (numbers_rev.tex) | submitted thesis |
| 20 | 12.9 | \VideoStudentAlignedFPS (numbers_nov.tex) | submitted thesis |
| 20 | 11.4 | \VideoAlignedPipeFPS (numbers_rev.tex) | submitted thesis |
| 20 | 8.5 | \VideoNAVERFPS (numbers_nov.tex) | submitted thesis |
| 20 | 7.8 | \VideoNAVERPipeFPS (numbers_rev.tex) | submitted thesis |
| 20 | 38.0 | \VideoAccelRaw (numbers_nov.tex) | submitted thesis |
| 20 | 10.5 | \VideoAccelTemporal (numbers_nov.tex) | submitted thesis |
| 20 | 1.69 | \VideoRootSpeedRaw (numbers_nov.tex) | submitted thesis |
| 20 | 0.63 | \VideoRootSpeedTemporal (numbers_nov.tex) | submitted thesis |
| 20 | 0.058 | \VideoGenderStdRaw (numbers_nov.tex) | submitted thesis |
| 20 | 0.024 | \VideoGenderStdTemporal (numbers_nov.tex) | submitted thesis |
| 21 | 100 | \DataHoldoutImages (numbers_data.tex) | submitted thesis |
| 22 | 14.1 | \DataCheckJointsNew (numbers_data.tex) | submitted thesis |
| 22 | 8 | \DataConstantCount (numbers_data.tex) | submitted thesis |
| 22 | 3.14 | \ParamRatioStudent (numbers_results.tex) | submitted thesis |
| 22 | 2.10 | \SpeedRatioStudent (numbers_results.tex) | submitted thesis |
| 22 | 95 | \BgNinetyFive (numbers_background.tex) | submitted thesis |
| 22 | 78.5 | \CrowdFinalTwoRec (numbers_rev.tex) | submitted thesis |
| 22 | 45.3 | \CrowdFinalNinePlusRec (numbers_rev.tex) | submitted thesis |
| 24 | 4 | small | submitted thesis |
| 25 | 30 | \StudentEpochs (numbers_results.tex) | submitted thesis |
| 25 | 1,000 | \MethodStudentIters (numbers_method.tex) | submitted thesis |
| 25 | 70 | \DataMixAnnyOne (numbers_data.tex) | submitted thesis |
| 25 | 30 | \DataMixThreeDPW (numbers_data.tex) | submitted thesis |
| 25 | 12 | \MethodStudentLRDecay (numbers_method.tex) | submitted thesis |
| 27 | 163 | \BgAnnyBones (numbers_background.tex) | submitted thesis |
| 27 | 11 | \BgAnnyPhenotypes (numbers_background.tex) | submitted thesis |
| 29 | 380.94 | \NAVERParams (numbers_results.tex) | submitted thesis |
| 29 | 1,917.2 | \NAVERBackboneGFLOPs (numbers_results.tex) | submitted thesis |
| 29 | 318.38 | \FinalParams (numbers_results.tex) | submitted thesis |
| 29 | 1,927.4 | \FinalGFLOPs (numbers_results.tex) | submitted thesis |
| 29 | 59.7 | \TeacherMsLFortyS (numbers_results.tex) | submitted thesis |
| 29 | 101.38 | \StudentParams (numbers_results.tex) | submitted thesis |
| 29 | 603.3 | \StudentGFLOPs (numbers_results.tex) | submitted thesis |
| 29 | 28.5 | \StudentMsLFortyS (numbers_results.tex) | submitted thesis |
| 29 | 3.14 | \ParamRatioStudent (numbers_results.tex) | submitted thesis |
| 29 | 3.19 | \FlopRatioStudent (numbers_results.tex) | submitted thesis |
| 29 | 2.10 | \SpeedRatioStudent (numbers_results.tex) | submitted thesis |
| 29 | 3.76 | \ParamRatioStudentNAVER (numbers_results.tex) | submitted thesis |
| 29 | 2.16 | \VideoSpeedRatioNAVER (numbers_nov.tex) | submitted thesis |
| 30 | 1.11 | \DiagRootErrCtrlLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 1.44 | \DiagRootErrCtrlHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.53 | \DiagRootErrFixLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.73 | \DiagRootErrFixHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.59 | \DiagSizeCtrlLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.66 | \DiagSizeCtrlHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.78 | \DiagSizeFixLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 0.87 | \DiagSizeFixHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 58.1 | \DiagHeadPxCtrlLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 64.0 | \DiagHeadPxCtrlHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 7.2 | \DiagHeadPxFixLow (numbers_diagnostics.tex) | submitted thesis |
| 30 | 9.6 | \DiagHeadPxFixHigh (numbers_diagnostics.tex) | submitted thesis |
| 30 | 94.4 | \FinalTooFarPct (numbers_results.tex) | submitted thesis |
| 30 | 0.33 | \BaseSlope (numbers_results.tex) | submitted thesis |
| 30 | 0.42 | \FinalSlope (numbers_results.tex) | submitted thesis |
| 31 | 175.6 | \DiagDumpNeckTwo (numbers_diagnostics.tex) | submitted thesis |
| 31 | 4.5 | \DiagNeckTwoNoTrain (numbers_diagnostics.tex) | submitted thesis |
| 31 | 4.8 | \FinalNeckTwo (numbers_results.tex) | submitted thesis |
| 31 | 0.461 | \BaseGirth (numbers_results.tex) | submitted thesis |
| 31 | 1.004 | \DiagGirthNoTrain (numbers_diagnostics.tex) | submitted thesis |
| 31 | 0.996 | \FinalGirth (numbers_results.tex) | submitted thesis |
| 31 | 12.0 | \BaseHeadDir (numbers_results.tex) | submitted thesis |
| 31 | 19.1 | \NoTrainHeadDir (numbers_results.tex) | submitted thesis |
| 31 | 13.1 | \FinalHeadDir (numbers_results.tex) | submitted thesis |
| 31 | 17.3 | \BaseFingers (numbers_results.tex) | submitted thesis |
| 31 | 8.2 | \NoTrainFingers (numbers_results.tex) | submitted thesis |
| 31 | 8.3 | \FinalFingers (numbers_results.tex) | submitted thesis |
| 31 | 200 | \MethodBoneFixImages (numbers_method.tex) | submitted thesis |
| 32 | 20 | thesis | submitted thesis |
| 32 | 1.21 | \LossThirtyHoldSlope (numbers_nov.tex) | submitted thesis |
| 32 | 0.38 | \LossSixtyHoldSlope (numbers_nov.tex) | submitted thesis |
| 32 | 0.06 | \LossThirtyValSlope (numbers_nov.tex) | submitted thesis |
| 33 | 116.0 | \KDOneHold (numbers_nov.tex) | submitted thesis |
| 33 | 123.1 | \KDOneHoldMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 85.0 | \KDOneHoldRec (numbers_nov.tex) | submitted thesis |
| 33 | 109.9 | \KDOneTP (numbers_nov.tex) | submitted thesis |
| 33 | 111.6 | \KDOneTPMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 116.7 | \KDTwoHold (numbers_nov.tex) | submitted thesis |
| 33 | 124.1 | \KDTwoHoldMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 106.8 | \KDTwoTP (numbers_nov.tex) | submitted thesis |
| 33 | 108.0 | \KDTwoTPMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 117.1 | \KDFourHold (numbers_nov.tex) | submitted thesis |
| 33 | 124.2 | \KDFourHoldMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 85.8 | \KDFourHoldRec (numbers_nov.tex) | submitted thesis |
| 33 | 110.1 | \KDFourTP (numbers_nov.tex) | submitted thesis |
| 33 | 111.5 | \KDFourTPMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 124.8 | \KDEightHoldMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 82.5 | \KDEightHoldRec (numbers_nov.tex) | submitted thesis |
| 33 | 107.1 | \KDEightTP (numbers_nov.tex) | submitted thesis |
| 33 | 108.4 | \KDEightTPMPJPE (numbers_nov.tex) | submitted thesis |
| 33 | 16 | \KDSweepMaxT (numbers_nov.tex) | submitted thesis |
| 33 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 33 | 127.2 | \StudentMPJPE (numbers_results.tex) | submitted thesis |
| 33 | 85.4 | \StudentRecall (numbers_results.tex) | submitted thesis |
| 33 | 112.0 | \StudentMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 33 | 73.7 | \FinalPVE (numbers_results.tex) | submitted thesis |
| 33 | 77.9 | \FinalMPJPE (numbers_results.tex) | submitted thesis |
| 33 | 87.0 | \FinalRecall (numbers_results.tex) | submitted thesis |
| 33 | 89.0 | \FinalThreeDPW (numbers_results.tex) | submitted thesis |
| 33 | 88.3 | \FinalMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 33 | 95 | \BgNinetyFive (numbers_background.tex) | submitted thesis |
| 33 | 77.6 | \BarPVE (numbers_results.tex) | submitted thesis |
| 33 | 82.0 | \BarMPJPE (numbers_results.tex) | submitted thesis |
| 33 | 82.7 | \ResBarRecall (numbers_results.tex) | submitted thesis |
| 33 | 93.7 | \BarThreeDPW (numbers_results.tex) | submitted thesis |
| 33 | 92.9 | \BarMPJPEThreeDPW (numbers_results.tex) | submitted thesis |
| 34 | 214 | \PhenoNFinal (numbers_nov.tex) | submitted thesis |
| 34 | 0.61 | \PhenoSlopeMaxFinal (numbers_nov.tex) | submitted thesis |
| 34 | 0.41 | \PhenoRBaseMuscle (numbers_nov.tex) | submitted thesis |
| 34 | 0.77 | \PhenoRFinalWeight (numbers_nov.tex) | submitted thesis |
| 34 | 0.73 | \PhenoRFinalGender (numbers_nov.tex) | submitted thesis |
| 34 | 0.69 | \PhenoRFinalCupsize (numbers_nov.tex) | submitted thesis |
| 34 | 0.67 | \PhenoRFinalProportions (numbers_nov.tex) | submitted thesis |
| 34 | 0.62 | \PhenoRFinalAsian (numbers_nov.tex) | submitted thesis |
| 34 | 0.48 | \PhenoRFinalHeight (numbers_nov.tex) | submitted thesis |
| 34 | 0.46 | \PhenoRFinalFirmness (numbers_nov.tex) | submitted thesis |
| 34 | 0.46 | \PhenoRFinalCaucasian (numbers_nov.tex) | submitted thesis |
| 34 | 0.31 | \PhenoRFinalAge (numbers_nov.tex) | submitted thesis |
| 34 | 0.30 | \PhenoRFinalAfrican (numbers_nov.tex) | submitted thesis |
| 34 | 0.27 | \PhenoRFinalMuscle (numbers_nov.tex) | submitted thesis |
| 35 | 407 | \DataMissingActor (numbers_data.tex) | submitted thesis |
| 35 | 960 | \DataTwoPersonChecked (numbers_data.tex) | submitted thesis |
| 35 | 1,080 | \DataCheckGapNewOf (numbers_data.tex) | submitted thesis |
| 35 | 4,451 | \DataOldTrainImages (numbers_data.tex) | submitted thesis |
| 35 | 31 | \DataOldTrainMissingPct (numbers_data.tex) | submitted thesis |
| 35 | 5,882 | \DataThreeDPWTrainImages (numbers_data.tex) | submitted thesis |
| 35 | 18.7 | \DataCheckJointsOld (numbers_data.tex) | submitted thesis |
| 35 | 14.1 | \DataCheckJointsNew (numbers_data.tex) | submitted thesis |
| 35 | 34.3 | \DataVOneFencing (numbers_data.tex) | submitted thesis |
| 35 | 24.6 | \DataVTwoFencing (numbers_data.tex) | submitted thesis |
| 35 | 15.8 | \DataVTwoOneFencing (numbers_data.tex) | submitted thesis |
| 36 | 30 | \StudentEpochs (numbers_results.tex) | submitted thesis |
| 36 | 60 | \StudentSixtyEpochs (numbers_nov.tex) | submitted thesis |
| 37 | 88 | \BgAnnyHelperBones (numbers_background.tex) | submitted thesis |
| 37 | 75 | \BgAnnyActiveBones (numbers_background.tex) | submitted thesis |
| 37 | 73.7 | \FinalPVE (numbers_results.tex) | submitted thesis |
| 37 | 77.5 | \FinalTestHundredPVE (numbers_results.tex) | submitted thesis |
| 37 | 119.6 | \StudentPVE (numbers_results.tex) | submitted thesis |
| 37 | 122.7 | \StudentTestHundredPVE (numbers_results.tex) | submitted thesis |
| 38 | 30 | \StudentEpochs (numbers_results.tex) | submitted thesis |
| 38 | 95 | \BgNinetyFive (numbers_background.tex) | submitted thesis |
| 38 | 60 | \StudentSixtyEpochs (numbers_nov.tex) | submitted thesis |
| 38 | 300 | \DataValImagesPerEpoch (numbers_data.tex) | submitted thesis |

## Images used

| Slide | File | What it shows |
|---|---|---|
| 4 | `docs/thesis/figures/img/F24_smpl_mesh_crop.jpg` | thesis Figure 2.2(a): SMPL label of a 3DPW person |
| 4 | `docs/thesis/figures/img/F24_anny_mesh_crop.jpg` | thesis Figure 2.2(c): converted Anny label of the same person |
| 9 | `docs/presentations/2026-12_defence/figures/holdout_579862_panels.jpg` | thesis Figure 5.6 (holdout 579862): image, ground truth, initial model, teacher; tag band removed |
| 15 | `docs/presentations/2026-12_defence/figures/chart_cost_vs_pve.png` | chart drawn by build_defence.py (thesis Tables 5.1 and 5.2) |
| 17 | `docs/presentations/2026-12_defence/figures/chart_temperature_validation.png` | chart drawn by build_defence.py (thesis Table 5.5) |
| 18 | `docs/presentations/2026-12_defence/figures/chart_recall_by_crowd.png` | chart drawn by build_defence.py (thesis Table 5.7) |
| 30 | `docs/presentations/2026-12_defence/figures/chart_depth_scatter.png` | chart drawn by build_defence.py (docs/thesis/data/holdout_per_person_*.csv) |
| 31 | `docs/presentations/2026-12_defence/figures/thesis_fig4-4_neck_chain.png` | thesis Figure 4.4 (neck chain), cropped from the PDF |
| 32 | `docs/presentations/2026-12_defence/figures/chart_training_curves.png` | chart drawn by build_defence.py (docs/thesis/data/loss_curves_student_e30.csv, _e60.csv) |
| 34 | `docs/presentations/2026-12_defence/figures/chart_phenotype_correlation.png` | chart drawn by build_defence.py (thesis Table H.3) |

Images already in the base deck (photo comparison, label check, video, equations) are kept as they are. `figures/thesis_fig4-4_neck_chain.png` is cut at 300 dpi from page 35 of the submitted PDF; `figures/holdout_579862_panels.jpg` is thesis Figure 5.6 with its printed label band removed (it carried internal run names). Charts are drawn by the generator at 200 dpi with colour-blind-safe colours (#0072B2, #D55E00, #009E73, #555555).
