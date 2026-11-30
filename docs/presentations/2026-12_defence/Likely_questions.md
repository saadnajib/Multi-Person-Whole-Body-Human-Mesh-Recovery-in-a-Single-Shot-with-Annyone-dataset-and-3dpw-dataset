# Likely examiner questions

Fifteen questions the reviewers are likely to ask, each with a short, honest answer in plain words and the part of the
submitted thesis (`docs/thesis/thesis_draft_2026-11-13.pdf`) that backs it. Numbers are those of the thesis. Slide
numbers refer to `Najib_defence.pptx`.

## 1. The distillation losses show no measurable effect. Why, and what is your student then?

The ablation (Table 5.4) trained a ViT-B model with the copied teacher heads but without both distillation losses. Its
errors equal the student's within the run-to-run difference: 3DPW PVE 110.0 against 110.1 mm, holdout PVE 118.2
against 117.1 mm for the repeat run. Without any teacher, the model is 6.6 mm worse in 3DPW PVE and 11.6 mm in MPJPE.
So the measurable benefit comes through the transferred heads (with their warm-up freeze and the teacher's bone
correction in training), not through the losses. The feature loss does what it should, it aligns the features (term
13.0 with the loss against 306.0 without), but that does not lower the error. The student is therefore best described
as a ViT-B model that inherits the teacher's heads and is trained with additional distillation losses that, in this
configuration, add nothing measurable. I tested one loss weighting, one feature layer and one schedule, one run each,
so this is not a statement about distillation in general. Head copy, freeze and bone correction were not separated.

*Thesis: Section 5.3, Table 5.4; Section 6.1 (compact reconstruction); Section 6.3 (distillation ablation).*

## 2. Why does the student miss the 95 % retention thresholds?

I do not know the cause; the thesis names untested candidates: the smaller backbone, the share of 3DPW images per batch,
and the teacher's own 3DPW error. What I did test does not close the gap: 60 instead of 30 epochs leaves the 3DPW test
PVE at 110.9 against 110.1 mm, and five temperatures change the validation PVE by only 2.6 mm. The student's PVE is
1.62 times the teacher's on the holdout and 1.24 times on 3DPW. The thresholds were fixed before training, and I report
the miss as it is (slide 15).

*Thesis: Sections 5.2.2 and 5.4, Tables 5.3, 5.5 and 5.6; Section 6.1.*

## 3. Is the comparison with the released baseline fair?

No, and the thesis says so. It compares complete trained systems, not architectures. On 3DPW the bias favours my
models: they were trained on 3DPW training sequences labelled by the same converter as the test labels, the baseline
was not. On the AnnyOne holdout the bias goes the other way: the baseline was trained on the AnnyOne release, which
contains my 100 holdout images, so its 60.3 mm is potentially in-sample. The only like-for-like pair is the baseline
and my initial model, neither of which saw 3DPW (126.9 against 121.8 mm). The helper-bone scoring differs too, but that
works against my models. A lower PVE therefore does not show a better architecture; a baseline fine-tuned on the same
data would be needed.

*Thesis: Section 5.2.1; Table 5.1; Section 6.3 (baseline fairness).*

## 4. Why only 100 holdout images, and why no children in them?

AnnyOne has no official split. The holdout is simply the last 100 images (222 people), and I used them both as the in-training monitor and as the reported synthetic test set. They were not drawn at random, and the
youngest person has age 0.513, so there are no children; AnnyOne itself has few young people (2.53 % below age 0.3).
This is a real weakness: the holdout supports no broad generalisation claim. A larger, randomly drawn and age-balanced
holdout is listed as future work. Children are only examined on Relative Human, which has no 3D labels.

*Thesis: Sections 3.1 and 3.7; Section 5.1 (selection protocol); Section 7.2.*

## 5. Why were the hyperparameters fixed beforehand, and what does the validation sweep show?

To avoid choosing settings on the test set. The temperature T = 4 and the loss weights came from my earlier ViT-S
distillation runs, the 30 epochs from the compute budget, and I always use the last checkpoint. The 60-epoch run and the
temperature sweep were trained afterwards as sensitivity analyses and judged on the 300 3DPW validation images. The
five temperatures span 2.6 mm (85.2 at T = 8 to 87.7 at T = 2), while two runs with T = 4 differ by 1.5 mm, so the
choice of T hardly matters. Longer training lowers the synthetic holdout error but not the real one. Neither analysis
changed a setting. Caveat: the holdout also served as the training monitor, and the teacher was chosen over its masked
variants on Relative Human, so neither set is a sealed test set.

*Thesis: Sections 4.6 and 5.1; Section 5.4, Table 5.5; Appendix H.7.*

## 6. Is the system real-time?

I make no real-time claim. On one NVIDIA A40 the student's model inference runs at 18.3 FPS (54.5 ms per frame) and the
released baseline at 8.5 FPS. With image preprocessing and output transfer, the student takes 64.9 ms per frame (15.4
FPS); with filtering and alignment 87.8 ms (11.4 FPS). The offline landmark extraction (MediaPipe on the CPU) and video
decoding and encoding were not timed, so none of these is an end-to-end speed. The forward-pass benchmark (28.5 ms on
an L40S, batch 1, one person) was measured differently and is not comparable with the A40 numbers.

*Thesis: Sections 4.9.1 and 5.6.2, Table 5.8; Section 6.3 (timing).*

## 7. What was your own work, what came from Multi-HMR, and what was the role of AI tools?

From Multi-HMR and NAVER I used the architecture and code base and the pretrained backbone weights of the released
checkpoints. On top of that, the thesis lists as my contributions the Anny output head and its target construction,
the SMPL-to-Anny converter, the training and evaluation pipeline, the distillation set-up, and the video filter and
alignment. AI assistants, Claude by Anthropic and Codex by OpenAI, were used under my direction for code development,
debugging, analysis scripts and for help with drafting and revising the report; this is declared on page ii of the
thesis. That means a large part of the code and of the text was written with their help. I decided what to build and
which experiments to run, I ran the jobs on the cluster, checked the results and the diagnostics, and I am responsible
for every claim and number; their provenance is recorded in the repository and in Appendix A.

*Thesis: Section 1.3; "Use of AI tools" (page ii); Appendix A.*

## 8. What failed, in particular depth placement and the neck, and how did you find the causes?

Three failures were visible: thin necks, curled fingers, and a boy who received an adult body. Six structural checks
showed that the labels, the body model, the rig and the gradient path were correct, so the cause had to be in the
targets and losses. Depth: the code places the mesh by its head joint, but the anchor targets were built at the
pelvis; a debug print showed anchor offsets of −2 to −19 token cells against a valid ±0.5. The initial model placed all
222 holdout people too far, which PVE could not see because it aligns the pelvises. Head targets cut the root error
(1,402 to 728 mm between the uncorrected teacher and the teacher), but the depth slope stays at 0.42, cause unknown.
Neck: group means of bone errors hid the fault; a per-bone dump showed neck02 at 175.6 deg and the head bone at 177.9
deg, two half-turns that cancel for the head direction but twist the skin thin (girth 0.46). The origin of the flip is
unknown; a fixed rotation per bone corrects it. Six training changes, among them a geodesic loss and an age-balanced
sampler, fixed none of the failures.

*Thesis: Section 4.5; Section 5.7.3 and 5.7.4; Appendix F (F.1 to F.4, F.8); Section 6.2.*

## 9. How well do you handle children and gender on real photographs?

Only partly, and only the teacher was analysed in the thesis. On Relative Human the teacher's gender accuracy is 64.2 %
against 46.5 % for the initial model, and the child-versus-adult AUC is 0.719 against 0.606; 49.3 % of babies get a
child-shaped body. But men receive a mean gender of 0.551, near the middle, probably because the AnnyOne gender labels
span only 0.38 to 0.82, so no fully male body exists in training. Part of the lower predicted ages is likely a shift
caused by the constant age of the converted 3DPW labels. The separation improves but is not reliable. A result for the
student obtained after submission is shown, tagged as such, on slide 19 and is not part of the thesis.

*Thesis: Sections 5.7.6 and 5.7.7, Table 5.10; Appendix F.6 and H.2; Section 6.3.*

## 10. What would your next experiment be?

Fine-tune the released baseline on the same converted 3DPW data. That separates the effect of the training data from
the effect of architecture and distillation, which my comparison cannot do. Next, separate head copy, warm-up freeze
and the teacher's bone correction, to see which part carries the teacher's benefit, and try other distillation targets
and more real images per batch. For video, run the filter and alignment on the 3DPW test sequences, where labels exist.
Repeated runs and a larger random holdout with children would show which differences are real.

*Thesis: Section 7.2.*

## 11. What do the converted 3DPW labels actually constrain?

They are fitted to 24 joints, so they constrain the pose of the root and 18 bones, plus height and proportions. Gender
comes from the 3DPW metadata; age is fixed at 0.55 and seven other shape values at 0.5, so 8 phenotypes are the same for
every person. neck02, neck03 and head stay at identity and all hands are at rest. The joints lie a median 14.1 mm from
3DPW's own joints (21.1 mm at the 95th percentile). The labels can neither teach nor test children, and 3DPW errors
measured against them are not comparable with published 3DPW results.

*Thesis: Sections 3.3 to 3.5 and 3.7, Table 3.2; Appendix G.*

## 12. PVE hardly changed with your corrections. Why should we believe they matter?

PVE first moves the predicted pelvis onto the true one, so it cannot see placement: the root error fell from 1,402 to
728 mm while PVE changed only from 77.4 to 73.7 mm, a gap within run-to-run variation. Local changes are diluted too:
the neck-skin error fell from 27.7 to 11.0 mm, but the 171 neck vertices are worth only about 0.2 mm of whole-body
PVE. That is why I judged the corrections with root error, drawn size, bone angles and neck girth, and why the thesis
reports detection, accuracy, stability and speed separately.

*Thesis: Section 6.2; Section 5.7.1, Table 5.9.*

## 13. Every model was trained once. How do you know a difference is real?

I do not have confidence intervals. As a yardstick: two identical short pilot runs differed by 7.6 mm PVE, and the two
students trained with T = 4 differ by 2.5 mm on the holdout, 0.0 mm on 3DPW and 1.5 mm on the 3DPW validation images.
So I do not interpret differences of a few millimetres. The findings I rely on are much larger than that: 6.6 mm (3DPW
PVE) and 11.6 mm (MPJPE) for the model without teacher, the halved root error, and neck02 from 175.8 to 4.8 deg (uncorrected teacher against teacher).

*Thesis: Section 4.8 (run-to-run variation); Appendix F.7, Table F.7.*

## 14. Why a ViT-B student and not something smaller?

The released SMPL-X Multi-HMR checkpoints show that a ViT-B is about as accurate as a ViT-L on 3DPW (94.0 against
94.1 mm PVE) and faster (43 against 74 ms on a V100), which made ViT-B a reasonable student. NAVER also released a
Multi-HMR ViT-B already trained for mesh recovery, which initialises the student. Earlier ViT-S students are documented
in Appendix E; they are not the reported model. Note that those SMPL-X errors are not comparable with my Anny errors.

*Thesis: Section 2.3; Section 4.7.1; Appendix E.*

## 15. The converted labels hold constant shape values. Why did you keep the teacher without a shape mask?

I tested two masked teachers that leave the constant values out of the shape loss for 3DPW people. Before the first
masked run I fixed a replacement rule: gender accuracy at least 60 %, child-versus-adult AUC at least 0.7 and a muscle
and weight spread above 0.08 on the demo images. Both masked models failed the gender threshold (49.3 % and 47.4 %),
because both sexes moved above 0.5, and the full mask also failed the muscle spread (0.06). So the teacher without mask
was kept. Body errors stayed close to the teacher's in all three. Why gender falls under the masks is still open.

*Thesis: Section 4.4; Section 5.7.7, Table 5.11; Appendix H.6.*
