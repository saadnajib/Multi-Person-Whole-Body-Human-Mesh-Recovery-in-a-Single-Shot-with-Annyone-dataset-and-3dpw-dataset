# Likely examiner questions

These are the questions the reviewers are most likely to ask, sorted into three groups: Method, Experimental design
and Results. Each answer is two or three sentences in plain words. Under each answer is the section of the submitted
thesis (`docs/thesis/thesis_draft_2026-11-13.pdf`) that backs it. All numbers come from that thesis. Slide numbers
refer to `Najib_defence.pptx`.

## Method

### M1. What was your own work, what came from Multi-HMR, and what was the role of AI tools?

I took over the Multi-HMR architecture and code, the DINOv2 backbones with weights from NAVER's released checkpoints,
the Anny body model and the datasets. On top of them I built the Anny output head and its targets, the SMPL-to-Anny
converter, the training and evaluation pipeline, the distillation set-up, and the video filter and alignment. I used AI
assistants (Claude by Anthropic, Codex by OpenAI) under my direction for code development, debugging, analysis scripts
and help with drafting and revising, so a large part of the code and text was written with their help. I chose the
experiments, ran and checked them, and I am responsible for every number.

*Thesis: Section 1.3; "Use of AI tools" (page ii); Appendix A.*

### M2. Why does head transfer help when the distillation losses do not?

The copied heads already know how to turn teacher-like features into bodies. The projector and the 5-epoch freeze let
the new ViT-B backbone learn to feed them, so the student starts from a working decoder. A ViT-B model without the
teacher (fresh heads, no freeze, no teacher bone correction) is 6.6 mm worse in 3DPW PVE. Why the two losses then add
nothing more was not investigated. The feature loss does bring the features closer (term 13.0 against 306.0), but
the error stays the same. Head copy, freeze and bone correction were not separated either.

*Thesis: Sections 4.6 and 5.3, Table 5.4; Section 6.3 (distillation ablation).*

### M3. What do the converted 3DPW labels actually constrain?

They come from fitting Anny to 24 joints. So they constrain the pose of the root and 18 bones, plus height and
proportions. Gender comes from 3DPW, age is fixed at 0.55 and seven other shape values at 0.5, so 8 shape values are
the same for everybody. The upper neck and the hands are at rest. The labels cannot teach or test children, and errors
against them are not comparable with published 3DPW results.

*Thesis: Sections 3.3 and 3.7.*

### M4. Why can the converted labels be trusted?

A separate check reads the finished label files and compares them with 3DPW's own joints, surface and 2D keypoints. On
the corrected labels the median joint gap is 14.1 mm (21.1 mm at the 95th percentile), and no sampled two-person image
misses an actor. Two warnings remain: limb ratios differ (forearm 0.948, thigh 1.064), and 3.2 % of people have one
joint more than 100 mm off, mostly at the hip, plausibly because SMPL and Anny place these joints differently. The
check samples images, so it cannot prove that every label is right. It did find three real defects in the first
label set, and those were fixed.

*Thesis: Section 3.5, Table 3.2; Appendix G.2, Tables G.2 and G.3.*

### M5. What failed, in particular depth placement and the neck, and how did you find the causes?

Six structural checks showed that labels, body model, rig and gradients were correct, so I looked at targets and
losses. For depth, the mesh hangs from the head joint but the anchor targets were built at the pelvis, so every body
was placed too far away. PVE could not see this, because it aligns the pelvises first. For the neck, a dump of every
bone showed neck02 and the head turned by about half a turn each. A fixed rotation per bone corrects it, but the
origin of the flip is still unknown, and so is why the depth slope stays at 0.42.

*Thesis: Section 4.5; Appendix F (F.2 to F.4, F.8); Section 5.7.3.*

### M6. Why a ViT-B student and not something smaller?

The released SMPL-X Multi-HMR checkpoints show that a ViT-B is about as accurate as a ViT-L on 3DPW (94.0 against
94.1 mm) and faster (43 against 74 ms on a V100). NAVER also released a Multi-HMR ViT-B already trained for mesh
recovery, which initialises the student. Earlier ViT-S students are in Appendix E. They are not the reported model.

*Thesis: Section 2.3; Section 4.7.1; Appendix E.*

### M7. The converted labels hold constant shape values. Why did you keep the teacher without a shape mask?

I tested two teachers that leave the constant values out of the shape loss for 3DPW people. Before the first run I
fixed a rule: gender accuracy at least 60 %, child-versus-adult AUC at least 0.7, and shape spread above 0.08. Both
masked teachers failed on gender (49.3 % and 47.4 %), so I kept the teacher without mask. Why gender falls under the
masks is still open.

*Thesis: Section 4.4; Section 5.7.7, Table 5.11; Appendix H.6.*

## Experimental design

### E1. Is the comparison with the released baseline fair?

No. It compares complete trained systems, not architectures. My models were trained on 3DPW sequences converted by the
same converter as the test labels; the baseline was not. In the other direction, the baseline was trained on the
AnnyOne release, which contains my holdout, so its 60.3 mm may be in-sample. A lower PVE therefore does not show a
better architecture.

*Thesis: Section 5.2.1; Table 5.1; Section 6.3.*

### E2. What would change if the released baseline were fine-tuned on the same data?

Then data and architecture would no longer be mixed up. Any remaining gap between that model and my teacher or
student would come from architecture and training, not from the converted 3DPW labels. This is the first future-work
item of the thesis, and it was not run, so I cannot say which way the result would go.

*Thesis: Section 7.2 (accuracy at reduced cost); Section 5.2.1.*

### E3. Why only 100 holdout images, and why no children in them?

AnnyOne has no official split. The holdout is simply its last 100 images (222 people), not a random sample. The youngest
person has age 0.513, and AnnyOne itself has few young people (2.53 % below age 0.3). This is a real weakness. A
larger, random and age-balanced holdout is future work, and children are only studied on Relative Human.

*Thesis: Sections 3.1 and 3.7; Section 7.2.*

### E4. Why is the holdout also the training monitor, and what does that do to the numbers?

The same 100 images were scored during training and then reported as the synthetic test set. The teacher's two
corrections were also adopted on diagnostics measured on them. So the holdout is not a sealed test set. Its numbers
can be slightly optimistic for the choices made on it, and they support no broad generalisation claim. The student's
settings were not chosen on it: they were fixed before training, and the last checkpoint is always used.

*Thesis: Section 5.1 (model-selection protocol); Section 3.7.*

### E5. Why were the hyperparameters fixed beforehand, and what does the validation sweep show?

Fixing them avoids choosing settings on the test set. The 60-epoch run and the temperature sweep came afterwards as
sensitivity analyses and were judged on the 300 3DPW validation images. The five temperatures differ by only 2.6 mm,
and two identical runs already differ by 1.5 mm. Longer training helps the synthetic holdout but not 3DPW, so no
setting was changed.

*Thesis: Section 5.1; Section 5.4, Table 5.5.*

### E6. Why 30 epochs and T = 4?

T = 4 and the distillation weights were taken over from my earlier ViT-S distillation runs, and the 30 epochs were set
by the compute budget. Neither was tuned on test data. The sensitivity runs suggest that neither choice explains the
real-image gap.

*Thesis: Section 4.6 (choice of temperature and schedule); Section 5.1; Section 5.4.*

### E7. Why only one run per setting, and how did you estimate the variation?

Each training run is expensive, and the code sets no seed, so every model was trained once and there are no
confidence intervals. As a yardstick I have two identical short pilots, which differed by 7.6 mm PVE. I also have two
students with T = 4, which differ by 2.5 mm on the holdout, 0.0 mm on 3DPW and 1.5 mm on 3DPW validation. So I do not
interpret differences of a few millimetres. Only larger gaps, such as the 6.6 mm of the model without teacher, are read
as real.

*Thesis: Section 4.8 (run-to-run variation); Appendix F.7, Table F.7.*

### E8. What exactly does the 95 % threshold measure, and who set it?

It requires each student error to be at most the teacher's error divided by 0.95, and the student to have fewer
parameters, fewer FLOPs and a faster forward pass. The rule fixed before training covers PVE and MPJPE on both test
sets and the three cost measures. The thesis records that it was fixed before training but not who proposed it: it
comes from the thesis task set with my supervisor ("95 % of the larger model's metrics";
`docs/notes/thesis_requirements_plan.md`). Say this as it was.

*Thesis: Section 4.7.2; Table 5.3.*

## Results

### R1. The distillation losses show no measurable effect. What is your student then?

Without both losses but with the copied heads, the errors equal the student's within the run-to-run difference: 3DPW
PVE 110.0 against 110.1 mm. So the student is best described as a ViT-B model that inherits the teacher's heads. It is
trained with additional distillation losses that, in this configuration, add nothing measurable. This holds for one
loss weighting, one feature layer and one schedule, and is not a statement about distillation in general.

*Thesis: Section 5.3, Table 5.4; Section 6.1; Section 6.3.*

### R2. Why does the student miss the 95 % retention thresholds?

The cause was not identified. Longer training and other temperatures do not close the gap; the smaller backbone, the
3DPW share per batch and the teacher's own 3DPW error are named as possible causes but were not tested. The student's
PVE is 1.62 times the teacher's on the holdout and 1.24 times on 3DPW.

*Thesis: Sections 5.2.2 and 5.4; Section 6.1.*

### R3. Is the system real-time?

I make no real-time claim. On one NVIDIA A40 the student's model inference runs at 18.3 FPS, and 11.4 FPS with
preprocessing, filtering and alignment. The landmark extraction and video input and output were not timed, so none of
these is an end-to-end speed.

*Thesis: Sections 4.9.1 and 5.6.2, Table 5.8; Section 6.3 (timing).*

### R4. How well do you handle children and gender on real photographs?

Only partly, and the thesis analyses the teacher only. Its gender accuracy is 64.2 % against 46.5 % for the initial
model, and its child-versus-adult AUC is 0.719 against 0.606. But men get a mean gender of 0.551. A likely reason,
not tested, is that the AnnyOne gender labels span only 0.38 to 0.82. A result for the student obtained after
submission is on slide 19, tagged as such.

*Thesis: Sections 5.7.6 and 5.7.7, Table 5.10; Appendix H.2.*

### R5. Recall falls in crowds. Why, and what about occlusion?

The teacher's recall falls from 78.5 % with two people to 45.3 % with nine or more. The cause was not analysed. No
occlusion or crowd benchmark with 3D labels was used, and recall was not split by visibility. So I can only report the
trend, not explain it.

*Thesis: Section 5.5, Table 5.7; Section 6.3.*

### R6. PVE hardly changed with your corrections. Why should we believe they matter?

PVE aligns the pelvises first, so it cannot see placement. The root error fell from 1,402 to 728 mm while PVE moved
only from 77.4 to 73.7 mm. The neck vertices are worth only about 0.2 mm of whole-body PVE. That is why I judged the
corrections by root error, drawn size, bone angles and neck girth.

*Thesis: Section 6.2; Table 5.9.*

### R7. What would your next experiment be?

I would fine-tune the released baseline on the same converted 3DPW data, to separate the effect of the data from
architecture and distillation. Next, I would separate head copy, warm-up freeze and bone correction, and try other
distillation targets and more real images per batch. Repeated runs and a larger random holdout with children would
show which differences are real.

*Thesis: Section 7.2.*
