# Final results

| Model | Real train | Generated train | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| CNN A | 290 | 0 | 54/55 | 98.18% | 0.9818 |
| CNN B | 290 | 236 | 54/55 | 98.18% | 0.9818 |

Both models made the same error on the held-out real test crops. The observed difference was zero. The test covers 55 crops from two source sheets, so the experiment has limited coverage of new writers and shooting conditions. The training settings matched, but the different training-set sizes gave 10 optimizer steps per epoch for A and 17 for B. Each used its own lowest validation-loss checkpoint.

Per-class metrics for both models:

| Class | Precision | Recall | F1 | Real test images |
|---|---:|---:|---:|---:|
| Circle | 1.000 | 1.000 | 1.000 | 11 |
| Square | 1.000 | 0.909 | 0.952 | 11 |
| Triangle | 0.917 | 1.000 | 0.957 | 11 |
| Star | 1.000 | 1.000 | 1.000 | 11 |
| Heart | 1.000 | 1.000 | 1.000 | 11 |

## Five held-out cases

See representative_cases.png and representative_cases.csv. The notes describe visible features and plausible explanations. They do not identify which pixels the CNN used.

1. **Circle 054** — both correct. The outline is uneven but closed and rounded. Both score it lower than their strongest circles.
2. **Square 036** — both predict triangle, at 93.4% and 99.4%. The box appears small and low in the prepared tile, with a faint mark above it. The crop likely leaves too much empty space and reduces the box's effective resolution. Inspecting faint marks in crop detection is a useful follow-up.
3. **Triangle 053** — both correct. The oblique and vertical edges survive resizing, though the outline is faint. The models give it 69.0% and 79.0%.
4. **Star 057** — both correct on a hand-drawn crossed star. Its point pattern remains visible even where strokes cross. B gives a higher score on this case, but the top prediction is unchanged.
5. **Heart 057** — both correct. The two lobes and downward point remain visible despite a long pen tail. B also gives this example a higher score.

## Exploratory app observations

In separate manual checks shown during development, four photos on graph paper were predicted as hearts by both models. Some had strong perspective, blur, spiral binding or a hand shadow. The 32 x 32 previews showed that background structure could dominate the prepared image. A wide right triangle drawn on the canvas was visible in the prepared preview and was still predicted as a star by both models. This suggests a second failure mode involving unfamiliar outline geometry even when the crop retains the shape. These observations sit outside the formal test set.

For follow-up, collect one-shape photos across more writers and surface types, including varied triangle proportions. Evaluate lighting normalization and better ink isolation on validation captures before trying them on a newly held-out set. Preserve raw model scores and report failure cases even when scores are high.
