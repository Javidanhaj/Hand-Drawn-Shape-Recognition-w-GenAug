# Dataset and capture notes

The group collected the drawings on printed A4 grids, with one independently drawn shape per cell and seven rows of five shapes per full sheet. Each retained image is a single-symbol crop from a photographed sheet. The teammate supplied scan-like phone captures as labeled PNG crops. Javidan supplied sheet photographs and tested changes in lighting and phone angle. The active set retains 40 crops per class from each contributor. The experiment used the selected crops and their folder labels.

- Classes and labels: circle, square, triangle, star and heart. See the label folder and split manifest.
- Selection: the teammate's import contained 56 crops per class. For the balanced set, the group retained 40 per contributor per class. Selection excluded examples outside the retained set before the notebook's preprocessing check. That check retained all 400 supplied crops. A zero in the preprocessing rejection log does not describe the earlier selection stage.
- Provenance: balanced_dataset_sources.json maps each crop to its contributor, source sheet filename, and grid position. Full-sheet originals available locally are excluded from Git. The dataset used in training consists of the 400 single-shape crops.
- Capture unit: multiple independently drawn symbols were photographed together before cropping. We use one sheet as the split unit to keep related backgrounds and capture conditions together.
- Splits: 12 source sheets for train, two for validation and two for test. Validation and test each use one sheet per contributor. Each physical source sheet belongs to one split. The manifest stores relative paths, labels, groups and checksums.
- Preprocessing: grayscale, identify dark strokes relative to paper brightness, crop around the detected ink with margin, square-pad without stretching, and resize to 32 x 32. Model tensors encode ink as higher intensity. The app shows a light-background preview for readability.

| Class | Per contributor | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Circle | 40 | 80 | 58 | 11 | 11 |
| Square | 40 | 80 | 58 | 11 | 11 |
| Triangle | 40 | 80 | 58 | 11 | 11 |
| Star | 40 | 80 | 58 | 11 | 11 |
| Heart | 40 | 80 | 58 | 11 | 11 |
| **Total** | **200** | **400** | **290** | **55** | **55** |
