# Multi-shape detection

The browser demo includes a compact YOLO-style detector implemented in TensorFlow/Keras. One forward pass predicts a center, width, height, objectness and five class scores for each cell of a 16 × 16 grid. The input is a 128 × 128 grayscale image. Inference combines objectness with class probability and applies non-maximum suppression. It uses the same TensorFlow.js runtime as the original demo.

## Training and evaluation

We trained from scratch on 1,100 multi-shape composites assembled from the existing real **training** crops. The validation and test sets use 160 composites each, made only from their corresponding frozen source-sheet splits. Placement supplies object labels and box coordinates. Each image includes random shape sizes, orientations, positions and paper variations. The images are generated layouts made from real drawings.

The saved model was selected by validation loss during a 20-epoch run. The default detection pass reached **0.674 mAP@0.50** on 160 held-out composites with 886 annotated shapes. At the reported 0.30 evaluation threshold the detector made 966 predictions, of which 626 matched the annotated class and box at IoU ≥ 0.50. The demo displays boxes at 0.35 confidence in standard mode. See [metrics.json](metrics.json) for class-level results and [history.json](history.json) for training.

A full held-out phone photo with 35 small, faint drawings produced no boxes in the single-pass smoke check. The **Crowded or faint sheet** option adjusts contrast and scans overlapping tiles. It returned boxes on that photo and still made errors. The composite benchmark uses the single-pass detector. It does not establish performance on independently annotated multi-shape phone captures. The built-in multi-shape example is a composite from the held-out set.

## Reproduce

Run from the repository root in the TensorFlow training environment:

~~~sh
python tools/train_shape_detector.py --data data/prepared_v1 --output runs/detection_v1
~~~

This saves the best Keras weights, history, metrics and a **browser** directory. To use new weights in the demo, copy **model.json** and **weights.bin** from that directory to **docs/shape-site/detector/**.

