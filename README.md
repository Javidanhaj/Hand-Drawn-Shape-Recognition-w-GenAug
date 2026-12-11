# Hand-Drawn Shape Lab

Can generated training images help a CNN recognize unseen real drawings? This two-person deep learning project compares two TensorFlow/Keras classifiers on circles, squares, triangles, stars, and hearts. The Gradio app lets you draw or upload one symbol, see both models' scores, and generate new drawings with a conditional variational autoencoder (cVAE).

## Results

| Classifier | Training images | Real test accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| CNN A | 290 real | 54/55 (98.18%) | 0.9818 |
| CNN B | 290 real + 236 generated | 54/55 (98.18%) | 0.9818 |

Synthetic augmentation did not improve the top-label results in this experiment. Both classifiers made the same mistake: a square predicted as a triangle. The 55 test crops come from two held-out sheets, so the score describes that test set. Exploratory app checks found failures with graph paper, strong perspective, and unusually wide triangles.

![Five representative held-out predictions](results/representative_cases.png)

[Error analysis and per-class scores](results/ANALYSIS.md) · [Confusion matrices](runs/v1/test/confusion_matrices.png) · [Project report](docs/Project_Report.pdf)

## Browser demo

The GitHub Pages version in [docs/](docs/) runs both trained CNNs and the cVAE decoder with TensorFlow.js. Photos and drawings are processed in the browser. The page uses the same model weights, with browser image resizing for its 32 × 32 input.

To preview the site from the repository root:

~~~sh
python -m http.server 8000 --directory docs
~~~

Open http://localhost:8000. To publish, push the new files, then choose **Settings → Pages → Deploy from a branch → main → /docs**. TensorFlow.js is bundled with its [Apache 2.0 license](docs/shape-site/vendor/LICENSE.txt).

To regenerate the browser weights from the saved Keras checkpoints, run python tools/export_pages_models.py in the training environment.

### Webcam and multiple shapes

Select **Webcam**, start the camera, and capture a frame. Webcam access requires localhost or HTTPS and your permission. The camera stops after capture. Select **Multiple shapes** to draw or photograph several shapes and see each detection box. Use **Crowded or faint sheet** for overlapping inference tiles and contrast adjustment. See the [detector results and training notes](results/detection/README.md).

## Run the Python demo

From the repository root, use a 64-bit Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open the address shown in the terminal. Draw a shape, try the included group-collected photo under **Upload a photo**, or use **Generate shapes**. For uploads, wait for the photo preview before classifying. The app reads the two CNN checkpoints and the cVAE decoder from `runs/v1/`. Use `python app.py --run PATH` to open another completed run.

[View the Gradio demo screenshot](docs/demo.jpg)

## Experiment design

- **Dataset.** We collected 400 single-shape crops from photographed A4 sheets, with 80 images per class. Whole sheets stay in one split to reduce leakage: 290 training, 55 validation, and 55 test images.
- **Preprocessing.** Grayscale conversion, ink crop, square padding, and aspect-ratio-preserving resize to 32×32. Both training and inference use the same preprocessing.
- **Models.** Both CNNs use the same architecture, train-only rotation and translation, and real validation split. The class-conditioned VAE trains only on the real training split. Visual screening kept 236 of 290 generated candidates for CNN B.
- **Evaluation.** Accuracy, macro F1, class-level scores, and confusion matrices use the same real test images. The training sets differ in size, so the runs use different numbers of optimizer steps per epoch.

[Dataset and capture notes](data/DATASET.md) · [Frozen split manifest](data/prepared_v1/manifest.csv) · [Synthetic review decisions](runs/v1/synthetic/review.csv)

## Open or reproduce the notebook

Install the notebook dependencies:

```sh
python -m pip install -r requirements-training.txt
```

Open [Shape_Project_v1.ipynb](Shape_Project_v1.ipynb) from the repository root in Jupyter or PyCharm. With `RUN_NAME = "v1"`, **Run All** displays the saved checkpoints, plots, and results. To retrain, choose a new run name, run through image generation, record each accept/reject decision in the generated review CSV, then resume at CNN B. In Colab, keep the repository in Drive and set `ROOT` in the setup cell to that folder.

## My contribution

I organized the A4 collection, contributed 200 of the retained drawings, photographed my sheets, and tested the app with new phone photos and canvas drawings. My teammate contributed the other 200 retained drawings and supplied labeled crops. The project develops hands-on experience with data preparation, leakage-aware evaluation, generative augmentation, and interactive model inference.
