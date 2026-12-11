"""Train a small, single-stage YOLO-style detector on composites of shape crops."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import tensorflow as tf


SIZE = 128
GRID = 16
CLASSES = ["circle", "square", "triangle", "star", "heart"]


def read_crops(data):
    with (data / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    splits = {split: [[] for _ in CLASSES] for split in ("train", "val", "test")}
    for row in rows:
        with Image.open(data / row["path"]) as prepared:
            image = prepared.convert("L")
            mask = image.point(lambda value: 255 if value > 28 else 0)
            bounds = mask.getbbox()
            if bounds:
                splits[row["split"]][CLASSES.index(row["label"])].append(image.crop(bounds))
    return splits


def make_composites(crops, count, seed):
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))
    images = np.zeros((count, SIZE, SIZE, 1), dtype=np.float32)
    targets = np.zeros((count, GRID, GRID, 5 + len(CLASSES)), dtype=np.float32)
    for index in range(count):
        base = rng.uniform(.69, 1) + xx * rng.uniform(-.09, .09) + yy * rng.uniform(-.09, .09)
        base += rng.normal(0, .014, (SIZE, SIZE))
        if rng.random() < .32:
            period = rng.integers(9, 25)
            shadow = rng.uniform(.018, .075)
            base[rng.integers(period)::period, :] -= shadow
            base[:, rng.integers(period)::period] -= shadow
        image = np.clip(base, 0, 1)
        boxes = []
        target = targets[index]
        desired = rng.integers(2, 14) if rng.random() < .48 else rng.integers(1, 7)
        for _ in range(85):
            if len(boxes) >= desired:
                break
            label = int(rng.integers(len(CLASSES)))
            choices = crops[label]
            crop = choices[int(rng.integers(len(choices)))]
            angle = rng.uniform(-30, 30) if rng.random() < .9 else rng.uniform(-165, 165)
            transformed = crop.rotate(float(angle), resample=Image.Resampling.BICUBIC, expand=True)
            tight = transformed.point(lambda value: 255 if value > 24 else 0).getbbox()
            if tight is None:
                continue
            transformed = transformed.crop(tight)
            largest = int(rng.integers(10, 29) if desired > 6 else rng.integers(16, 53))
            ratio = largest / max(transformed.size)
            width = max(6, round(transformed.width * ratio * rng.uniform(.85, 1.15)))
            height = max(6, round(transformed.height * ratio * rng.uniform(.85, 1.15)))
            x0 = int(rng.integers(2, SIZE - width - 1))
            y0 = int(rng.integers(2, SIZE - height - 1))
            x1, y1 = x0 + width, y0 + height
            cx, cy = ((x0 + x1) / 2) * GRID / SIZE, ((y0 + y1) / 2) * GRID / SIZE
            row, col = int(cy), int(cx)
            if target[row, col, 4] or any(
                x0 < prior[2] + 1 and x1 > prior[0] - 1
                and y0 < prior[3] + 1 and y1 > prior[1] - 1
                for prior in boxes
            ):
                continue
            glyph = transformed.resize((width, height), Image.Resampling.LANCZOS)
            if rng.random() < .17:
                glyph = glyph.filter(ImageFilter.MaxFilter(3))
            ink = np.asarray(glyph, dtype=np.float32) / 255
            ink = np.minimum(ink * rng.uniform(.45, 1.3), 1)
            image[y0:y1, x0:x1] *= 1 - ink
            boxes.append((x0, y0, x1, y1))
            target[row, col, :5] = cx - col, cy - row, width / SIZE, height / SIZE, 1
            target[row, col, 5 + label] = 1
        images[index, ..., 0] = image
    return images, targets


def build_detector():
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input((SIZE, SIZE, 1)),
        layers.Conv2D(12, 5, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(24, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(36, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.Conv2D(5 + len(CLASSES), 1, bias_initializer=tf.keras.initializers.Constant(
            [0, 0, -1.7, -1.7, -3.0] + [0] * len(CLASSES)), name="yolo_head"),
    ], name="tiny_shape_yolo")


def yolo_loss(target, output):
    present = target[..., 4]
    objects = tf.maximum(tf.reduce_sum(present), 1.0)
    confidence = tf.sigmoid(output[..., 4])
    confidence_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=present, logits=output[..., 4])
    confidence_loss *= present + (1 - present) * .4 * tf.square(confidence)
    centers = tf.sigmoid(output[..., :2])
    dimensions = tf.sigmoid(output[..., 2:4])
    distance = tf.reduce_sum(tf.square(centers - target[..., :2]), axis=-1)
    distance += tf.reduce_sum(tf.square(tf.sqrt(dimensions + 1e-6) - tf.sqrt(target[..., 2:4] + 1e-6)), axis=-1)
    classes = tf.nn.softmax_cross_entropy_with_logits(labels=target[..., 5:], logits=output[..., 5:])
    return (tf.reduce_sum(confidence_loss) + tf.reduce_sum(present * (8 * distance + classes))) / objects


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return intersection / max(1e-8, area(a) + area(b) - intersection)


def predictions(output):
    sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -80, 80)))
    boxes = sigmoid(output[..., :5])
    class_scores = tf.nn.softmax(output[..., 5:], axis=-1).numpy()
    best = np.argmax(class_scores, axis=-1)
    scores = boxes[..., 4] * np.max(class_scores, axis=-1)
    candidates = []
    for row, col in zip(*np.where(scores >= .015)):
        cx, cy, width, height, _ = boxes[row, col]
        x, y = (col + cx) / GRID, (row + cy) / GRID
        candidates.append((float(scores[row, col]), int(best[row, col]), [x-width/2, y-height/2, x+width/2, y+height/2]))
    kept = []
    for score, label, box in sorted(candidates, key=lambda x: -x[0]):
        if all(label != prior[1] or iou(box, prior[2]) <= .35 for prior in kept):
            kept.append((score, label, box))
    return kept


def evaluate(model, images, targets):
    detected = [predictions(tensor) for tensor in model.predict(images, batch_size=24, verbose=0)]
    expected = []
    for target in targets:
        boxes = []
        for row, col in zip(*np.where(target[..., 4] == 1)):
            cx, cy, w, h = target[row, col, :4]
            x, y = (col + cx) / GRID, (row + cy) / GRID
            boxes.append((int(np.argmax(target[row, col, 5:])), [x-w/2, y-h/2, x+w/2, y+h/2]))
        expected.append(boxes)
    by_class = {}
    for label, name in enumerate(CLASSES):
        count = sum(sum(class_id == label for class_id, _ in row) for row in expected)
        candidates = sorted([
            (score, n, box) for n, row in enumerate(detected) for score, class_id, box in row if class_id == label
        ], key=lambda x: -x[0])
        used = set()
        correct = []
        for _, image, box in candidates:
            matches = [(iou(box, true), index) for index, (class_id, true) in enumerate(expected[image])
                       if class_id == label and (image, index) not in used]
            overlap, index = max(matches, default=(0, -1))
            correct.append(overlap >= .5)
            if overlap >= .5:
                used.add((image, index))
        true_positives = np.cumsum(correct)
        recall = true_positives / max(count, 1)
        precision = true_positives / np.arange(1, len(correct) + 1)
        ap = np.mean([np.max(precision[recall >= r], initial=0) for r in np.linspace(0, 1, 101)])
        shown = sum(score >= .30 for score, _, _ in candidates)
        by_class[name] = {"ap50": float(ap), "support": count, "detections_at_0_30": shown,
                          "correct_at_0_30": int(np.sum(correct[:shown]))}
    return {"images": len(images), "map50": float(np.mean([item["ap50"] for item in by_class.values()])),
            "per_class": by_class}


def export_browser(model, output):
    weights_dir = output / "browser"
    weights_dir.mkdir(exist_ok=True)
    specs, offset = [], 0
    with (weights_dir / "weights.bin").open("wb") as binary:
        for layer in model.layers:
            config = layer.get_config()
            kind = type(layer).__name__
            keys = {"Conv2D": ("filters", "kernelSize", "strides", "padding", "activation"),
                    "MaxPooling2D": ("poolSize", "strides", "padding")}[kind]
            config_names = {"kernelSize": "kernel_size", "poolSize": "pool_size"}
            options = {key: config[config_names.get(key, key)] for key in keys}
            weights = []
            for value in layer.get_weights():
                value = np.asarray(value, dtype="<f4")
                binary.write(value.tobytes())
                weights.append({"shape": list(value.shape), "start": offset, "length": value.size})
                offset += value.size
            specs.append({"type": kind, "config": options, "weights": weights})
    (weights_dir / "model.json").write_text(json.dumps({"detector": {"inputShape": [SIZE, SIZE, 1], "layers": specs}}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to data/prepared_v1")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    crops = read_crops(args.data)
    print("Preparing independent training, validation, and test composites", flush=True)
    x_train, y_train = make_composites(crops["train"], 1100, 42)
    x_val, y_val = make_composites(crops["val"], 160, 43)
    x_test, y_test = make_composites(crops["test"], 160, 44)
    model = build_detector()
    model.compile(optimizer=tf.keras.optimizers.Adam(.002), loss=yolo_loss)
    best = args.output / "best.weights.h5"
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs, batch_size=24,
        callbacks=[tf.keras.callbacks.ModelCheckpoint(best, save_weights_only=True, save_best_only=True),
                   tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=.6),
                   tf.keras.callbacks.EarlyStopping(patience=6)], verbose=2)
    model.load_weights(best)
    metrics = evaluate(model, x_test, y_test)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    export_browser(model, args.output)
    print(json.dumps(metrics, indent=2), flush=True)
