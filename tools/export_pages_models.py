"""Export the saved Keras run for browser inference without retraining."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras


LAYER_ARGUMENTS = {
    "Conv2D": ("filters", "kernel_size", "strides", "padding", "activation"),
    "Conv2DTranspose": ("filters", "kernel_size", "strides", "padding", "activation"),
    "MaxPooling2D": ("pool_size", "strides", "padding"),
    "Flatten": (),
    "Dense": ("units", "activation"),
    "Reshape": ("target_shape",),
}


def camel_case(key):
    first, *rest = key.split("_")
    return first + "".join(part.capitalize() for part in rest)


def export_models(run, output):
    output.mkdir(parents=True, exist_ok=True)
    models = {
        name: keras.models.load_model(run / f"{name}.keras", compile=False)
        for name in ("cnn_a", "cnn_b", "decoder")
    }
    specs = {}
    offset = 0
    with (output / "weights.bin").open("wb") as binary:
        for name, model in models.items():
            layers = []
            for layer in model.layers:
                kind = type(layer).__name__
                # Augmentation is an identity during prediction. The browser joins
                # the decoder's latent and class inputs before its first dense layer.
                if kind in {"InputLayer", "Concatenate"} or layer.name == "training_augmentation":
                    continue
                config = layer.get_config()
                options = {camel_case(key): config[key] for key in LAYER_ARGUMENTS[kind]}
                weights = []
                for weight in layer.get_weights():
                    values = np.asarray(weight, dtype="<f4")
                    binary.write(values.tobytes())
                    weights.append({"shape": list(values.shape), "start": offset, "length": values.size})
                    offset += values.size
                layers.append({"type": kind, "config": options, "weights": weights})
            shape = [sum(int(item.shape[-1]) for item in model.inputs)] if name == "decoder" else list(model.input_shape[1:])
            specs[name] = {"inputShape": shape, "layers": layers}
    (output / "models.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return models


def save_reference(models, data, path):
    with (data / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        test_rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    batch = np.stack([
        np.asarray(Image.open(data / row["path"]).convert("L"), dtype=np.float32) / 255
        for row in test_rows
    ])[..., None]
    latent = np.random.default_rng(42).normal(size=(5, 16)).astype(np.float32)
    labels = np.eye(5, dtype=np.float32)
    reference = {
        "inputs": batch.reshape(len(batch), -1).tolist(),
        "cnn_a": models["cnn_a"](batch, training=False).numpy().tolist(),
        "cnn_b": models["cnn_b"](batch, training=False).numpy().tolist(),
        "latent": latent.tolist(),
        "decoder": models["decoder"]([latent, labels], training=False).numpy().reshape(5, -1).tolist(),
    }
    path.write_text(json.dumps(reference), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional Keras parity-test fixture")
    args = parser.parse_args()
    models = export_models(args.root / "runs/v1", args.output or args.root / "docs/shape-site/models")
    if args.reference:
        save_reference(models, args.root / "data/prepared_v1", args.reference)
