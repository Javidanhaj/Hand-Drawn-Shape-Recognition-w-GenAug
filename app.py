"""Load trained Keras checkpoints and launch the shape demo."""



import argparse

from pathlib import Path



import gradio as gr

import numpy as np

from PIL import Image, ImageFilter, ImageOps

from tensorflow import keras



CLASSES = ('circle', 'square', 'triangle', 'star', 'heart')

SIZE = 32

EXTENSIONS = {'.jpeg', '.jpg', '.png', '.webp', '.bmp', '.tif', '.tiff'}



def preprocess(photo, show_steps=False):

    """Locate dark strokes on light paper and encode ink as high intensity."""

    gray = ImageOps.exif_transpose(photo).convert("L")

    if min(gray.size) < 16:

        raise ValueError("Image is too small. Use the original photo.")

    gray.thumbnail((750, 750), Image.Resampling.LANCZOS)

    pixels = np.asarray(gray, dtype=np.float32)

    paper = np.percentile(pixels, 85)

    ink = paper - pixels

    strong = ink >= max(24, paper * 0.20)

    # Ignore a thin perimeter when locating the drawing.

    h, w = strong.shape

    edge_y, edge_x = max(1, h // 50), max(1, w // 50)

    strong[:edge_y] = strong[-edge_y:] = False

    strong[:, :edge_x] = strong[:, -edge_x:] = False

    ys, xs = np.where(strong)

    if len(xs) < max(12, pixels.size * 0.0004):

        raise ValueError("No clear dark drawing found on light paper.")

    # Robust bounds limit the impact of isolated specks.

    x0, x1 = np.percentile(xs, [0.15, 99.85]).astype(int)

    y0, y1 = np.percentile(ys, [0.15, 99.85]).astype(int)

    span = max(x1 - x0 + 1, y1 - y0 + 1)

    if min(x1 - x0, y1 - y0) < 5 or strong.mean() > 0.55:

        raise ValueError("Drawing area looks unusable. Use one complete shape on plain paper.")

    contrast = max(35, np.percentile(ink[strong], 95))

    normalized = np.clip((ink - 10) / contrast, 0, 1)

    patch = Image.fromarray(np.uint8(normalized[y0:y1 + 1, x0:x1 + 1] * 255))

    side = span + 2 * max(2, round(span * 0.14))

    canvas = Image.new("L", (side, side))

    canvas.paste(patch, ((side - patch.width) // 2, (side - patch.height) // 2))

    resized = canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS)

    return (patch, canvas, resized) if show_steps else resized



def image_array(image):

    # Preserve the grayscale channel as Keras expects (height, width, channels).

    return np.asarray(image.convert("L"), dtype=np.float32)[..., None] / 255



class ShapeModels:

    def __init__(self, run):

        self.cnn_a = keras.models.load_model(run / "cnn_a.keras", compile=False)

        self.cnn_b = keras.models.load_model(run / "cnn_b.keras", compile=False)

        self.decoder = keras.models.load_model(run / "decoder.keras", compile=False)



    def compare(self, photo):

        prepared = preprocess(photo)

        batch = image_array(prepared)[None, ...]

        scores_a = self.cnn_a(batch, training=False).numpy()[0].tolist()

        scores_b = self.cnn_b(batch, training=False).numpy()[0].tolist()

        preview = ImageOps.invert(prepared).resize((192, 192), Image.Resampling.NEAREST)

        return dict(zip(CLASSES, scores_a)), dict(zip(CLASSES, scores_b)), preview



    def generate(self, class_name):

        count = 8

        latent_size = int(self.decoder.inputs[0].shape[-1])

        latent = np.random.standard_normal((count, latent_size)).astype("float32")

        condition = np.eye(len(CLASSES), dtype="float32")[np.full(count, CLASSES.index(class_name))]

        generated = self.decoder([latent, condition], training=False).numpy()

        return [

            ImageOps.invert(Image.fromarray(np.uint8(image[..., 0].clip(0, 1) * 255)))

            .resize((128, 128), Image.Resampling.NEAREST)

            for image in generated

        ]





LAB_CSS = """
#shape-lab { max-width: 1190px; margin: 0 auto; padding: 24px 24px 36px; }
#shape-lab .lab-hero {
    display:flex; align-items:center; justify-content:space-between; gap:24px;
    padding:28px 32px; margin-bottom:14px; border-radius:22px;
    border:1px solid var(--border-color-primary);
    background:linear-gradient(115deg,var(--background-fill-primary),var(--primary-50));
}
.dark #shape-lab .lab-hero { background:linear-gradient(115deg,var(--background-fill-primary),#102925); }
#shape-lab .lab-hero h1 {
    margin:0 0 7px; font-size:clamp(1.8rem,4vw,2.8rem); line-height:1.08;
    letter-spacing:-.055em; color:var(--body-text-color);
}
#shape-lab .lab-hero p { margin:0; color:var(--body-text-color); opacity:.8; }
#shape-lab .lab-shapes { color:var(--primary-600); font-size:clamp(1.2rem,2.8vw,2rem); letter-spacing:.13em; flex:0 0 auto; }
.dark #shape-lab .lab-shapes { color:#5eead4; }
#shape-lab .lab-workspace {
    display:grid; grid-template-columns:minmax(0,1.22fr) minmax(0,1fr); align-items:start; gap:18px;
}
#shape-lab .lab-panel {
    min-width:0 !important; padding:18px; border:1px solid var(--border-color-primary);
    border-radius:18px; background:var(--background-fill-primary);
}
#shape-lab .lab-panel h2 { margin:0 0 3px; font-size:1.14rem; letter-spacing:-.02em; }
#shape-lab .lab-results { gap:10px; }
#shape-lab .lab-results > * { min-width:0 !important; }
#shape-lab .lab-tools button { min-width:112px; }
#shape-lab .lab-status:empty { display:none; }
@media (max-width:800px) {
    #shape-lab { padding:14px 12px 28px; }
    #shape-lab .lab-hero { padding:22px 18px; }
    #shape-lab .lab-shapes { display:none; }
    #shape-lab .lab-workspace { grid-template-columns:minmax(0,1fr); gap:12px; }
    #shape-lab .lab-panel { padding:12px; }
}
"""


def design_options():
    theme = gr.themes.Soft(
        primary_hue="teal", secondary_hue="emerald", neutral_hue="slate",
        font=["Inter", "Segoe UI", "sans-serif"],
    )
    return {"theme": theme, "css": LAB_CSS}


def build_demo(models):

    def compare_photo(edited):
        photo = edited.get("composite") if edited else None
        if photo is None and edited:
            photo = edited.get("background")
        if photo is None:
            return None, None, None, "Upload a photo first."
        try:
            scores_a, scores_b, preview = models.compare(photo)
        except (OSError, ValueError) as error:
            return None, None, None, str(error)
        return scores_a, scores_b, preview, ""

    def compare_drawing(drawing):
        composite = drawing.get("composite") if drawing else None
        if composite is None:
            return None, None, None, "Draw one shape on the canvas first."
        # Flatten transparency onto white before reusing the photo preprocessing.
        ink = composite.convert("RGBA")
        background = Image.new("RGBA", ink.size, "white")
        background.alpha_composite(ink)
        canvas = background.convert("L")
        dark = canvas.point(lambda value: 255 if value < 128 else 0)
        bounds = dark.getbbox()
        if not bounds:
            return None, None, None, "Draw one shape on the canvas first."
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        span = max(width, height)
        # A fixed brush can dominate the resized outline of a small drawing.
        if span < 0.24 * min(canvas.size):
            thinner = canvas.filter(ImageFilter.MaxFilter(5))
            original_ink = dark.histogram()[255]
            remaining_ink = sum(thinner.histogram()[:128])
            if remaining_ink >= 0.35 * original_ink:
                canvas = thinner
        try:
            scores_a, scores_b, preview = models.compare(canvas)
        except (OSError, ValueError):
            return None, None, None, "Draw one clear shape with the black pen, then try again."
        message = ""
        guess_a = max(scores_a, key=scores_a.get)
        guess_b = max(scores_b, key=scores_b.get)
        if guess_a != guess_b:
            message = "The CNNs predicted different classes."
        return scores_a, scores_b, preview, message

    def comparison_outputs():
        gr.Markdown("## Model comparison")
        status = gr.Markdown(elem_classes=["lab-status"])
        with gr.Row(elem_classes=["lab-results"]):
            scores_a = gr.Label(label="CNN A · Real only", num_top_classes=len(CLASSES))
            scores_b = gr.Label(label="CNN B · Real + generated", num_top_classes=len(CLASSES))
        preview = gr.Image(label="32 × 32 model input", image_mode="L", interactive=False, height=174)
        return [scores_a, scores_b, preview, status]

    canvas_size = (360, 360)

    def blank_canvas():
        return Image.new("RGB", canvas_size, "white")

    # Gradio 6 moved theme and CSS from Blocks to launch.
    older_api = int(gr.__version__.split(".")[0]) < 6
    with gr.Blocks(title="Hand-Drawn Shape Lab", **(design_options() if older_api else {})) as demo:
        with gr.Column(elem_id="shape-lab"):
            gr.HTML(
                '<header class="lab-hero"><div><h1>Hand-Drawn Shape Lab</h1>'
                '<p>Draw or upload a shape and compare two CNNs.</p></div>'
                '<div class="lab-shapes" aria-hidden="true">○ □ △ ☆ ♡</div></header>'
            )
            with gr.Tab("Draw a shape"):
                with gr.Row(elem_classes=["lab-workspace"]):
                    with gr.Column(elem_classes=["lab-panel"]):
                        gr.Markdown("## Drawing canvas\nDraw a circle, square, triangle, star, or heart.")
                        drawing = gr.Sketchpad(
                            value=blank_canvas(), show_label=False, label="Drawing canvas",
                            type="pil", canvas_size=canvas_size, fixed_canvas=True, height=390,
                            transforms=(), layers=False,
                            brush=gr.Brush(default_size=4, colors=["#000000"], color_mode="fixed"),
                        )
                        with gr.Row(elem_classes=["lab-tools"]):
                            classify = gr.Button("Classify drawing", variant="primary")
                            clear = gr.Button("Clear canvas")
                    with gr.Column(elem_classes=["lab-panel"]):
                        outputs = comparison_outputs()
                classify.click(compare_drawing, drawing, outputs)
                clear.click(lambda: (blank_canvas(), None, None, None, ""), outputs=[drawing, *outputs])

            with gr.Tab("Upload a photo"):
                with gr.Row(elem_classes=["lab-workspace"]):
                    with gr.Column(elem_classes=["lab-panel"]):
                        gr.Markdown("## Photo crop\nFrame one complete shape with some space around it, then apply the crop.")
                        photo = gr.ImageEditor(
                            type="pil", image_mode="RGB", sources=["upload"], transforms=["crop"],
                            brush=False, eraser=False, layers=False, format="png", height=390,
                            label="Upload and crop one shape", show_label=False,
                        )
                        example_dir = Path(__file__).with_name("examples")
                        examples = sorted(str(p) for p in example_dir.glob("*") if p.suffix.lower() in EXTENSIONS)
                        if examples:
                            gr.Examples(examples, inputs=photo, label="Try an example")
                        classify_photo = gr.Button("Classify photo", variant="primary")
                    with gr.Column(elem_classes=["lab-panel"]):
                        photo_outputs = comparison_outputs()
                classify_photo.click(compare_photo, photo, photo_outputs)
                photo.change(lambda: (None, None, None, ""), outputs=photo_outputs)

            with gr.Tab("Generate shapes"):
                with gr.Row(elem_classes=["lab-workspace"]):
                    with gr.Column(elem_classes=["lab-panel"]):
                        gr.Markdown("## Shape generator\nChoose a class to see examples from the cVAE decoder.")
                        label = gr.Dropdown(list(CLASSES), value="circle", label="Shape")
                        generate = gr.Button("Generate drawings", variant="primary")
                    with gr.Column(elem_classes=["lab-panel"]):
                        gallery = gr.Gallery(label="Generated drawings", interactive=False, columns=4)
                generate.click(models.generate, label, gallery)
    return demo





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--run", type=Path, default=Path(__file__).parent / "runs/v1")

    args = parser.parse_args()

    required = ["cnn_a.keras", "cnn_b.keras", "decoder.keras"]

    missing = [name for name in required if not (args.run / name).is_file()]

    if missing:

        parser.exit(1, f"Copy the trained models to {args.run}. Missing files: {missing}\n")

    models = ShapeModels(args.run)

    options = design_options() if int(gr.__version__.split(".")[0]) >= 6 else {}
    build_demo(models).launch(inbrowser=True, **options)
