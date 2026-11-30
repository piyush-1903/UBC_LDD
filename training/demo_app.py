"""Point-and-click demo of the critical function prototype. Runs offline on a laptop CPU.

    pip install gradio
    python training/demo_app.py

Opens the demo at http://127.0.0.1:7860 in your browser. Images never leave the laptop.

By default it loads the fold 0 cross-validation model, and the example images
come from fold 0 patients, so the model has never seen the examples. To use the
model trained on every patient instead:

    python training/demo_app.py --weights runs/efficientnet_b0/all/model.pt
"""
import argparse
import os
import re
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage pings; works offline

import cv2
import gradio as gr
import numpy as np

from config import CLASSES, REPO_ROOT
from infer import CANVAS, InvalidImage, standardize, to_tensor, validate_and_load
from model import load_checkpoint, predict_with_gradcam

NAMES = {"healthy": "Healthy", "pneumonia": "Pneumonia", "covid": "COVID-19"}
DEMO_DIR = Path(__file__).resolve().parent / "demo_images"
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "efficientnet_b0" / "fold0" / "model.pt"
LABEL_IN_NAME = re.compile(r"^\d+_(healthy|pneumonia|covid)_")
SOURCES = {"born_pocus": "Born POCUS", "covidx_us": "COVIDx-US", "katumba": "Katumba"}


def dataset_label(path: str):
    """Example files are named like 07_covid_katumba.png, so the demo can show the true label."""
    m = LABEL_IN_NAME.match(Path(path).name)
    return m.group(1) if m else None


def example_label(path: str) -> str:
    """Button text for each example, e.g. '7. COVID-19 (Katumba)'."""
    number, _, rest = Path(path).stem.partition("_")
    number = number.lstrip("0") or "0"
    truth = dataset_label(path)
    if not truth:
        return f"{number}. {rest.replace('_', ' ').capitalize()} (should be rejected)"
    source = rest.split("_", 1)[-1]
    return f"{number}. {NAMES[truth]} ({SOURCES.get(source, source)})"


def make_classifier(weights: Path):
    model, ckpt = load_checkpoint(weights)

    def classify(path):
        if not path:
            return None, None, "Upload a lung ultrasound image or click an example below."
        t0 = time.perf_counter()
        try:
            img = validate_and_load(Path(path))                                     # FSD 2
        except InvalidImage as e:
            return None, None, f"**Rejected: {e}.**\n\nThe system checks every file before analysing it."
        canvas, small = standardize(img, ckpt["img_size"])                           # FSD 3
        x = to_tensor(small, ckpt["gray_mean"], ckpt["gray_std"])
        probs, cam = predict_with_gradcam(model, x)                                  # FSD 4, 5, 6
        probs, cam = probs[0].numpy(), cam[0].numpy()
        seconds = time.perf_counter() - t0

        heat = cv2.applyColorMap((cv2.resize(cam, (CANVAS, CANVAS)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        top = CLASSES[int(probs.argmax())]
        scores = {NAMES[c]: float(p) for c, p in zip(CLASSES, probs)}
        lines = [f"## {NAMES[top]} ({probs.max():.0%})"]
        truth = dataset_label(path)
        if truth:
            verdict = "The model got this one right." if truth == top else "The model got this one wrong."
            lines.append(f"Dataset label: **{NAMES[truth]}**. {verdict}")
        lines.append(f"Time for this image: **{seconds:.2f} s** on this CPU, including the heatmap (target: 5 s or less).")
        lines.append(f"The heatmap shows the regions that raised the {NAMES[top]} score most (Grad-CAM).")
        return overlay, scores, "\n\n".join(lines)                                   # FSD 7

    # Warm-up: the first pass through the network is slow while PyTorch sets up,
    # so do it now instead of on the first click in front of the audience.
    warm = np.zeros((ckpt["img_size"], ckpt["img_size"]), np.uint8)
    predict_with_gradcam(model, to_tensor(warm, ckpt["gray_mean"], ckpt["gray_std"]))
    return classify, ckpt


def build_ui(classify, weights: Path, ckpt: dict):
    examples = sorted(str(p) for p in DEMO_DIR.glob("*.png"))
    fold = ckpt["fold"].replace("fold", "fold ")
    trained_on = ("every patient, including the examples" if ckpt["fold"] == "all" else
                  f"every patient outside {fold}; the example images are {fold} patients it never saw")
    with gr.Blocks(title="Lung ultrasound classifier: CFP demo") as demo:
        gr.Markdown("# Lung ultrasound classifier\n"
                    "Critical function prototype: healthy, pneumonia or COVID-19 from one ultrasound image, "
                    "with a heatmap of the evidence. Runs on the laptop CPU with no internet. "
                    "Research prototype, not for clinical decisions.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", label="Lung ultrasound image", height=380, sources=["upload"])
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                heatmap = gr.Image(label="Evidence (Grad-CAM heatmap)", height=380, interactive=False)
        with gr.Row():
            scores = gr.Label(label="Class scores", num_top_classes=3)
            info = gr.Markdown()
        if examples:
            gr.Examples(examples=examples, inputs=image, label="Example images (click one)",
                        examples_per_page=len(examples), example_labels=[example_label(e) for e in examples])
        gr.Markdown(f"Model: `{Path(weights).name}` ({ckpt['model_name']}, trained on {trained_on}).")
        button.click(classify, inputs=image, outputs=[heatmap, scores, info], api_name="classify")
        image.change(classify, inputs=image, outputs=[heatmap, scores, info])
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="model.pt saved by train.py")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"{weights} not found. Unzip the models into the repository root, "
                         "or pass --weights path/to/model.pt")
    classify, ckpt = make_classifier(weights)
    demo = build_ui(classify, weights, ckpt)
    demo.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
