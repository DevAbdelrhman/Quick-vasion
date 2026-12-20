import os
import sys
import cv2
import torch
import numpy as np
import tempfile
import subprocess
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "Projects/sam2"))
sys.path.insert(0, str(Path.home() / "Projects/GroundingDINO"))

def choose_file():
    result = subprocess.run(
        ["osascript", "-e",
         'POSIX path of (choose file with prompt "Choose an image or video")'],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    return Path(result.stdout.strip())


def get_prompt():
    result = subprocess.run(
        ["osascript", "-e",
         'text returned of (display dialog "Enter objects to detect, separated by dots" default answer "person . car . vehicle . object .")'],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def prepare_image(path):
    from groundingdino.util.inference import load_image

    if path.suffix.lower() == ".heic":
        converted = path.with_name(path.stem + "_converted.jpg")
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(path), "--out", str(converted)],
            check=True
        )
        path = converted

    return load_image(str(path))

def resize_frame(frame, max_side=1280):
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        frame = cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )
    return frame

def main():
    torch.set_num_threads(4)
    device = "cpu"

    path = choose_file()
    if not path:
        print("No file selected.")
        return

    prompt = get_prompt()
    if not prompt:
        print("No detection prompt entered.")
        return

    from groundingdino.util.inference import load_model, predict, load_image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    gd_config = Path.home() / "Projects/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    gd_weights = Path.home() / "Projects/GroundingDINO/checkpoints/groundingdino_swint_ogc.pth"
    sam_weights = Path.home() / "Projects/sam2/checkpoints/sam2.1_hiera_base_plus.pt"

    for p in [gd_config, gd_weights, sam_weights]:
        if not p.exists():
            raise FileNotFoundError(f"Missing model file: {p}")

    print("\nLoading GroundingDINO...")
    gd = load_model(str(gd_config), str(gd_weights), device=device)

    print("Loading SAM2...")
    sam = build_sam2(
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        str(sam_weights),
        device=device
    )
    predictor = SAM2ImagePredictor(sam)

    def process_frame(frame):
        frame = resize_frame(frame)

        with tempfile.NamedTemporaryFile(suffix=".jpg") as temp:
            cv2.imwrite(temp.name, frame)
            image_source, image = load_image(temp.name)

        boxes, logits, phrases = predict(
            model=gd,
            image=image,
            caption=prompt,
            box_threshold=0.35,
            text_threshold=0.25,
            device=device
        )

        h, w = image_source.shape[:2]
        predictor.set_image(image_source.copy())
        output = cv2.cvtColor(image_source.copy(), cv2.COLOR_RGB2BGR)

        for i, box in enumerate(boxes):
            cx, cy, bw, bh = box.cpu().numpy()

            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w - 1, int((cx + bw / 2) * w))
            y2 = min(h - 1, int((cy + bh / 2) * h))

            if x2 <= x1 or y2 <= y1:
                continue

            masks, scores, _ = predictor.predict(
                box=np.array([x1, y1, x2, y2]),
                multimask_output=False
            )

            mask = masks[0].astype(bool)
            output[mask] = (
                0.5 * output[mask] +
                0.5 * np.array([0, 255, 0])
            ).astype(np.uint8)

            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{phrases[i]} {float(scores[0]):.2f}"
            cv2.putText(
                output, label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

        return output, len(boxes), phrases

    is_video = path.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]

    if not is_video:
        image_source, _ = prepare_image(path)
        frame = cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR)
        result, count, labels = process_frame(frame)

        output_path = path.with_name(path.stem + "_scar_result.jpg")
        cv2.imwrite(str(output_path), result)

        print("\nDetected:", count)
        print("Labels:", labels)
        print("Saved:", output_path)
        subprocess.run(["open", str(output_path)])
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = path.with_name(path.stem + "_scar_result.mp4")
    writer = None
    frame_number = 0

    print(f"\nProcessing video: {path.name}")
    print(f"Frames: {total} | FPS: {fps:.2f}")
    print("CPU processing may take time.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result, count, labels = process_frame(frame)

        if writer is None:
            h, w = result.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h)
            )

        writer.write(result)
        frame_number += 1

        if frame_number % 10 == 0:
            print(
                f"Processed {frame_number}/{total} "
                f"| Last detections: {count}",
                flush=True
            )

    cap.release()
    if writer:
        writer.release()

    print("\nVIDEO TEST FINISHED")
    print("Saved:", output_path)
    subprocess.run(["open", str(output_path)])

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR:", type(error).__name__, str(error))
        raise
