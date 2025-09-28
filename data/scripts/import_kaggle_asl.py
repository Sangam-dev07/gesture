import os
import sys
import json
import argparse
import tempfile
from typing import List, Tuple

import cv2

try:
    # Optional: only needed if downloading via Kaggle API
    from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
except Exception:
    KaggleApi = None  # type: ignore


def _detect_landmarks_for_image(img_bgr) -> List[Tuple[float, float, float]]:
    """Run MediaPipe Hands on a static image and return 21 landmarks.

    Returns empty list if no hand is detected.
    """
    try:
        import mediapipe as mp
    except Exception:
        print("ERROR: mediapipe not installed. Please install requirements.")
        return []

    mp_hands = mp.solutions.hands
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands:
        res = hands.process(img_rgb)
        if not res.multi_hand_landmarks:
            return []
        lm = res.multi_hand_landmarks[0]
        out: List[Tuple[float, float, float]] = []
        for p in lm.landmark:
            out.append((p.x * w, p.y * h, p.z))
        if len(out) != 21:
            return []
        return out


def _load_existing(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_json(path: str, data: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _default_label_from_dirname(name: str) -> str:
    n = name.strip().upper()
    # Common ASL alphabet datasets use directories 'A'..'Z'
    if len(n) == 1 and n.isalpha():
        return f"ASL_{n}"
    return n


def _gather_samples_from_dir(root_dir: str, max_per_label: int | None = None) -> List[dict]:
    from hand_signs.features import landmarks_to_features

    samples: List[dict] = []
    # Expect structure: root_dir/<label>/*.jpg
    for entry in os.scandir(root_dir):
        if not entry.is_dir():
            continue
        label = _default_label_from_dirname(entry.name)
        count = 0
        for sub in os.scandir(entry.path):
            if not sub.is_file():
                continue
            if not sub.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(sub.path)
            if img is None:
                continue
            lms = _detect_landmarks_for_image(img)
            if not lms:
                continue
            feats = landmarks_to_features(lms)
            if not feats:
                continue
            samples.append({"label": label, "features": feats})
            count += 1
            if max_per_label and count >= max_per_label:
                break
    return samples


def _download_kaggle_dataset(dataset: str, unzip_dir: str) -> str | None:
    """Download a Kaggle dataset to unzip_dir and return the extracted folder path.

    NOTE: Requires Kaggle API to be configured with credentials at ~/.kaggle/kaggle.json.
    """
    if KaggleApi is None:
        print("Kaggle API not available. Install 'kaggle' and configure credentials.")
        return None
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset, path=unzip_dir, unzip=True)
        return unzip_dir
    except Exception as e:
        print(f"Failed to download Kaggle dataset '{dataset}': {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Import ASL samples from Kaggle or local directory.")
    parser.add_argument("--dataset", type=str, default=None, help="Kaggle dataset slug, e.g. 'grassknoted/asl-alphabet' (requires Kaggle API)")
    parser.add_argument("--input-dir", type=str, default=None, help="Local directory with structure <root>/<label>/*.jpg")
    parser.add_argument("--zip-path", type=str, default=None, help="Path to a dataset ZIP (will be extracted)")
    parser.add_argument("--output", type=str, default=os.path.join("data", "asl_samples.json"), help="Output samples JSON path")
    parser.add_argument("--max-per-label", type=int, default=None, help="Limit samples per label during import")

    args = parser.parse_args()

    data_dir = None
    tmpdir_ctx = None

    if args.dataset:
        tmpdir_ctx = tempfile.TemporaryDirectory()
        data_dir = _download_kaggle_dataset(args.dataset, tmpdir_ctx.name)
        if not data_dir:
            print("Falling back: please provide --input-dir pointing to a local dataset directory.")

    # Local ZIP support
    if not data_dir and args.zip_path:
        import zipfile
        tmpdir_ctx = tempfile.TemporaryDirectory()
        try:
            with zipfile.ZipFile(args.zip_path, 'r') as zf:
                zf.extractall(tmpdir_ctx.name)
            data_dir = tmpdir_ctx.name
        except Exception as e:
            print(f"Failed to extract ZIP at {args.zip_path}: {e}")

    if not data_dir and args.input_dir:
        data_dir = args.input_dir

    if not data_dir:
        print("ERROR: No dataset source. Provide --dataset <owner/dataset> or --input-dir <path>.")
        sys.exit(1)

    print(f"Scanning dataset at: {data_dir}")
    new_samples = _gather_samples_from_dir(data_dir, max_per_label=args.max_per_label)
    print(f"Collected {len(new_samples)} samples from dataset")

    existing = _load_existing(args.output)
    all_samples = existing + new_samples
    _save_json(args.output, all_samples)
    print(f"Saved merged samples to {args.output}. Total samples: {len(all_samples)}")

    if tmpdir_ctx:
        tmpdir_ctx.cleanup()


if __name__ == "__main__":
    main()