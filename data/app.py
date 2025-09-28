import threading
import time
import os
import json
from typing import Optional, List, Dict

import cv2
from flask import Flask, Response, render_template, jsonify, request

from hand_signs.camera import open_camera, read_frame
from hand_signs.hand_detector import HandDetector
from hand_signs.gesture_recognizer import GestureRecognizer
from hand_signs.features import landmarks_to_features
from hand_signs.classifier import ASLClassifier

try:
    import pyttsx3
except Exception:  # pragma: no cover
    pyttsx3 = None


app = Flask(__name__)

# Global state
cap = None
detector = HandDetector(min_detection_confidence=0.6, min_tracking_confidence=0.6)
recognizer = GestureRecognizer()
recognized_text: Optional[str] = None
last_spoken_text: Optional[str] = None
tts_enabled = False
tts_lock = threading.Lock()
_tts_engine = None
classifier = ASLClassifier()
latest_hands: List[Dict] = []
SAMPLES_PATH = os.path.join("data", "asl_samples.json")
os.makedirs("data", exist_ok=True)


def init_tts():
    global _tts_engine
    if pyttsx3 is None:
        return None
    if _tts_engine is None:
        _tts_engine = pyttsx3.init()
        _tts_engine.setProperty("rate", 170)
    return _tts_engine


def speak_text(text: str):
    if not tts_enabled or pyttsx3 is None:
        return
    engine = init_tts()
    if engine is None:
        return
    # Speak in a separate thread to avoid blocking video
    def _run():
        with tts_lock:
            engine.say(text)
            engine.runAndWait()

    threading.Thread(target=_run, daemon=True).start()


def ensure_camera(index: int = 0):
    """Ensure the global camera is opened, optionally switching index."""
    global cap
    try:
        # If switching, or cap is not opened, (re)open
        if cap is None or not getattr(cap, "isOpened", lambda: False)():
            cap = open_camera(index)
        # If still not opened, try a couple of common indices
        if not cap or not cap.isOpened():
            for fallback in (0, 1):
                cap = open_camera(fallback)
                if cap and cap.isOpened():
                    break
    except Exception:
        cap = None
    return cap


def generate_frames():
    global recognized_text, last_spoken_text, latest_hands
    while True:
        # Lazily initialize camera if needed
        if cap is None or not getattr(cap, "isOpened", lambda: False)():
            ensure_camera(0)
        ok, frame = read_frame(cap)
        if not ok:
            time.sleep(0.01)
            continue

        # Detect and annotate
        annotated, hands = detector.process(frame)
        latest_hands = hands
        text = recognizer.recognize(hands)
        # If heuristics didn't match, try ML classifier for full A–Z
        if not text and hands:
            feats = landmarks_to_features(hands[0]["landmarks"])
            pred = classifier.predict(feats)
            if pred:
                text = pred
        if text:
            recognized_text = text
            cv2.putText(
                annotated,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            # Speak only when the text changes
            if tts_enabled and text != last_spoken_text:
                last_spoken_text = text
                speak_text(text)
        else:
            cv2.putText(
                annotated,
                "",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # Encode frame as JPEG
        ret, buffer = cv2.imencode(".jpg", annotated)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    # Allow selecting camera via query param
    try:
        cam_idx = int(request.args.get("camera", "0"))
    except Exception:
        cam_idx = 0
    ensure_camera(cam_idx)
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/status")
def status():
    return jsonify({"recognized": recognized_text or ""})


@app.route("/toggle_tts", methods=["POST"])
def toggle_tts():
    global tts_enabled
    body = request.get_json(silent=True) or {}
    desired = body.get("enabled")
    if isinstance(desired, bool):
        tts_enabled = desired
    else:
        tts_enabled = not tts_enabled
    return jsonify({"tts_enabled": tts_enabled})


def _load_samples():
    if not os.path.exists(SAMPLES_PATH):
        return []
    try:
        with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_samples(samples):
    with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(samples, f)


@app.route("/label", methods=["POST"])
def label_sample():
    body = request.get_json(silent=True) or {}
    label = str(body.get("label", "")).strip().upper()
    if not label or not latest_hands:
        return jsonify({"ok": False, "message": "No hand or label"}), 400
    feats = landmarks_to_features(latest_hands[0]["landmarks"])
    if not feats:
        return jsonify({"ok": False, "message": "Invalid landmarks"}), 400
    samples = _load_samples()
    samples.append({"label": label, "features": feats})
    _save_samples(samples)
    count = sum(1 for s in samples if s["label"] == label)
    return jsonify({"ok": True, "label": label, "count": count, "total": len(samples)})


@app.route("/train", methods=["POST"])
def train_model():
    samples = _load_samples()
    if not samples:
        return jsonify({"ok": False, "message": "No samples"}), 400
    X = [s["features"] for s in samples]
    y = [s["label"] for s in samples]
    try:
        classifier.fit(X, y)
        return jsonify({"ok": True, "labels": sorted(set(y))})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 500


@app.route("/import_samples", methods=["POST"])
def import_samples():
    """Import dataset samples from an uploaded JSON file.

    Expected JSON format: a list of objects {"label": "A", "features": [..]}.
    """
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "No file provided"}), 400
    file = request.files["file"]
    try:
        raw = file.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, list):
            return jsonify({"ok": False, "message": "Invalid JSON: expected list"}), 400
        existing = _load_samples()
        added = 0
        for item in data:
            label = str(item.get("label", "")).strip().upper()
            feats = item.get("features")
            if not label or not isinstance(feats, list) or len(feats) == 0:
                continue
            existing.append({"label": label, "features": feats})
            added += 1
        _save_samples(existing)
        return jsonify({"ok": True, "added": added, "total": len(existing), "labels": sorted({s["label"] for s in existing})})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 400


@app.route("/download_samples", methods=["GET"])
def download_samples():
    samples = _load_samples()
    return jsonify({"samples": samples, "count": len(samples)})


@app.route("/set_camera", methods=["POST"])
def set_camera():
    """Switch the active camera index."""
    body = request.get_json(silent=True) or {}
    try:
        index = int(body.get("index", 0))
    except Exception:
        index = 0
    # Release current camera if present
    global cap
    try:
        if cap and getattr(cap, "isOpened", lambda: False)():
            cap.release()
    except Exception:
        pass
    ensure_camera(index)
    ok = bool(cap) and getattr(cap, "isOpened", lambda: False)()
    return jsonify({"ok": ok, "index": index})


def main(camera_index: int = 0):
    global cap
    # Try to open the camera, but don't prevent server start if it fails
    cap = open_camera(camera_index)
    if not cap or not cap.isOpened():
        # Leave cap as None; the generator and before_first_request will try lazily
        cap = None
        print("[warn] Camera not available at index", camera_index,
              "— server will still start. Use the UI to switch camera.")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


if __name__ == "__main__":
    main(0)