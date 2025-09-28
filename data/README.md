Hand Sign to Text (Real-Time)

Overview
- Captures video from your laptop camera with OpenCV
- Detects and tracks hand landmarks using MediaPipe Hands
- Recognizes simple gestures (✌️, 👍, 👊, open palm) and maps to text
- Displays recognized text live on the video and prints to console
- Optional text-to-speech to speak recognized text
- Modular code so you can add new gestures easily

Setup (Windows)
- Ensure Python 3.9+ is installed and available as `python`.
- Create and activate a virtual environment:
  - `python -m venv .venv`
  - `.venv\Scripts\activate`
- Install dependencies:
  - `pip install -r requirements.txt`

Run
- Start the app:
  - `python app.py --tts`  # enables text-to-speech
  - `python app.py`        # without text-to-speech
- Controls:
  - Press `q` to quit
  - Press `t` to toggle TTS on/off

Preview
- Open `http://127.0.0.1:5000/` in your browser to view the web UI.
- You can also start the server via Flask CLI: `python -m flask --app app run --host 127.0.0.1 --port 5000`.

Add New Gestures
- Edit `hand_signs/gesture_recognizer.py`.
- In `GestureRecognizer.recognize`, add a rule based on landmark positions or `fingers_up` pattern.
- Return a string that represents the recognized gesture (e.g., "ASL A").

Troubleshooting
- If the camera doesn't open, try a different index: `python app.py --camera 1`.
- If recognition is unstable, increase `--min_detection_conf` or `--min_tracking_conf`.
- MediaPipe runs best with good lighting and a clear background.

Starter Snippet
```python
import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Failed to read frame")
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    placeholder = ""
    if results.multi_hand_landmarks:
        # TODO: plug gesture recognizer here and set placeholder text
        placeholder = "Gesture detected (placeholder)"
        print(placeholder)
        cv2.putText(frame, placeholder, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2, cv2.LINE_AA)
        for lm in results.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, lm, mp.solutions.hands.HAND_CONNECTIONS
            )
    cv2.imshow("Hand Sign to Text", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```