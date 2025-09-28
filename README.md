# Hand Sign to Text

Real-time hand gesture to text converter with Flask + OpenCV + MediaPipe.

## Features
- Live MJPEG stream served at `http://127.0.0.1:5000/video_feed`
- Gesture rules plus an optional A–Z classifier you can train in-app
- Optional text-to-speech (TTS)

## Local Setup (Windows)
1. Create and activate venv:
   - `python -m venv .venv`
   - `.venv\Scripts\activate`
2. Install deps:
   - `pip install -r data/requirements.txt`
3. Run:
   - `python data/app.py` or `python -m flask --app data/app run --host 127.0.0.1 --port 5000`

Open `http://127.0.0.1:5000/` to view the UI.

## Camera Troubleshooting
- Use the Camera selector (0/1/2) in the UI to switch devices.
- Ensure no other app is using the webcam.
- Good lighting and background improve MediaPipe detection.

## Publish to GitHub
This folder is ready for Git. If you don’t have GitHub CLI (`gh`) installed, you can:

1. Initialize and commit locally:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   ```
2. Create a new empty repo on GitHub (e.g., `hand_signs`).
3. Connect and push:
   ```powershell
   git remote add origin https://github.com/<your-username>/hand_signs.git
   git push -u origin main
   ```

If you use GitHub CLI and are signed in, you can do this in one step:
```powershell
gh repo create hand_signs --source . --public --remote origin --push
```