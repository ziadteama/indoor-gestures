# Indoor Cycling Gesture Steering

AI-powered hand gesture recognition for steering in indoor cycling apps like MyWhoosh.

## Features

- 👉 Point right to steer right
- 👈 Point left to steer left
- Real-time hand tracking using MediaPipe
- Automatic keyboard input simulation
- Works with any cycling app that uses arrow keys

## Installation

```bash
pip install -r requirements.txt
```

> ℹ️ The first run downloads the MediaPipe hand landmark model (~7 MB). Make sure you have an internet connection once.

## Usage

1. Run the script:
```bash
python gesture_steering.py
```

2. Position yourself so the camera can see your upper body/hand
3. Wait for the "Hand Gesture Steering Active" message (model download happens here if needed)
4. Start MyWhoosh or your cycling app
5. Use pointing gestures to steer while riding
6. Press 'q' to quit

## How It Works

MediaPipe's hand landmarker predicts 21 finger joints every frame, independent of lighting. A pointing gesture is detected when the index finger extends while the others remain folded; the horizontal direction of the index finger drives the arrow key sent to the app.

## Tips

- Mount your camera at chest/shoulder height
- Make clear, decisive pointing gestures
- Keep your hand in the camera frame
- Adjust `cooldown` in the code if responses are too fast/slow
