# Smart Face Recognition Studio

Real-time face detection, analysis, and recognition desktop application built with Python, OpenCV, DeepFace, and Tkinter.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![DeepFace](https://img.shields.io/badge/DeepFace-VGG--Face-orange)

## Features

- **Live webcam** face detection & analysis
- **Video file** and **single image** analysis
- **Face recognition** against a saved database of known faces
- **Age, gender, and emotion** detection (powered by DeepFace)
- Neon dark-theme GUI with custom Canvas widgets
- Performance tuning: frame skipping, render-scale, embedding cache
- Real-time FPS bar & status indicators

## Project Structure

```
Face_Recognition/
├── main.py                 # Entry point
├── requirements.txt
├── .gitignore
├── known_faces/            # Your saved face images
├── assets/
│   └── haarcascade_frontalface_default.xml
├── gui/
│   ├── __init__.py
│   ├── theme.py            # Color palette & font constants
│   ├── widgets.py          # NeonButton, ToggleSwitch, FPSBar, etc.
│   └── app.py              # SmartFaceGUI (main window)
└── engine/
    ├── __init__.py
    ├── recognition.py      # Embedding cache & face matching
    └── analyzer.py         # Haar cascade + DeepFace analysis
```

## Installation

```bash
git clone https://github.com/<your-username>/Face_Recognition.git
cd Face_Recognition
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

1. Choose an input source (Webcam / Video / Image).
2. Toggle what to overlay (recognition name, age, gender, emotion).
3. Adjust performance sliders for your hardware.
4. Click **START**.

### Save a Known Face

1. Type the person's name.
2. Click **Choose Photo** to select a clear face image.
3. Click **Save** — the embedding will be cached on the next analysis run.

## Performance Tips

| Setting | Recommended | Effect |
|---|---|---|
| Render Scale | 55–75% | Lower = faster processing |
| Analyze every N | 4–6 | Skip frames between heavy analysis |
| Recognize every N | 8–12 | Skip frames between recognition |

## Dependencies

- Python 3.10+
- opencv-python
- numpy
- deepface
- tf-keras (TensorFlow backend for DeepFace)

## License

This project is provided for educational purposes.
