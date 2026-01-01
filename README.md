# 🤖 Face Recognition System

A high-performance facial recognition system using OpenCV and `face_recognition`.

## 📁 Project Structure
- `auto_recognize.py`: Real-time webcam recognition script.
- `train.py`: Pre-processes images in `known_faces/` to speed up recognition.
- `known_faces/`: Subfolders named after people containing their photos.
- `face_data.pkl`: Database file storing facial signatures.

## 🚀 How to Use

### 1. Installation
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Training (Optional)
If you have photos of people you want to recognize:
1. Create a folder in `known_faces/` with the person's name (e.g., `known_faces/Ash/`).
2. Add `.jpg` or `.png` images of them into that folder.
3. Run the trainer:
   ```bash
   python train.py
   ```

### 3. Recognition
Run the main script:
```bash
python auto_recognize.py
```
- If a face is recognized, it displays a greeting.
- If a new face is detected, the console will prompt you to enter a name.
- Press **'Q'** to quit.

## 🛠️ Requirements
- Python 3.x
- Webcam
- `face-recognition` library (requires `dlib`)
- `opencv-python`
