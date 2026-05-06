# Deepfake Face Swapping System 🎭

A deepfake face swapping system for both **images and videos** using InsightFace and the Roop framework. Supports realistic identity transfer via robust face detection and embedding-based swapping with face enhancement post-processing.

---

## Features

- **Image Face Swapping** — Swap faces between two images with high realism using InsightFace + inswapper
- **Video Face Swapping** — Automated frame-level face replacement across entire video files
- **Face Enhancement** — Post-processing pipeline to improve output quality after swapping
- **CPU & GPU Support** — Runs on both CPU and CUDA GPU via ONNX Runtime

---

## Tech Stack

| Component | Technology |
|---|---|
| Face Detection & Analysis | InsightFace (`buffalo_l` model) |
| Face Swapping Model | inswapper_128.onnx |
| Video Pipeline | Roop Framework |
| Inference Runtime | ONNX Runtime (CPU / CUDA GPU) |
| Image Processing | OpenCV, Matplotlib |
| Language | Python |

---

## Project Structure

```
Deepfake/
├── Image/
│   ├── Input/          # Source images for swapping
│   ├── Output/         # Swapped image results
│   └── image_swap.py   # Image face swapping script
├── Video/
│   ├── Input/          # Source video and reference image
│   ├── Output/         # Swapped video results
│   └── video_swap.py   # Video face swapping script
└── inswapper_128.onnx  # Face swapping model (download separately)
```

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### Install Dependencies

```bash
pip install insightface opencv-python matplotlib numpy onnxruntime
```

For GPU support:
```bash
pip install onnxruntime-gpu
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Download the Model

Download `inswapper_128.onnx` from:
```
https://huggingface.co/ezioruan/inswapper_128.onnx
```
Place it in the root project directory.

---

## Usage

### Image Face Swapping

```bash
python Image/image_swap.py
```

Update the image paths in the script:
```python
img1 = cv2.imread('path/to/source_face.jpg')
img2 = cv2.imread('path/to/target_face.jpg')
```

The script will display before/after comparisons and save the swapped output.

### Video Face Swapping

```bash
python Video/video_swap.py
```

Update the paths in the script:
```python
--target  "path/to/target_video.mp4"
--source  "path/to/source_face.jpg"
-o        "path/to/output_video.mp4"
```

For GPU acceleration, change `--execution-provider cpu` to `cuda`.

---

## How It Works

### Image Pipeline
1. Load both source and target images
2. Detect faces using InsightFace (`buffalo_l` model) at 640×640 resolution
3. Extract face embeddings from both images
4. Perform embedding-based face swap using `inswapper_128.onnx`
5. Paste swapped face back onto original image

### Video Pipeline
1. Clone and set up the Roop framework
2. Download `inswapper_128.onnx` model
3. Process video frame-by-frame with face detection + swapping
4. Apply face enhancement post-processing on each frame
5. Reconstruct output video from processed frames

---

## Notes

- The `inswapper_128.onnx` model file is not included in this repo due to size — download it separately from the link above
- Hardcoded file paths in scripts should be updated to match your local setup
- This project is intended for **educational and research purposes only**

---

## Dependencies

```
insightface
opencv-python
matplotlib
numpy
onnxruntime / onnxruntime-gpu
torch
torchvision
requests
```
