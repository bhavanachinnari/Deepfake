import os
import subprocess
import requests

# Clone roop repo and install dependencies
subprocess.run(["git", "clone", "https://github.com/s0md3v/roop.git"])
os.chdir("roop")
subprocess.run(["pip", "install", "-r", "requirements.txt"])

# Download model using requests
model_url = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
model_path = "/Users/koppulahemanth/Desktop/Deepfake/inswapper_128 .onnx"
response = requests.get(model_url)
if response.status_code == 200:
    with open(model_path, 'wb') as f:
        f.write(response.content)
else:
    print("Failed to download the model.")

# Install GPU support
# subprocess.run(["pip", "uninstall", "onnxruntime", "onnxruntime-gpu", "-y"])
subprocess.run(["pip", "install", "torch", "torchvision", "torchaudio", "--force-reinstall", "--index-url", "https://download.pytorch.org/whl/cu118"])
subprocess.run(["pip", "install", "onnxruntime-gpu"])

# Run Deepfake
# subprocess.run(["python", "run.py", "--target", "/Users/koppulahemanth/Desktop/Deepfake/deepika.mp4", "--source", "/Users/koppulahemanth/Desktop/Deepfake/samantha.jpeg", "-o", "/content/swappedvideo.mp4", "--execution-provider", "cuda", "--frame-processor", "face_swapper", "face_enhancer"])

command = [
    "python", "run.py",
    "--target", "/Users/koppulahemanth/Desktop/Deepfake/Video/Input/Dhoni.mp4",
    "--source", "/Users/koppulahemanth/Desktop/Deepfake/Video/Input/Yuvraj.jpeg",
    "-o", "/Users/koppulahemanth/Desktop/Deepfake/Video/output/Dhoni(Swapped).mp4",
    "--execution-provider", "cpu",  # Use 'cpu' instead of 'cuda'
    "--frame-processor", "face_swapper", "face_enhancer"
]

subprocess.run(command)