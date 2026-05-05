import numpy as np
import os
import glob
import cv2
import matplotlib.pyplot as plt

import insightface
from insightface.app import FaceAnalysis
from insightface.data import get_image as ins_get_image

## Detect Faces
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))

## Face Swapping
swapper = insightface.model_zoo.get_model('inswapper_128 .onnx',
                                download=False,
                                download_zip=False)

# Load the first image
img1 = cv2.imread('/Users/koppulahemanth/Desktop/Deepfake/anushka.jpeg')

# Detect faces in the first image
faces1 = app.get(img1)
if not faces1:
    print("No face detected in the first image.")
    exit()

# Load the second image
img2 = cv2.imread('/Users/koppulahemanth/Desktop/Deepfake/shilpa.jpeg')

# Detect faces in the second image
faces2 = app.get(img2)
if not faces2:
    print("No face detected in the second image.")
    exit()

# Display images before swapping
fig, axs = plt.subplots(len(faces1), 4, figsize=(10, 5 * len(faces1)))

for i, (face1, face2) in enumerate(zip(faces1, faces2)):
    # Display images before swapping
    axs[i, 0].imshow(img1[:, :, ::-1])
    axs[i, 0].set_title('Image 1 Before Swapping')
    axs[i, 0].axis('off')
    axs[i, 1].imshow(img2[:, :, ::-1])
    axs[i, 1].set_title('Image 2 Before Swapping')
    axs[i, 1].axis('off')

    # Perform face swapping
    img1_swapped = swapper.get(img1, face1, face2, paste_back=True)
    img2_swapped = swapper.get(img2, face2, face1, paste_back=True)

    # Display images after swapping
    axs[i, 2].imshow(img1_swapped[:, :, ::-1])
    axs[i, 2].set_title('Image 1 After Swapping')
    axs[i, 2].axis('off')
    axs[i, 3].imshow(img2_swapped[:, :, ::-1])
    axs[i, 3].set_title('Image 2 After Swapping')
    axs[i, 3].axis('off')

plt.tight_layout()
plt.show()
