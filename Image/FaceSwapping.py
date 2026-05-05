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
img1 = cv2.imread('/Users/koppulahemanth/Desktop/Deepfake/Image/Input/anushka.jpeg')


# Detect faces in the first image
print("")
print("Detect faces in the first image : ")
faces1 = app.get(img1)
if not faces1:
    print("No face detected in the first image.")
    exit()


# Load the second image
img2 = cv2.imread('/Users/koppulahemanth/Desktop/Deepfake/Image/Input/shilpa.jpeg')

# Detect faces in the second image
print("")
print("Detect faces in the Second image : ")
faces2 = app.get(img2)
print(faces2)
if not faces2:
    print("No face detected in the second image.")
    exit()


# Display images before swapping
fig, axs = plt.subplots(1, 2, figsize=(10, 10))
axs[0].imshow(img1[:, :, ::-1])
axs[0].set_title('Image 1 Before Swapping')
axs[0].axis('off')
axs[1].imshow(img2[:, :, ::-1])
axs[1].set_title('Image 2 Before Swapping')
axs[1].axis('off')
plt.show()


# Perform face swapping
print("Perform face swapping for 1st image :")
img1_swapped = swapper.get(img1, faces1[0], faces2[0], paste_back=True)

print("Perform face swapping for 2nd image :")
img2_swapped = swapper.get(img2, faces2[0], faces1[0], paste_back=True)

# Display images after swapping
fig, axs = plt.subplots(2, 2, figsize=(10, 10))
axs[0, 0].imshow(img1[:, :, ::-1])
axs[0, 0].set_title('Image 1 Before Swapping')
axs[0, 0].axis('off')
axs[1, 0].imshow(img2[:, :, ::-1])
axs[1, 0].set_title('Image 2 Before Swapping')
axs[1, 0].axis('off')

axs[0, 1].imshow(img1_swapped[:, :, ::-1])
axs[0, 1].set_title('Image 1 After Swapping')
axs[0, 1].axis('off')
axs[1, 1].imshow(img2_swapped[:, :, ::-1])
axs[1, 1].set_title('Image 2 After Swapping')
axs[1, 1].axis('off')
plt.show()
