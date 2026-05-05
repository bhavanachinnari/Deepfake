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
app.prepare(ctx_id=0, det_size=(640,640))

img = ins_get_image('t1')
plt.imshow(img[:,:,::-1])
plt.show()

faces = app.get(img)
faces[0]

img = ins_get_image('t1')
fig , axs = plt.subplots(1,6,figsize=(12,5))
for i, face in enumerate(faces):
    bbox = face['bbox']
    bbox = [int(b) for b in bbox]
    axs[i].imshow(img[bbox[1]:bbox[3],bbox[0]:bbox[2],::-1])
    axs[i].axis('off')
# plt.show

## Face Swapping
swapper = insightface.model_zoo.get_model('inswapper_128 .onnx',
                                download=False,
                                download_zip=False)

source_face = faces[0]
bbox = source_face['bbox']
bbox = [int(b) for b in bbox]
plt.imshow(img[bbox[1]:bbox[3],bbox[0]:bbox[2],::-1])
plt.show()
 
res = img.copy()
for face in faces :
    res = swapper.get(res, face, source_face, paste_back=True)
 
# plt.imshow(res[:,:,::-1])
plt.show()  
 
#Swap our face
rob = cv2.imread('/Users/koppulahemanth/Desktop/ram.jpeg')
plt.imshow(rob[:,:,::-1])
plt.show()
 
#Detect the face
rob_faces = app.get(rob)
rob_face = rob_faces[0]

#replace faces in friends image
res = img.copy()
for face in faces:
    res = swapper.get(res , face, rob_face, paste_back=True)
 
fig, ax = plt.subplots()
ax.imshow(res[:,:,::-1])
ax.axis('off')
plt.show()

