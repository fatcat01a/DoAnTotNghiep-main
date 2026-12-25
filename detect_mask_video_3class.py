"""
Nhan dien khau trang qua webcam (3 lop): deo dung / deo sai cach / khong deo.
Chay SAU KHI da chay train_mask_detector_3class.py. Nhan phim q de thoat.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import time

import cv2
import h5py
import imutils
import numpy as np
from imutils.video import VideoStream
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

# ====================== CAU HINH ======================
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "mask_detector_3class.h5")
CLASSES_PATH = os.path.join(BASE, "class_names.json")
PROTOTXT = os.path.join(BASE, "face_detector", "deploy.prototxt")
WEIGHTS = os.path.join(BASE, "face_detector",
                       "res10_300x300_ssd_iter_140000.caffemodel")

FACE_CONF = 0.5      # nguong tin cay cua bo do khuon mat
FRAME_WIDTH = 640    # chieu rong khung hinh (lon hon thi do mat nho tot hon nhung cham hon)
MIN_FACE = 20        # bo qua khuon mat nho hon 20 px

# nhan hien thi + mau (BGR) cho tung lop. Dung chu khong dau vi cv2.putText khong ve duoc dau tieng Viet.
DISPLAY = {
    "with_mask": ("Mask OK", (0, 200, 0)),
    "mask_weared_incorrect": ("Mask INCORRECT", (0, 215, 255)),
    "without_mask": ("NO MASK", (0, 0, 255)),
}


def detect_and_predict(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    faceNet.setInput(blob)
    detections = faceNet.forward()

    faces, locs = [], []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < FACE_CONF:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        (startX, startY) = (max(0, startX), max(0, startY))
        (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

        # bo qua vung rong / qua nho de tranh loi cv2.resize
        if endX - startX < MIN_FACE or endY - startY < MIN_FACE:
            continue

        face = frame[startY:endY, startX:endX]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        faces.append(preprocess_input(face.astype("float32")))
        locs.append((startX, startY, endX, endY))

    preds = []
    if len(faces) > 0:
        preds = maskNet.predict(np.array(faces, dtype="float32"),
                                batch_size=32, verbose=0)
    return locs, preds


# ====================== NAP MO HINH ======================
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)

with open(PROTOTXT, "rb") as f:
    proto_bytes = f.read()
with open(WEIGHTS, "rb") as f:
    weights_bytes = f.read()
faceNet = cv2.dnn.readNetFromCaffe(proto_bytes, weights_bytes)

with h5py.File(MODEL_PATH, "r") as f:
    maskNet = load_model(f)

print("[INFO] starting video stream... (nhan q de thoat)")
vs = VideoStream(src=0).start()
time.sleep(1.0)

prev_time = time.time()
fps = 0.0

while True:
    frame = vs.read()
    if frame is None:
        print("[LOI] khong doc duoc khung hinh tu webcam")
        break
    frame = imutils.resize(frame, width=FRAME_WIDTH)

    (locs, preds) = detect_and_predict(frame, faceNet, maskNet)

    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        idx = int(np.argmax(pred))
        name = CLASSES[idx]
        text, color = DISPLAY.get(name, (name, (255, 255, 255)))
        label = "{}: {:.1f}%".format(text, float(pred[idx]) * 100)

        y = startY - 10 if startY - 10 > 15 else startY + 20
        cv2.putText(frame, label, (startX, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # FPS (lam muot de de doc)
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
    prev_time = now
    cv2.putText(frame, "FPS: {:.1f}".format(fps), (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()
vs.stop()
