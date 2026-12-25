"""
Huan luyen mo hinh 3 lop: deo dung / deo sai cach / khong deo khau trang.

Chay file nay TRUOC (train), sau do chay detect_mask_video_3class.py (webcam).
Dat file nay cung thu muc voi thu muc "dataset".

Ket qua tao ra (cung thu muc voi file nay):
    mask_detector_3class.h5   mo hinh da train
    class_names.json          thu tu cac lop (file webcam doc lai)
    splits.csv                danh sach anh thuoc train / val / test (dua vao bao cao)
    plot_3class.png           bieu do loss / accuracy
    confusion_matrix.png      ma tran nham lan tren tap test
"""
import os
import csv
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout,
                                     GlobalAveragePooling2D, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ====================== CAU HINH ======================
BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, "dataset")

# THU TU LOP: khong doi sau khi da train (file webcam doc thu tu nay tu class_names.json)
CLASSES = ["with_mask", "mask_weared_incorrect", "without_mask"]

IMG = 224
BS = 32
SEED = 42

EPOCHS_HEAD = 8        # giai doan 1: chi train phan dau (base dong bang)
EPOCHS_FINE = 12       # giai doan 2: fine-tune mot phan cua base
LR_HEAD = 1e-3
LR_FINE = 1e-5
FINE_TUNE_LAYERS = 30  # so lop cuoi cua MobileNetV2 duoc mo khoa o giai doan 2

MODEL_PATH = os.path.join(BASE, "mask_detector_3class.h5")
AUTOTUNE = tf.data.AUTOTUNE
tf.keras.utils.set_random_seed(SEED)


# ====================== DOC DU LIEU ======================
def collect_files():
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(DATASET, cls)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Khong tim thay thu muc: {folder}")
        n_ok = 0
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(folder, f)
            try:
                with Image.open(p) as im:
                    im.verify()          # kiem tra anh khong bi hong
            except Exception:
                print("[CANH BAO] bo qua anh loi:", p)
                continue
            paths.append(p)
            labels.append(idx)
            n_ok += 1
        print(f"[INFO] {cls}: {n_ok} anh")
    return np.array(paths), np.array(labels)


print("[INFO] dang quet dataset...")
paths, labels = collect_files()

# chia 70% train / 15% val / 15% test, giu ti le cac lop (stratify)
trainP, tmpP, trainY, tmpY = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
valP, testP, valY, testY = train_test_split(
    tmpP, tmpY, test_size=0.50, stratify=tmpY, random_state=SEED)
print(f"[INFO] train={len(trainP)}  val={len(valP)}  test={len(testP)}")

with open(os.path.join(BASE, "splits.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["path", "label", "split"])
    for split_name, P, Y in (("train", trainP, trainY),
                             ("val", valP, valY),
                             ("test", testP, testY)):
        for p, y in zip(P, Y):
            w.writerow([os.path.relpath(p, BASE), CLASSES[y], split_name])

with open(os.path.join(BASE, "class_names.json"), "w", encoding="utf-8") as f:
    json.dump(CLASSES, f)


# ====================== PIPELINE tf.data ======================
def load_image(path):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG, IMG), antialias=True)
    return tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8)


augment_layers = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.06),            # ~ +-20 do
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomContrast(0.2),
])


def augment(img, label):
    img = tf.cast(img, tf.float32)

    # gia lap anh webcam do phan giai thap: thu nho roi phong to lai
    def lowres():
        s = tf.random.uniform([], 72, IMG, dtype=tf.int32)
        small = tf.image.resize(img, tf.stack([s, s]))
        return tf.image.resize(small, (IMG, IMG))

    img = tf.cond(tf.random.uniform([]) < 0.5, lowres, lambda: img)
    img = augment_layers(img, training=True)
    img = tf.image.random_brightness(img, 30.0)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


def prep(img, label):
    return preprocess_input(tf.cast(img, tf.float32)), label


def make_ds(P, Y, training):
    ds = tf.data.Dataset.from_tensor_slices((P, Y))
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=AUTOTUNE)
    ds = ds.cache()                       # luu anh 224x224 trong RAM (~1 GB cho ca bo)
    if training:
        ds = ds.shuffle(2000, seed=SEED)
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    ds = ds.map(prep, num_parallel_calls=AUTOTUNE)
    return ds.batch(BS).prefetch(AUTOTUNE)


train_ds = make_ds(trainP, trainY, training=True)
val_ds = make_ds(valP, valY, training=False)
test_ds = make_ds(testP, testY, training=False)

# lop nao it anh hon thi duoc "trong so" lon hon
cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=trainY)
class_weight = {i: float(w) for i, w in enumerate(cw)}
print("[INFO] class weight:", {CLASSES[i]: round(w, 3) for i, w in class_weight.items()})

# ====================== MO HINH ======================
base = MobileNetV2(weights="imagenet", include_top=False,
                   input_shape=(IMG, IMG, 3))
base.trainable = False

inputs = Input(shape=(IMG, IMG, 3))
x = base(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
outputs = Dense(len(CLASSES), activation="softmax")(x)
model = Model(inputs, outputs)


def make_callbacks(patience):
    return [
        EarlyStopping(monitor="val_loss", patience=patience,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                          min_lr=1e-7),
    ]


# ---- Giai doan 1: train phan dau ----
print("[INFO] giai doan 1: train phan dau (base dong bang)...")
model.compile(optimizer=Adam(learning_rate=LR_HEAD),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
               class_weight=class_weight, callbacks=make_callbacks(3))

# ---- Giai doan 2: fine-tune cac lop cuoi cua base ----
print("[INFO] giai doan 2: fine-tune...")
base.trainable = True
for layer in base.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, BatchNormalization):
        layer.trainable = False
model.compile(optimizer=Adam(learning_rate=LR_FINE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE,
               class_weight=class_weight, callbacks=make_callbacks(4))

# ====================== DANH GIA TREN TAP TEST ======================
print("[INFO] danh gia tren tap test...")
probs = model.predict(test_ds, verbose=0)
pred = probs.argmax(axis=1)

print(classification_report(testY, pred, target_names=CLASSES, digits=4))
cm = confusion_matrix(testY, pred)
print("Ma tran nham lan (hang = that, cot = du doan):")
print(cm)


def group_of(path, label):
    """Nhom anh theo nguon / kieu deo sai de phan tich loi."""
    name = os.path.splitext(os.path.basename(path).lower())[0]
    if name.startswith("imfd_"):
        return "_".join(name.split("_")[:-1])      # vd imfd_mask_chin
    if name.startswith("cmfd_"):
        return "cmfd"
    return "goc_" + CLASSES[label]


print("\nDo chinh xac theo nhom anh (tap test):")
groups = {}
for p, y, pr in zip(testP, testY, pred):
    groups.setdefault(group_of(p, y), []).append(int(y == pr))
for g, v in sorted(groups.items()):
    print(f"  {g:32s} {sum(v):4d}/{len(v):4d} dung ({100 * sum(v) / len(v):.1f}%)")

# ====================== LUU KET QUA ======================
model.save(MODEL_PATH)
print("[INFO] da luu mo hinh:", MODEL_PATH)


def merged(key):
    return h1.history[key] + h2.history[key]


epochs_run = range(1, len(merged("loss")) + 1)
plt.style.use("ggplot")
plt.figure(figsize=(8, 5))
plt.plot(epochs_run, merged("loss"), label="train_loss")
plt.plot(epochs_run, merged("val_loss"), label="val_loss")
plt.plot(epochs_run, merged("accuracy"), label="train_acc")
plt.plot(epochs_run, merged("val_accuracy"), label="val_acc")
plt.axvline(len(h1.history["loss"]) + 0.5, color="gray", linestyle="--",
            label="bat dau fine-tune")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss / Accuracy")
plt.legend(loc="center right")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "plot_3class.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
    ax=ax, cmap="Blues", xticks_rotation=15, colorbar=False)
plt.title("Confusion matrix (tap test)")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "confusion_matrix.png"), dpi=150)
plt.close()
print("[INFO] xong. Xem plot_3class.png va confusion_matrix.png")
