import os
import shutil
import random

IMG_DIR = "dataset/images/train"
LBL_DIR = "dataset/labels/train"

VAL_IMG = "dataset/images/val"
VAL_LBL = "dataset/labels/val"

os.makedirs(VAL_IMG, exist_ok=True)
os.makedirs(VAL_LBL, exist_ok=True)

images = os.listdir(IMG_DIR)
random.shuffle(images)

split = int(0.8 * len(images))
val_images = images[split:]

for img in val_images:
    shutil.move(os.path.join(IMG_DIR, img), os.path.join(VAL_IMG, img))
    
    label = img.replace(".jpg", ".txt")
    shutil.move(os.path.join(LBL_DIR, label), os.path.join(VAL_LBL, label))

print("✅ Split done!")