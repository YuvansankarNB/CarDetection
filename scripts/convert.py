import os
import pandas as pd
import cv2

CSV_FILE = "data/train_solution_bounding_boxes.csv"
IMAGE_DIR = "data/training_images"

LABEL_DIR = "dataset/labels/train"
IMG_OUT_DIR = "dataset/images/train"

os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(IMG_OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_FILE)

print("Columns in CSV:", df.columns)  # Debug

for _, row in df.iterrows():
    img_name = row['image']
    xmin, ymin = row['xmin'], row['ymin']
    xmax, ymax = row['xmax'], row['ymax']

    img_path = os.path.join(IMAGE_DIR, img_name)

    if not os.path.exists(img_path):
        print(f"Missing image: {img_name}")
        continue

    img = cv2.imread(img_path)
    h, w, _ = img.shape

    # Convert to YOLO format
    x_center = ((xmin + xmax) / 2) / w
    y_center = ((ymin + ymax) / 2) / h
    width = (xmax - xmin) / w
    height = (ymax - ymin) / h

    class_id = 0  # only one class: car

    label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt"))

    with open(label_path, "a") as f:
        f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

    # Copy image
    out_img_path = os.path.join(IMG_OUT_DIR, img_name)
    cv2.imwrite(out_img_path, img)

print("✅ Conversion completed successfully!")