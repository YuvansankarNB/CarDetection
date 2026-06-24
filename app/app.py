from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2

app = Flask(__name__)

MODEL_PATH = "runs/detect/runs/car_detector/weights/best.pt"
model = YOLO(MODEL_PATH)

UPLOAD_FOLDER = "app/static/uploads"
RESULT_FOLDER = "app/static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():
    input_image = None
    output_image = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            input_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(input_path)

            results = model(input_path)

            for r in results:
                output_img = r.plot()
                output_path = os.path.join(RESULT_FOLDER, file.filename)
                cv2.imwrite(output_path, output_img)

            # ✅ FIXED PATHS
            input_image = "uploads/" + file.filename
            output_image = "results/" + file.filename

    return render_template("index.html",
                           input_image=input_image,
                           output_image=output_image)


if __name__ == "__main__":
    app.run(debug=True)