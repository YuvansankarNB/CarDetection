from ultralytics import YOLO
import os

def main():
    
    model_path = "runs/detect/runs/car_detector/weights/best.pt"
    model = YOLO(model_path)

    source = "data/testing_images"   

    results = model(source,save=True,     conf=0.25      )

    print("✅ Prediction completed!")
    print("📁 Results saved in: runs/detect/predict/")

if __name__ == "__main__":
    main()