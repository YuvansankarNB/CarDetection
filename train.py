from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    # Train the model
    model.train(
        data="dataset/data.yaml",   
        epochs=10,                
        imgsz=640,
        batch=16,
        name="car_detector",
        project="runs",
        device="cpu" 
    )

if __name__ == "__main__":
    main()