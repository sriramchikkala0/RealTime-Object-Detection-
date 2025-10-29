"""
========================================================
🎯 Project: Real-Time Object Detection using YOLOv8 and OpenCV
👨‍💻 Author : Chikkala Sri Ram Krishna Sai Narasimha
📅 Description : Detects multiple objects in real-time from a webcam feed.
💾 Bonus : Saves the detection video as 'output.avi'
========================================================
"""

# Import required libraries
from ultralytics import YOLO
import cv2

def main():
    # Load the pre-trained YOLOv8 Nano model (smallest & fastest)
    print("[INFO] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    # Start webcam
    print("[INFO] Starting webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access the camera.")
        return

    # Get video dimensions for saving output
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    out = cv2.VideoWriter(
        "output.avi",
        cv2.VideoWriter_fourcc(*"XVID"),
        20.0,
        (frame_width, frame_height)
    )

    print("[INFO] Press 'q' to quit the detection window.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to capture frame.")
            break

        # Perform object detection
        results = model(frame)

        # Annotate detected objects on frame
        annotated_frame = results[0].plot()

        # Show output in a window
        cv2.imshow("Real-Time Object Detection", annotated_frame)

        # Save video frame
        out.write(annotated_frame)

        # Exit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quitting...")
            break

    # Release all resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("[INFO] Detection ended. Video saved as 'output.avi'")

if __name__ == "__main__":
    main()