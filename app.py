"""
Norfair Re-ID tracker on video file.
Press Q to quit.
"""

import sys
import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, "./norfair")
from norfair import Detection, Tracker, draw_boxes, get_cutout
from norfair.filter import OptimizedKalmanFilterFactory


# RTSP Cameras (commented out for video testing)
# CAMERAS = {
#     "1": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/101",
#     "2": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/201",
#     "3": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/301",
#     "4": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/401",
#     "5": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/501",
#     "6": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/601",
# }

VIDEO_FILE = "test_video/test video 2.mp4"
OUTPUT_VIDEO = "Results/norfair_test2_output.mp4"

WINDOW = "Norfair Re-ID Tracker"


def get_hist(image):
    """Color histogram embedding for Re-ID."""
    hist = cv2.calcHist(
        [cv2.cvtColor(image, cv2.COLOR_BGR2Lab)],
        [0, 1],
        None,
        [128, 128],
        [0, 256, 0, 256],
    )
    return cv2.normalize(hist, hist).flatten()


def embedding_distance(matched_not_init, unmatched):
    """Re-ID distance using color histogram correlation."""
    snd_embedding = unmatched.last_detection.embedding
    if snd_embedding is None:
        for det in reversed(unmatched.past_detections):
            if det.embedding is not None:
                snd_embedding = det.embedding
                break
        else:
            return 1.0

    for det in matched_not_init.past_detections:
        if det.embedding is None:
            continue
        distance = 1 - cv2.compareHist(snd_embedding, det.embedding, cv2.HISTCMP_CORREL)
        if distance < 0.5:
            return distance
    return 1.0


def make_tracker():
    """Create a fresh Norfair tracker with Re-ID."""
    return Tracker(
        distance_function="euclidean",
        distance_threshold=100,
        hit_counter_max=15,
        initialization_delay=3,
        filter_factory=OptimizedKalmanFilterFactory(),
        past_detections_length=5,
        reid_distance_function=embedding_distance,
        reid_distance_threshold=0.5,
        reid_hit_counter_max=500,
    )


def yolo_to_norfair(results, frame):
    """Convert YOLO results to Norfair Detections with embeddings."""
    detections = []
    if results[0].boxes is None:
        return detections

    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls != 0:  # person class only
            continue
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        score = float(box.conf[0])
        points = np.array([[x1, y1], [x2, y2]])
        scores = np.array([score, score])

        det = Detection(points=points, scores=scores, label="person")

        # compute color histogram embedding for Re-ID
        cut = get_cutout(det.points, frame)
        if cut.shape[0] > 0 and cut.shape[1] > 0:
            det.embedding = get_hist(cut)
        else:
            det.embedding = None

        detections.append(det)
    return detections


def open_stream(url):
    """Open an RTSP stream with low-latency settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_hud(frame, cam_id):
    """Draw camera label and controls overlay."""
    h, w = frame.shape[:2]
    cv2.putText(frame, f"CAM {cam_id}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, "1-6: switch cam | Q: quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def main():
    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    # Open video file
    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print(f"Error: Could not open video file {VIDEO_FILE}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {VIDEO_FILE}")
    print(f"Resolution: {frame_width}x{frame_height}, FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")

    # Setup video writer for export
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_width, frame_height))
    print(f"Exporting to: {OUTPUT_VIDEO}")

    tracker = make_tracker()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    print(f"Processing video with Norfair tracker.")
    print("Keys: SPACE pause/resume, Q quit, R restart.")

    frame_count = 0
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached.")
                break

            frame_count += 1

            results = model(frame, verbose=False)
            detections = yolo_to_norfair(results, frame)
            tracked_objects = tracker.update(detections=detections)

            draw_boxes(frame, drawables=tracked_objects, color="by_id",
                       draw_ids=True, draw_labels=True)
            draw_hud(frame, f"Frame {frame_count}/{total_frames}")
            
            # Write frame to output video
            out.write(frame)
            cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):  # Space bar to pause/resume
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == ord("r"):  # R to restart video
            print("Restarting video...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0
            tracker = make_tracker()

    # Release everything
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video export completed: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
