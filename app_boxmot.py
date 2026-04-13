"""
BoxMOT Re-ID tracker on video file.
Switch tracker with T (cycles: botsort → deepocsort → strongsort).
Press Q to quit.
"""

from pathlib import Path
import time
import argparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import sys
import os
# Add user site-packages to path
user_site = os.path.expanduser("~\\AppData\\Local\\Packages\\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\\LocalCache\\local-packages\\Python311\\site-packages")
if user_site not in sys.path:
    sys.path.insert(0, user_site)

from boxmot.trackers.botsort.botsort import BotSort
from boxmot.trackers.deepocsort.deepocsort import DeepOcSort
from boxmot.trackers.strongsort.strongsort import StrongSort


# RTSP Cameras
CAMERAS = {
    "1": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/101",
    "2": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/201",
    "3": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/301",
    "4": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/401",
    "5": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/501",
    "6": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/601",
}

REID_WEIGHTS = Path("osnet_x0_25_msmt17.pt")
DEVICE = "0" if torch.cuda.is_available() else "cpu"
HALF = torch.cuda.is_available()

TRACKER_NAMES = ["botsort", "deepocsort", "strongsort"]
WINDOW = "BoxMOT Re-ID Tracker"


def make_tracker(name):
    """Create a tracker by name with Re-ID enabled."""
    if name == "botsort":
        return BotSort(reid_weights=REID_WEIGHTS, device=DEVICE, half=HALF, with_reid=True)
    elif name == "deepocsort":
        return DeepOcSort(reid_weights=REID_WEIGHTS, device=DEVICE, half=HALF)
    elif name == "strongsort":
        return StrongSort(reid_weights=REID_WEIGHTS, device=DEVICE, half=HALF)
    raise ValueError(f"Unknown tracker: {name}")


def open_stream(url):
    """Open an RTSP stream with low-latency settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_hud(frame, cam_id, tracker_name):
    """Draw camera label, tracker name, and controls overlay."""
    h, w = frame.shape[:2]
    cv2.putText(frame, f"CAM {cam_id}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, tracker_name.upper(), (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(frame, "1-6: cam | T: tracker | Q: quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def main():
    parser = argparse.ArgumentParser(description='BoxMOT Re-ID tracker')
    parser.add_argument('--video', type=str, help='Video file path')
    parser.add_argument('--live', action='store_true', help='Use live RTSP stream')
    parser.add_argument('--output', type=str, default='boxmot_output.mp4', help='Output video file')
    args = parser.parse_args()

    print("Loading YOLOv26s model...")
    model = YOLO("ultimate/yolo26s.pt")

    tracker_idx = 0
    tracker_name = TRACKER_NAMES[tracker_idx]
    current_cam = "1"

    # Open video source
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Error: Could not open video file {args.video}")
            return
        print(f"Video file opened: {args.video}")
        is_live = False
    else:
        # Default to live stream
        rtsp_url = CAMERAS[current_cam]
        cap = open_stream(rtsp_url)
        if not cap.isOpened():
            print(f"Error: Could not open camera {current_cam}")
            return
        print(f"Camera {current_cam} opened successfully")
        is_live = True

    print(f"Initializing {tracker_name} tracker (Re-ID weights will auto-download)...")
    tracker = make_tracker(tracker_name)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    # Setup video writer for video files
    video_writer = None
    if not is_live:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))
        print(f"Exporting to: {args.output}")
        print(f"Processing video file with {tracker_name}.")
    else:
        print(f"Processing live feed with {tracker_name}.")
        print("Keys: 1-6 switch camera, T cycles tracker, Q quits.")

    frame_count = 0
    fps_counter = []
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            if not is_live:
                print("End of video reached.")
                break
            else:
                print("[WARN] Failed to read frame, retrying...")
                time.sleep(0.1)
                continue

        frame_count += 1

        # Calculate FPS
        if frame_count % 10 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            fps_counter.append(fps)

        # detect persons (class 0)
        results = model(frame, verbose=False, classes=[0])

        # build (N, 6) array: x1, y1, x2, y2, conf, cls
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            dets = torch.cat([boxes.xyxy, boxes.conf.unsqueeze(1), boxes.cls.unsqueeze(1)], dim=1)
            dets = dets.cpu().numpy()
        else:
            dets = np.empty((0, 6), dtype=np.float32)

        # update tracker
        tracks = tracker.update(dets, frame)

        # draw tracked boxes with trajectories
        tracker.plot_results(frame, show_trajectories=True)

        # Calculate current FPS
        if fps_counter:
            current_fps = fps_counter[-1]
        else:
            current_fps = 0

        draw_hud(frame, f"CAM {current_cam} | FPS: {current_fps:.1f}", tracker_name)
        
        # Write frame to video file
        if video_writer is not None:
            video_writer.write(frame)
        
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("t"):
            tracker_idx = (tracker_idx + 1) % len(TRACKER_NAMES)
            tracker_name = TRACKER_NAMES[tracker_idx]
            print(f"Switching to {tracker_name}...")
            tracker = make_tracker(tracker_name)
        elif key in [ord(str(i)) for i in range(1, 7)]:
            # Switch camera
            new_cam = chr(key)
            if new_cam != current_cam:
                print(f"Switching to camera {new_cam}...")
                cap.release()
                current_cam = new_cam
                rtsp_url = CAMERAS[current_cam]
                cap = open_stream(rtsp_url)
                if not cap.isOpened():
                    print(f"Error: Could not open camera {current_cam}")
                    break
                print(f"Camera {current_cam} opened successfully")

    # Release everything
    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"Video export completed: {args.output}")
    cv2.destroyAllWindows()
    if is_live:
        print("Live tracking stopped.")
    else:
        print("Video processing completed.")


if __name__ == "__main__":
    main()
