"""
SF-SORT Re-ID tracker on RTSP camera streams.
Switch between 6 cameras with keys 1-6.
Press Q to quit.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from collections import deque

class Track:
    """Track class for storing individual object information"""
    
    def __init__(self, detection, track_id):
        self.track_id = track_id
        self.age = 1
        self.hit_streak = 1
        self.time_since_update = 0
        
        # Initialize Kalman filter
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        # Initialize state with detection
        self.kf.x[:4] = self.convert_bbox_to_z(detection)
        
        # Store history for trajectory
        self.history = deque(maxlen=30)
        
    def convert_bbox_to_z(self, bbox):
        """Convert bounding box to Kalman filter state format"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h
        r = w / float(h)
        return np.array([x, y, s, r]).reshape((4, 1))
    
    def convert_x_to_bbox(self, x):
        """Convert Kalman filter state to bounding box"""
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w
        if w <= 0 or h <= 0:
            return np.array([0, 0, 0, 0]).reshape((1, 4))
        x1 = x[0] - w / 2.0
        y1 = x[1] - h / 2.0
        return np.array([x1, y1, x1 + w, y1 + h]).reshape((1, 4))
    
    def update(self, detection):
        """Update track with new detection"""
        self.time_since_update = 0
        self.history.append(detection)
        self.hit_streak += 1
        self.kf.update(self.convert_bbox_to_z(detection))
    
    def predict(self):
        """Predict next state"""
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.convert_x_to_bbox(self.kf.x)
    
    def get_state(self):
        """Get current state"""
        return self.convert_x_to_bbox(self.kf.x)


class SFSORTWrapper:
    """SF-SORT wrapper class implementing spatial feature tracking"""
    
    def __init__(self, reid_weights=None, device="cpu", half=False, 
                 high_th=0.6, match_th_first=0.67, new_track_th=0.7,
                 low_th=0.1, match_th_second=0.3, marginal_timeout=10,
                 central_timeout=30, frame_width=1920, frame_height=1080,
                 horizontal_margin=100, vertical_margin=100):
        
        self.tracks = []
        self.track_id_counter = 0
        
        # Thresholds
        self.high_th = high_th
        self.match_th_first = match_th_first
        self.new_track_th = new_track_th
        self.low_th = low_th
        self.match_th_second = match_th_second
        
        # Timeouts
        self.marginal_timeout = marginal_timeout
        self.central_timeout = central_timeout
        
        # Frame dimensions
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.horizontal_margin = horizontal_margin
        self.vertical_margin = vertical_margin
        
        # Device settings (for compatibility)
        self.device = device
        self.half = half
        
        print(f"SF-SORT initialized with spatial feature tracking")
    
    def _iou_distance(self, bbox1, bbox2):
        """Calculate IoU distance between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 1.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return 1.0 - (intersection / union) if union > 0 else 1.0
    
    def _is_central_region(self, bbox):
        """Check if bounding box is in central region"""
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        central_x_min = self.horizontal_margin
        central_x_max = self.frame_width - self.horizontal_margin
        central_y_min = self.vertical_margin
        central_y_max = self.frame_height - self.vertical_margin
        
        return (central_x_min <= center_x <= central_x_max and 
                central_y_min <= center_y <= central_y_max)
    
    def _associate_detections_to_tracks(self, detections, tracks):
        """Associate detections to existing tracks using IoU"""
        if len(tracks) == 0:
            return np.empty((0, 2)), np.arange(len(detections)), np.empty((0,))
        
        iou_matrix = np.zeros((len(detections), len(tracks)))
        
        for d, det in enumerate(detections):
            for t, track in enumerate(tracks):
                iou_matrix[d, t] = self._iou_distance(det, track.get_state()[0])
        
        # Hungarian algorithm for assignment
        if min(iou_matrix.shape) > 0:
            from scipy.optimize import linear_sum_assignment
            row_indices, col_indices = linear_sum_assignment(iou_matrix)
            
            matches = []
            unmatched_detections = []
            unmatched_tracks = []
            
            for d in range(len(detections)):
                if d not in row_indices:
                    unmatched_detections.append(d)
            
            for t in range(len(tracks)):
                if t not in col_indices:
                    unmatched_tracks.append(t)
            
            for d, t in zip(row_indices, col_indices):
                if iou_matrix[d, t] < (1 - self.match_th_first):
                    matches.append((d, t))
                else:
                    unmatched_detections.append(d)
                    unmatched_tracks.append(t)
            
            return np.array(matches), np.array(unmatched_detections), np.array(unmatched_tracks)
        
        return np.empty((0, 2)), np.arange(len(detections)), np.empty((0,))
    
    def update(self, detections, frame=None):
        """Update tracker with new detections"""
        if len(detections) == 0:
            # No detections, just predict and remove old tracks
            for track in self.tracks:
                track.predict()
            
            # Remove tracks that have been missing too long
            self.tracks = [track for track in self.tracks 
                          if track.time_since_update <= self.marginal_timeout]
            
            return self._get_tracks_output()
        
        # Predict track positions
        for track in self.tracks:
            track.predict()
        
        # Convert detections to bbox format
        det_bboxes = []
        for det in detections:
            bbox = [det[0], det[1], det[2], det[3]]  # x1, y1, x2, y2
            det_bboxes.append(bbox)
        
        # Associate detections to tracks
        matches, unmatched_dets, unmatched_trks = self._associate_detections_to_tracks(
            det_bboxes, self.tracks)
        
        # Update matched tracks
        for match_idx, track_idx in matches:
            self.tracks[track_idx].update(det_bboxes[match_idx])
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            if detections[det_idx][4] >= self.new_track_th:  # confidence threshold
                self.track_id_counter += 1
                new_track = Track(det_bboxes[det_idx], self.track_id_counter)
                self.tracks.append(new_track)
        
        # Remove lost tracks
        self.tracks = [track for track in self.tracks 
                      if track.time_since_update <= self.marginal_timeout]
        
        return self._get_tracks_output()
    
    def _get_tracks_output(self):
        """Get output in format expected by the app"""
        output = []
        for track in self.tracks:
            if track.time_since_update == 0 and track.hit_streak >= 1:
                bbox = track.get_state()[0]
                # Format: [x1, y1, x2, y2, track_id]
                output.append([bbox[0], bbox[1], bbox[2], bbox[3], track.track_id])
        return np.array(output) if output else np.empty((0, 5))
    
    def plot_results(self, frame, show_trajectories=True):
        """Plot tracking results on frame"""
        for track in self.tracks:
            if track.time_since_update == 0 and track.hit_streak >= 1:
                bbox = track.get_state()[0]
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw bounding box
                color = (0, 255, 0) if self._is_central_region(bbox) else (0, 255, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw ID
                cv2.putText(frame, f"ID: {track.track_id}", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Draw trajectory if enabled
                if show_trajectories and len(track.history) > 1:
                    for i in range(1, len(track.history)):
                        prev_center = ((track.history[i-1][0] + track.history[i-1][2]) / 2,
                                     (track.history[i-1][1] + track.history[i-1][3]) / 2)
                        curr_center = ((track.history[i][0] + track.history[i][2]) / 2,
                                     (track.history[i][1] + track.history[i][3]) / 2)
                        cv2.line(frame, 
                                (int(prev_center[0]), int(prev_center[1])),
                                (int(curr_center[0]), int(curr_center[1])),
                                color, 2)


CAMERAS = {
    "1": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/101",
    "2": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/201",
    "3": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/301",
    "4": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/401",
    "5": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/501",
    "6": "rtsp://admin:Vijay%405458@airco-office.ddns.net:8554/Streaming/Channels/601",
}

VIDEO_FILE = "test_video/test video 2.mp4"
OUTPUT_VIDEO = "Results/sfsort_test2_output.mp4"

REID_WEIGHTS = Path("osnet_x0_25_msmt17.pt")
DEVICE = "0" if torch.cuda.is_available() else "cpu"
HALF = torch.cuda.is_available()

TRACKER_NAMES = ["sfsort"]
WINDOW = "SF-SORT Re-ID Tracker"


def make_tracker(name):
    """Create SF-SORT tracker."""
    return SFSORTWrapper(
        reid_weights=REID_WEIGHTS,
        device=DEVICE,
        half=HALF,
        high_th=0.6,
        match_th_first=0.67,
        new_track_th=0.7,
        low_th=0.1,
        match_th_second=0.3,
        marginal_timeout=10,
        central_timeout=30,
        frame_width=1920,
        frame_height=1080,
        horizontal_margin=100,
        vertical_margin=100
    )


def open_stream(url):
    """Open an RTSP stream with low-latency settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_hud(frame, cam_id, tracker_name):
    """Draw camera label, tracker name, and controls overlay."""
    h, w = frame.shape[:2]
    
    # Draw semi-transparent background for text
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h-40), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Camera info
    cv2.putText(frame, f"CAM {cam_id}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    # Tracker info - SF-SORT color
    color = (255, 255, 100)  # Yellow for SF-SORT
    cv2.putText(frame, tracker_name.upper(), (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # Controls
    cv2.putText(frame, "1-6: cam | Q: quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # FPS counter
    if hasattr(draw_hud, 'last_time'):
        import time
        current_time = time.time()
        fps = 1.0 / (current_time - draw_hud.last_time) if current_time != draw_hud.last_time else 0
        draw_hud.last_time = current_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 100, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    else:
        import time
        draw_hud.last_time = time.time()
    
    return frame


def main():
    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    tracker_name = "sfsort"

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

    print(f"Initializing SF-SORT tracker...")
    print("SF-SORT: Spatial feature tracking with Kalman filter")
    tracker = make_tracker(tracker_name)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    print(f"Processing video with SF-SORT.")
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

            # Detect persons (class 0) every few frames for performance
            if frame_count % 2 == 0:  # Process every 2nd frame
                results = model(frame, verbose=False, classes=[0])
                
                # Build (N, 6) array: x1, y1, x2, y2, conf, cls
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    dets = torch.cat([boxes.xyxy, boxes.conf.unsqueeze(1), boxes.cls.unsqueeze(1)], dim=1)
                    dets = dets.cpu().numpy()
                else:
                    dets = np.empty((0, 6), dtype=np.float32)
                
                # Update SF-SORT tracker
                tracks = tracker.update(dets, frame)
                
                # Draw tracked boxes with trajectories
                tracker.plot_results(frame, show_trajectories=True)

            draw_hud(frame, f"Frame {frame_count}/{total_frames}", tracker_name)
            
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
            tracker = make_tracker(tracker_name)

    # Release everything
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video export completed: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
