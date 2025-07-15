import cv2
import time
import numpy as np
import logging
import argparse
from Utils.infer import OpenVINOYOLO
from Utils.create_roi import select_roi
from Utils.tracker import Sort  # SORT Tracker

class VehicleTimer:
    def __init__(self):
        self.active_vehicles = {}  # track_id: entry_time
        self.completed_logs = set()

    def update(self, track_id, inside_roi, bbox_bottom, roi_max_y):
        if inside_roi:
            if track_id not in self.active_vehicles:
                self.active_vehicles[track_id] = time.time()
            duration = int(time.time() - self.active_vehicles[track_id])

            if bbox_bottom >= roi_max_y and track_id not in self.completed_logs:
                logging.info(f"Track ID {track_id} touched ROI bottom. Duration: {duration}s")
                logging.info(f"Vehicle ID {track_id} waited for {duration//60:02}:{duration%60:02} (mm:ss)")
                self.completed_logs.add(track_id)
        else:
            if track_id in self.active_vehicles:
                entry_time = self.active_vehicles.pop(track_id)
                duration = int(time.time() - entry_time)
                if track_id not in self.completed_logs:
                    logging.info(f"Track ID {track_id} exited ROI. Duration: {duration}s")
                    logging.info(f"Vehicle ID {track_id} waited for {duration//60:02}:{duration%60:02} (mm:ss)")
                    self.completed_logs.add(track_id)
            duration = 0
        return duration

class VehicleTrackerApp:
    def __init__(self, model, video_path, output_path):
        self.video_path = video_path
        self.output_path = output_path
        self.detector = OpenVINOYOLO(model)
        self.tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        self.timer = VehicleTimer()
        self.cap = cv2.VideoCapture(self.video_path)

        ret, frame = self.cap.read()
        if not ret:
            raise Exception("Could not read video")

        self.roi_contour = np.array(select_roi(frame), dtype=np.int32)
        self.roi_max_y = np.max(self.roi_contour[:, 1])

        self.writer = cv2.VideoWriter(
            self.output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            25, (frame.shape[1], frame.shape[0])
        )

        logging.basicConfig(filename='tracking_log.log', level=logging.INFO, format='%(asctime)s %(message)s')
        logging.info("Tracking started")

    def run(self):
        i = 0
        fps_start = time.time()
        frame_count = 0

        while True:
            i += 1
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_count += 1

            detections = self.detector.detect(frame)

            # Filter detections inside ROI
            sort_inputs = []
            for x1, y1, x2, y2, conf, cls in detections:
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                if cv2.pointPolygonTest(self.roi_contour, (cx, cy), False) >= 0:
                    sort_inputs.append([x1, y1, x2, y2, conf, cls])

            det_array = np.array(sort_inputs) if sort_inputs else np.empty((0, 6))
            tracks = self.tracker.update(det_array)

            for track in tracks:
                x1, y1, x2, y2, track_id, cls = map(int, track)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                inside = cv2.pointPolygonTest(self.roi_contour, (cx, cy), False) >= 0

                duration = self.timer.update(track_id, inside, y2, self.roi_max_y)

                if not inside:
                    continue

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{track_id} Waiting:{duration//60:02}:{duration%60:02}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Draw ROI
            cv2.polylines(frame, [self.roi_contour], isClosed=True, color=(255, 255, 0), thickness=2)

            # FPS metrics
            elapsed_time = time.time() - fps_start
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 0), 2)

            self.writer.write(frame)
            cv2.imshow("Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        self.writer.release()
        cv2.destroyAllWindows()
        logging.info("Tracking finished")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Model/best_int8_openvino_model/best", help="Path to OpenVINO model")
    parser.add_argument("--video", type=str, default="stream/video1.mp4", help="Path to input video")
    parser.add_argument("--output", type=str, default="Results/output.mp4", help="Path to save output video")
    args = parser.parse_args()

    app = VehicleTrackerApp(args.model, args.video, args.output)
    app.run()
