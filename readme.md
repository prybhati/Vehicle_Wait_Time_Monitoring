# Vehicle Wait-Time Tracker

This application tracks vehicles inside a user-defined Region of Interest (ROI) on a video and logs the time each vehicle spends inside the ROI.

---

## 🚀 Features

- User-selectable ROI (via mouse clicks)
- SORT-based multi-object tracking
- Wait time overlay for each vehicle
- Logging when vehicle exits ROI or touches bottom edge
- FPS overlay for performance
- Docker support for easy deployment
- OpenVINO YOLO inference for optimized speed

---

## 📁 Directory Structure

```
project/
├── Utils/
│   ├── infer.py
│   ├── tracker.py
│   └── create_roi.py
├── main.py
├── Dockerfile
├── requirements.txt
├── tracking_log.log
├── stream/
│   └── video1.mp4
├── Results/
│   └── output.mp4
├── Model/
│   └── best_int8_openvino_model/
│       ├── best.xml
│       └── best.bin
```

---

## ⚙️ Dependencies

- Python 3.8+
- OpenCV
- NumPy
- OpenVINO Runtime
- FilterPy
- SciPy

Install using:

```bash
pip install -r requirements.txt
```

---

## 🧠 How It Works

1. User selects ROI by clicking in clockwise direction.
2. OpenVINO-YOLO model detects vehicles.
3. SORT tracker tracks them.
4. Timer starts when vehicle enters ROI.
5. If vehicle touches ROI bottom or exits, the wait duration is logged.
6. Bounding boxes, wait-time, FPS, and ROI are shown in the output video.

---

## ▶️ How to Run

### Locally

```bash
python main.py \
  --model Model/best_int8_openvino_model/best \
  --video stream/video1.mp4 \
  --output Results/output.mp4
```

### Output

- `Results/output.mp4` — Processed video with overlays
- `tracking_log.log` — Vehicle exit/touch logs with duration

---

## 🐳 Docker Support

### Build Image

```bash
docker build -t vehicle-tracker .
```

### Run (headless)

```bash
docker run --rm -v $(pwd):/app vehicle-tracker
```

### Run with GUI (`cv2.imshow`)

```bash
xhost +local:docker

docker run --rm -it \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $(pwd):/app \
  vehicle-tracker

xhost -local:docker  # (optional to revoke)
```

### With custom arguments

```bash
docker run --rm -v $(pwd):/app vehicle-tracker \
  python main.py \
    --model Model/best_int8_openvino_model/best \
    --video stream/video1.mp4 \
    --output Results/output.mp4
```

---

## 📦 Docker Image Export

### Save Image as .tar

```bash
docker save -o vehicle-tracker.tar vehicle-tracker
```

### (Optional) Compress the file

```bash
gzip vehicle-tracker.tar
```

### On Receiver Side: Load and Run

```bash
docker load -i vehicle-tracker.tar

docker run --rm -v $(pwd):/app vehicle-tracker   # if error related to xcb, then comment cv2.imshow OR run above command with GUI
```

---

## 📌 Notes

- Logs are written only once per vehicle ID
- If vehicle touches bottom of ROI or exits, timer stops and logs are saved
- FPS counter is shown on video for debugging performance
- Video is saved with all overlays
- Docker ensures the same behavior on all systems

---

## 📞 Contact

Made for Wobot Intelligence Assignment by Udit Bajpai.

