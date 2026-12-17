# Plant Disease Detection & Medicinal Watering Rover

An automated plant care rover that uses an onboard webcam and a custom-trained **YOLOv8** model to detect whether a plant is **healthy** or **diseased**. When a diseased plant is identified, the rover dispenses medicinal water to treat the infected plant.

![Rover](rover.jpg)

## How It Works

1. **Image Capture**: The rover navigates through the plant environment using an onboard webcam to inspect plants in real time.
2. **Disease Detection**: Frames are passed to the trained YOLOv8n model (`best.pt`), which detects and classifies plants into two classes:
   - `healthy`
   - `diseased`
3. **Targeted Treatment**: If a plant is detected as `diseased`, the rover activates its medicinal water dispensing system to treat the affected plant, avoiding unnecessary spraying on healthy plants.

![Rover Environment](environment_rover.jpeg)

## Repository Contents

| File / Folder | Description |
| :--- | :--- |
| `best.pt` | Trained YOLOv8n weights for `diseased` and `healthy` plant detection. |
| `healthy_diseased.ipynb` | Training & evaluation notebook (dataset extraction, 70/20/10 train/val/test split, YOLOv8n training for 30 epochs at 640px, and inference/metrics visualization). |
| `shuffle datset.ipynb` | Utility notebook that collects images from `dataset/healthy` and `dataset/diseased`, shuffles them, and copies them into `indoorplant_dataset/` with sequential filenames. |
| `INDOOR_PLANT.yolov8.zip` | Annotated YOLOv8 dataset archive (`nc: 2`, classes: `['diseased', 'healthy']`). |
| `dataset/` | Source image folders (`healthy/` with 500 images, `diseased/` with 500 images). |
| `indoorplant_dataset/` | Shuffled and renamed dataset (1,000 images). |
| `rover.jpg` | Photo of the rover hardware. |
| `environment_rover.jpeg` | Photo of the rover in the plant environment. |

## Dataset & Training

1. **Prepare & Shuffle Images** (`shuffle datset.ipynb`):
   - Reads images from `dataset/healthy` and `dataset/diseased`.
   - Shuffles and renames them (`img1.jpg`, `img2.jpg`, ...) into `indoorplant_dataset/`.
2. **Train YOLOv8** (`healthy_diseased.ipynb`):
   - Extracts `INDOOR_PLANT.yolov8.zip` and splits the dataset into **70% train**, **20% validation**, and **10% test**.
   - Trains `yolov8n.pt` for **30 epochs** (`imgsz=640`, `batch=8`).
   - Evaluates performance using `results.png`, `confusion_matrix.png`, `BoxPR_curve.png`, and `BoxF1_curve.png`.

## Running Inference

Install `ultralytics` and run detection using the trained `best.pt` weights:

```bash
pip install ultralytics opencv-python
```

```python
from ultralytics import YOLO

model = YOLO("best.pt")

# Run on webcam (source=0) or pass an image/video path
results = model.predict(source=0, conf=0.5, show=True)
```
