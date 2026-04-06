# Robocept AI — ML Inference Nodes

ROS 2 package for running ML models on the robocept robot. Subscribes to perception topics (camera images) and publishes structured detections that navigation and control nodes can consume.

## Architecture

```
/robocept/camera/color/image_raw ──┐
                                   ▼
                          ┌─────────────────┐
                          │  detector_node   │  runs ONNX/TFLite model
                          └────────┬────────┘
                                   │
                                   ▼
                     /robocept/detections (Detection2DArray)
                                   │
                                   ▼
                          ┌─────────────────┐
                          │  robocept-nav    │  uses detections for decisions
                          └─────────────────┘
```

## Packages

| Package | Purpose |
|---|---|
| `robocept_ai` | Inference nodes + model loading utilities |

## Nodes

### detector_node

Runs an object detection model on incoming camera frames.

**Subscribes:**
- `/robocept/camera/color/image_raw` (`sensor_msgs/Image`)

**Publishes:**
- `/robocept/detections` (`vision_msgs/Detection2DArray`)
- `/robocept/ai/overlay` (`sensor_msgs/Image`) — annotated image with bounding boxes (optional, for debugging)

**Parameters:**
- `model_path` — path to ONNX/TFLite model file
- `model_type` — `onnx` or `tflite`
- `confidence_threshold` (0.5)
- `input_width` (640) — model input resolution
- `input_height` (640)
- `class_names_file` — path to text file with class labels
- `publish_overlay` (false) — whether to publish annotated images
- `inference_rate_hz` (10.0) — max inference rate (skip frames if camera is faster)

## Models

Models are NOT stored in git (too large). Instead:

1. Place model files in `models/` directory (gitignored)
2. Or use the download script: `scripts/download_model.sh`
3. Or set `model_path` parameter to an absolute path on the robot

### Recommended starter models for Jetson:

| Model | Format | Size | Speed (Jetson) | Use case |
|---|---|---|---|---|
| YOLOv8n | ONNX | 6MB | ~30ms | General object detection |
| MobileNet-SSD v2 | TFLite | 7MB | ~25ms | General detection (lighter) |
| Custom trained | ONNX/TFLite | varies | varies | Your specific objects |

### Converting models for Jetson TensorRT:

```bash
# ONNX → TensorRT (on the Jetson)
/usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
```

## Build

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
cd ~/robocept_ws
colcon build --symlink-install --packages-select robocept_ai
source install/setup.bash
```

## Usage

```bash
# Run detector with a model
ros2 launch robocept_ai detector.launch.py model_path:=/path/to/model.onnx

# View detections
ros2 topic echo /robocept/detections
```

## Adding Your Own Model

1. Train or download a detection model
2. Export to ONNX or TFLite format
3. Place in `models/` or note the path
4. If your model has different input/output shapes, subclass `ModelRunner` in `robocept_ai/model_runner.py`
5. Update `config/detector.yaml` with model path and parameters
