# Robocept AI — TODO

## Model Setup
- [ ] Choose a starter detection model (recommended: YOLOv8n ONNX for Jetson)
- [ ] Download or train a model and place in `models/` directory
- [ ] Create a `class_names.txt` file with one label per line
- [ ] Set `model_path` and `class_names_file` in `config/detector.yaml`
- [ ] Test inference on saved images before running on live camera feed

## Jetson Optimization
- [ ] Convert ONNX model to TensorRT for 3-5x speedup: `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16`
- [ ] Add TensorRT backend to `model_runner.py` (currently supports ONNX and TFLite)
- [ ] Profile inference latency — target <50ms per frame on Jetson
- [ ] Test with `inference_rate_hz` to find the right tradeoff between detection speed and CPU load

## Node Features
- [ ] Add depth integration — use aligned depth to estimate 3D position of detected objects
- [ ] Publish `visualization_msgs/MarkerArray` for RViz visualization of detections
- [ ] Add object tracking (associate detections across frames)
- [ ] Add a service to load/swap models at runtime without restarting the node

## Integration
- [ ] Connect detections to `robocept-nav` — nav node should avoid/react to detected objects
- [ ] Test full pipeline: camera → detector → nav → base_driver
- [ ] Record bags with detections for offline analysis

## Training
- [ ] Collect training data using `robocept` bag recording
- [ ] Label data (consider CVAT or Label Studio)
- [ ] Fine-tune model on domain-specific objects
- [ ] Export trained model to ONNX and deploy
