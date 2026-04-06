"""
Model runner abstraction.

Provides a common interface for running inference with different backends
(ONNX Runtime, TFLite, TensorRT). Subclass ModelRunner and override
_load_model() and _run_inference() for custom model architectures.
"""

import numpy as np
from abc import ABC, abstractmethod


class Detection:
    """Single detection result."""

    __slots__ = ('class_id', 'class_name', 'confidence',
                 'x_min', 'y_min', 'x_max', 'y_max')

    def __init__(self, class_id, class_name, confidence,
                 x_min, y_min, x_max, y_max):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max


class ModelRunner(ABC):
    """Base class for ML model inference."""

    def __init__(self, model_path: str, class_names: list[str],
                 confidence_threshold: float = 0.5,
                 input_width: int = 640, input_height: int = 640):
        self.model_path = model_path
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold
        self.input_width = input_width
        self.input_height = input_height
        self.model = None

    def load(self):
        """Load the model. Call once before running inference."""
        self.model = self._load_model()

    @abstractmethod
    def _load_model(self):
        """Backend-specific model loading. Return the loaded model object."""
        ...

    @abstractmethod
    def _run_inference(self, input_tensor: np.ndarray) -> list[Detection]:
        """
        Run inference on a preprocessed input tensor.

        Args:
            input_tensor: Preprocessed image as numpy array,
                shape (1, 3, H, W) or (1, H, W, 3) depending on backend.

        Returns:
            List of Detection objects above confidence_threshold.
        """
        ...

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess a BGR image for model input.

        Default: resize, normalize to [0, 1], transpose to CHW, add batch dim.
        Override for models with different preprocessing.
        """
        import cv2
        resized = cv2.resize(image, (self.input_width, self.input_height))
        normalized = resized.astype(np.float32) / 255.0
        chw = np.transpose(normalized, (2, 0, 1))
        batched = np.expand_dims(chw, axis=0)
        return batched

    def detect(self, image: np.ndarray) -> list[Detection]:
        """
        Run full detection pipeline on a BGR image.

        Args:
            image: BGR image as numpy array (H, W, 3).

        Returns:
            List of Detection objects.
        """
        input_tensor = self.preprocess(image)
        return self._run_inference(input_tensor)


class OnnxRunner(ModelRunner):
    """ONNX Runtime inference backend."""

    def _load_model(self):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                'onnxruntime not installed. '
                'Install with: pip install onnxruntime'
                ' (or onnxruntime-gpu for GPU support)'
            )
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(self.model_path, providers=providers)
        return session

    def _run_inference(self, input_tensor: np.ndarray) -> list[Detection]:
        input_name = self.model.get_inputs()[0].name
        outputs = self.model.run(None, {input_name: input_tensor})

        # Generic YOLO-style output parsing.
        # Override this method if your model has different output format.
        detections = []
        if len(outputs) > 0:
            # Assume output shape: (1, num_detections, 5+num_classes)
            # or (1, 5+num_classes, num_detections) — handle both.
            raw = outputs[0]
            if raw.ndim == 3:
                if raw.shape[1] < raw.shape[2]:
                    raw = np.transpose(raw, (0, 2, 1))
                for det in raw[0]:
                    if len(det) < 5:
                        continue
                    x_center, y_center, w, h = det[:4]
                    scores = det[4:]
                    if len(scores) == 0:
                        continue
                    class_id = int(np.argmax(scores))
                    conf = float(scores[class_id])
                    if conf < self.confidence_threshold:
                        continue
                    class_name = (
                        self.class_names[class_id]
                        if class_id < len(self.class_names)
                        else f'class_{class_id}'
                    )
                    detections.append(Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=conf,
                        x_min=x_center - w / 2,
                        y_min=y_center - h / 2,
                        x_max=x_center + w / 2,
                        y_max=y_center + h / 2,
                    ))

        return detections


class TfliteRunner(ModelRunner):
    """TensorFlow Lite inference backend."""

    def _load_model(self):
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            try:
                import tensorflow.lite as tflite
            except ImportError:
                raise ImportError(
                    'Neither tflite_runtime nor tensorflow installed. '
                    'Install with: pip install tflite-runtime'
                )
        interpreter = tflite.Interpreter(model_path=self.model_path)
        interpreter.allocate_tensors()
        return interpreter

    def _run_inference(self, input_tensor: np.ndarray) -> list[Detection]:
        input_details = self.model.get_input_details()
        output_details = self.model.get_output_details()

        # TFLite often expects NHWC.
        if input_tensor.shape[1] == 3:
            input_tensor = np.transpose(input_tensor, (0, 2, 3, 1))

        self.model.set_tensor(input_details[0]['index'], input_tensor)
        self.model.invoke()

        # Output parsing depends on model — this is a generic attempt.
        detections = []
        # Many TFLite detection models output: boxes, classes, scores, count
        if len(output_details) >= 4:
            boxes = self.model.get_tensor(output_details[0]['index'])[0]
            classes = self.model.get_tensor(output_details[1]['index'])[0]
            scores = self.model.get_tensor(output_details[2]['index'])[0]
            count = int(
                self.model.get_tensor(output_details[3]['index'])[0]
            )
            for i in range(count):
                if scores[i] < self.confidence_threshold:
                    continue
                cid = int(classes[i])
                class_name = (
                    self.class_names[cid]
                    if cid < len(self.class_names)
                    else f'class_{cid}'
                )
                y_min, x_min, y_max, x_max = boxes[i]
                detections.append(Detection(
                    class_id=cid,
                    class_name=class_name,
                    confidence=float(scores[i]),
                    x_min=float(x_min),
                    y_min=float(y_min),
                    x_max=float(x_max),
                    y_max=float(y_max),
                ))

        return detections
