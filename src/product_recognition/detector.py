"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Product Detection Engine                    ║
║  YOLOv8 + Feature Matching for robust product detection     ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from loguru import logger
from dataclasses import dataclass, field
import time


@dataclass
class Detection:
    """Represents a single detected product."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    features: Optional[np.ndarray] = None
    product_info: Dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class ProductDetector:
    """
    Advanced product detection using YOLOv8 + feature matching.

    Supports:
    - Real-time object detection via YOLOv8
    - Feature-based matching (ORB/SIFT/AKAZE)
    - Custom product database
    - Multi-scale detection
    - Non-maximum suppression
    """

    # COCO dataset class names (80 classes)
    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.5,
        feature_extractor: str = "orb",
        use_gpu: bool = True,
    ):
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.feature_extractor_type = feature_extractor
        self.use_gpu = use_gpu
        self.model = None
        self._yolo_available = False
        self._feature_extractor = None
        self._bf_matcher = None
        self._product_db: Dict[str, Dict] = {}
        self._detection_history: List[Detection] = []

        self._init_model(model_path)
        self._init_feature_extractor()

    def _init_model(self, model_path: str):
        """Initialize YOLOv8 model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self._yolo_available = True
            logger.info(f"YOLOv8 model loaded: {model_path}")
        except ImportError:
            logger.warning(
                "ultralytics not installed. Using OpenCV DNN fallback. "
                "Install with: pip install ultralytics"
            )
            self._init_opencv_dnn()
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self._init_opencv_dnn()

    def _init_opencv_dnn(self):
        """Fallback: Initialize OpenCV DNN-based detector."""
        try:
            # Use MobileNet SSD as fallback
            self._net = cv2.dnn.readNetFromCaffe(
                "models/MobileNetSSD_deploy.prototxt",
                "models/MobileNetSSD_deploy.caffemodel",
            )
            if self.use_gpu:
                self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            logger.info("OpenCV DNN fallback model loaded")
        except Exception:
            logger.warning("No pre-trained model available. Using feature matching only.")
            self._net = None

    def _init_feature_extractor(self):
        """Initialize feature extractor for product matching."""
        extractors = {
            "orb": lambda: cv2.ORB_create(nfeatures=1000),
            "akaze": lambda: cv2.AKAZE_create(),
            "sift": lambda: cv2.SIFT_create(nfeatures=1000),
            "brisk": lambda: cv2.BRISK_create(),
        }

        creator = extractors.get(self.feature_extractor_type.lower())
        if creator:
            self._feature_extractor = creator()
            if self.feature_extractor_type.lower() in ("orb", "brisk"):
                self._bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            else:
                self._bf_matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            logger.info(f"Feature extractor initialized: {self.feature_extractor_type}")
        else:
            self._feature_extractor = cv2.ORB_create(nfeatures=1000)
            self._bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def detect(self, frame: np.ndarray, classes: List[int] = None) -> List[Detection]:
        """
        Detect products in frame.

        Args:
            frame: Input BGR image
            classes: Optional list of class IDs to filter

        Returns:
            List of Detection objects
        """
        detections = []

        if self._yolo_available and self.model:
            detections = self._detect_yolo(frame, classes)
        elif hasattr(self, "_net") and self._net is not None:
            detections = self._detect_dnn(frame)

        # Apply NMS
        detections = self._apply_nms(detections)

        # Update history
        self._detection_history = detections

        return detections

    def _detect_yolo(self, frame: np.ndarray, classes: List[int] = None) -> List[Detection]:
        """Run YOLOv8 inference."""
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            classes=classes,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = result.names.get(cls_id, f"class_{cls_id}")

                    det = Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    )
                    detections.append(det)

        return detections

    def _detect_dnn(self, frame: np.ndarray) -> List[Detection]:
        """Run OpenCV DNN inference."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 0.007843, (300, 300), 127.5, swapRB=True, crop=False
        )
        self._net.setInput(blob)
        detections_raw = self._net.forward()

        detections = []
        for i in range(detections_raw.shape[2]):
            confidence = detections_raw[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                cls_id = int(detections_raw[0, 0, i, 1])
                x1 = int(detections_raw[0, 0, i, 3] * w)
                y1 = int(detections_raw[0, 0, i, 4] * h)
                x2 = int(detections_raw[0, 0, i, 5] * w)
                y2 = int(detections_raw[0, 0, i, 6] * h)

                det = Detection(
                    class_id=cls_id,
                    class_name=f"object_{cls_id}",
                    confidence=float(confidence),
                    bbox=(x1, y1, x2, y2),
                )
                detections.append(det)

        return detections

    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply non-maximum suppression."""
        if len(detections) <= 1:
            return detections

        boxes = [list(d.bbox) for d in detections]
        scores = [d.confidence for d in detections]

        # Convert to x, y, w, h format for NMS
        nms_boxes = []
        for x1, y1, x2, y2 in boxes:
            nms_boxes.append([x1, y1, x2 - x1, y2 - y1])

        indices = cv2.dnn.NMSBoxes(
            nms_boxes, scores,
            self.confidence_threshold,
            self.nms_threshold,
        )

        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        return detections

    def match_product(
        self,
        frame: np.ndarray,
        template: np.ndarray,
        min_matches: int = 15,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """
        Match a product template against current frame using feature matching.

        Returns:
            Tuple of (match_score, homography_matrix) or None
        """
        if self._feature_extractor is None:
            return None

        # Convert to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

        # Detect keypoints and descriptors
        kp1, des1 = self._feature_extractor.detectAndCompute(gray_template, None)
        kp2, des2 = self._feature_extractor.detectAndCompute(gray_frame, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return None

        # KNN matching
        try:
            matches = self._bf_matcher.knnMatch(des1, des2, k=2)
        except cv2.error:
            return None

        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        if len(good_matches) >= min_matches:
            src_pts = np.float32(
                [kp1[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            dst_pts = np.float32(
                [kp2[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            match_score = len(good_matches) / max(len(kp1), 1)

            return (match_score, M)

        return None

    def register_product(
        self,
        name: str,
        template: np.ndarray,
        metadata: Dict = None,
    ):
        """Register a product template for matching."""
        gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        kp, des = self._feature_extractor.detectAndCompute(gray, None)

        self._product_db[name] = {
            "template": template,
            "keypoints": kp,
            "descriptors": des,
            "metadata": metadata or {},
        }
        logger.info(f"Product registered: {name} ({len(kp)} features)")

    def identify_product(
        self, frame: np.ndarray, min_matches: int = 15,
    ) -> Optional[Tuple[str, float, np.ndarray]]:
        """
        Identify a product from registered database.

        Returns:
            Tuple of (product_name, confidence, homography) or None
        """
        best_match = None
        best_score = 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp2, des2 = self._feature_extractor.detectAndCompute(gray, None)

        if des2 is None:
            return None

        for name, product in self._product_db.items():
            des1 = product["descriptors"]
            kp1 = product["keypoints"]

            if des1 is None:
                continue

            try:
                matches = self._bf_matcher.knnMatch(des1, des2, k=2)
            except cv2.error:
                continue

            good = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good.append(m)

            if len(good) >= min_matches:
                score = len(good) / max(len(kp1), 1)
                if score > best_score:
                    src_pts = np.float32(
                        [kp1[m.queryIdx].pt for m in good]
                    ).reshape(-1, 1, 2)
                    dst_pts = np.float32(
                        [kp2[m.trainIdx].pt for m in good]
                    ).reshape(-1, 1, 2)
                    M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    best_match = (name, score, M)
                    best_score = score

        return best_match

    def extract_roi_features(self, frame: np.ndarray, bbox: Tuple) -> np.ndarray:
        """Extract deep features from a region of interest."""
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return np.array([])

        # Resize and normalize
        roi_resized = cv2.resize(roi, (224, 224))

        # Color histogram features
        hist_features = []
        for channel in range(3):
            hist = cv2.calcHist([roi_resized], [channel], None, [64], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            hist_features.extend(hist)

        # Texture features (LBP-like)
        gray_roi = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
        lbp = self._compute_lbp(gray_roi)
        lbp_hist = cv2.calcHist([lbp], [0], None, [256], [0, 256])
        lbp_hist = cv2.normalize(lbp_hist, lbp_hist).flatten()

        features = np.concatenate([hist_features, lbp_hist])
        return features

    @staticmethod
    def _compute_lbp(gray: np.ndarray, radius: int = 1) -> np.ndarray:
        """Compute Local Binary Pattern for texture analysis."""
        h, w = gray.shape
        lbp = np.zeros_like(gray)

        for i in range(radius, h - radius):
            for j in range(radius, w - radius):
                center = gray[i, j]
                binary = 0
                binary |= (gray[i - 1, j - 1] >= center) << 7
                binary |= (gray[i - 1, j] >= center) << 6
                binary |= (gray[i - 1, j + 1] >= center) << 5
                binary |= (gray[i, j + 1] >= center) << 4
                binary |= (gray[i + 1, j + 1] >= center) << 3
                binary |= (gray[i + 1, j] >= center) << 2
                binary |= (gray[i + 1, j - 1] >= center) << 1
                binary |= (gray[i, j - 1] >= center) << 0
                lbp[i, j] = binary

        return lbp

    @property
    def last_detections(self) -> List[Detection]:
        return self._detection_history

    @property
    def registered_products(self) -> List[str]:
        return list(self._product_db.keys())
