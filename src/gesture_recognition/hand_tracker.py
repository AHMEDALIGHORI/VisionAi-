"""
================================================================
  VisionAI Pro - Hand Tracker
  MediaPipe-based hand tracking with landmark extraction
================================================================
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, NamedTuple
from loguru import logger
from pathlib import Path
import math

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    logger.warning("MediaPipe not installed. Hand tracking disabled.")


class HandData(NamedTuple):
    """Structured hand tracking data."""
    landmarks: List[Tuple[float, float, float]]  # normalized x, y, z
    pixel_landmarks: List[Tuple[int, int]]        # pixel coordinates
    handedness: str                                 # "Left" or "Right"
    confidence: float
    bbox: Tuple[int, int, int, int]                # bounding box


class HandTracker:
    """
    Advanced hand tracking using MediaPipe Tasks API (HandLandmarker).

    Features:
    - Multi-hand tracking (up to 2 hands)
    - 21-landmark detection per hand
    - Left/Right hand classification
    - Finger state detection (extended/curled)
    - Hand gesture angle computation
    """

    # MediaPipe hand landmark indices
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    # Finger tip and PIP indices for extension detection
    FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_PIPS = [THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
    FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

    # Hand connections for drawing
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),       # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16), # Ring
        (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
        (5, 9), (9, 13), (13, 17),              # Palm
    ]

    # Default model path relative to project root
    DEFAULT_MODEL_PATH = "models/hand_landmarker.task"

    def __init__(
        self,
        max_num_hands: int = 2,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        self.max_num_hands = max_num_hands
        self._detector = None
        self._last_results = None

        if MEDIAPIPE_AVAILABLE:
            model_path = self._find_model()
            if model_path:
                base_options = mp_python.BaseOptions(
                    model_asset_path=str(model_path)
                )
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=max_num_hands,
                    min_hand_detection_confidence=min_detection_confidence,
                    min_hand_presence_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                    running_mode=mp_vision.RunningMode.IMAGE,
                )
                self._detector = mp_vision.HandLandmarker.create_from_options(options)
                logger.info(
                    f"Hand tracker initialized (max_hands={max_num_hands}, "
                    f"model={model_path.name})"
                )
            else:
                logger.error(
                    "Hand landmarker model not found. "
                    "Download from: https://storage.googleapis.com/mediapipe-models/"
                    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
                )
        else:
            logger.error("MediaPipe not available. Install: pip install mediapipe")

    def _find_model(self) -> Optional[Path]:
        """Locate the hand_landmarker.task model file."""
        # Check several possible locations
        candidates = [
            Path(self.DEFAULT_MODEL_PATH),
            Path(__file__).parent.parent.parent / "models" / "hand_landmarker.task",
            Path.cwd() / "models" / "hand_landmarker.task",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def process(self, frame: np.ndarray) -> List[HandData]:
        """
        Process a frame and return detected hand data.

        Args:
            frame: BGR input frame

        Returns:
            List of HandData for each detected hand
        """
        if not MEDIAPIPE_AVAILABLE or self._detector is None:
            return []

        h, w = frame.shape[:2]

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hand landmarks
        results = self._detector.detect(mp_image)
        self._last_results = results

        hands = []

        if results.hand_landmarks:
            for idx, hand_landmarks in enumerate(results.hand_landmarks):
                # Extract normalized landmarks
                landmarks = []
                pixel_landmarks = []

                for lm in hand_landmarks:
                    landmarks.append((lm.x, lm.y, lm.z))
                    pixel_landmarks.append((int(lm.x * w), int(lm.y * h)))

                # Get handedness
                handedness = "Right"
                confidence = 0.0
                if results.handedness and idx < len(results.handedness):
                    hand_info = results.handedness[idx]
                    if hand_info:
                        handedness = hand_info[0].category_name
                        confidence = hand_info[0].score

                # Compute bounding box
                x_coords = [int(lm.x * w) for lm in hand_landmarks]
                y_coords = [int(lm.y * h) for lm in hand_landmarks]
                bbox = (
                    max(0, min(x_coords) - 20),
                    max(0, min(y_coords) - 20),
                    min(w, max(x_coords) + 20),
                    min(h, max(y_coords) + 20),
                )

                hand_data = HandData(
                    landmarks=landmarks,
                    pixel_landmarks=pixel_landmarks,
                    handedness=handedness,
                    confidence=confidence,
                    bbox=bbox,
                )
                hands.append(hand_data)

        return hands

    def get_finger_states(self, hand: HandData) -> List[bool]:
        """
        Determine which fingers are extended.

        Returns:
            List of 5 booleans [thumb, index, middle, ring, pinky]
        """
        landmarks = hand.landmarks
        is_right = hand.handedness == "Right"

        fingers = []

        # Thumb: compare x position (depends on handedness)
        if is_right:
            fingers.append(
                landmarks[self.THUMB_TIP][0] < landmarks[self.THUMB_IP][0]
            )
        else:
            fingers.append(
                landmarks[self.THUMB_TIP][0] > landmarks[self.THUMB_IP][0]
            )

        # Other fingers: tip above PIP joint (y decreases going up)
        for tip, pip in zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]):
            fingers.append(landmarks[tip][1] < landmarks[pip][1])

        return fingers

    def get_finger_angles(self, hand: HandData) -> List[float]:
        """
        Compute angles at each finger joint.

        Returns:
            List of angles for each finger (in degrees)
        """
        landmarks = hand.landmarks
        angles = []

        finger_joints = [
            (self.THUMB_MCP, self.THUMB_IP, self.THUMB_TIP),
            (self.INDEX_MCP, self.INDEX_PIP, self.INDEX_TIP),
            (self.MIDDLE_MCP, self.MIDDLE_PIP, self.MIDDLE_TIP),
            (self.RING_MCP, self.RING_PIP, self.RING_TIP),
            (self.PINKY_MCP, self.PINKY_PIP, self.PINKY_TIP),
        ]

        for a_idx, b_idx, c_idx in finger_joints:
            angle = self._compute_angle(
                landmarks[a_idx], landmarks[b_idx], landmarks[c_idx]
            )
            angles.append(angle)

        return angles

    def get_finger_distances(self, hand: HandData) -> dict:
        """Calculate distances between key finger points."""
        lm = hand.landmarks
        return {
            "thumb_index": self._distance(lm[self.THUMB_TIP], lm[self.INDEX_TIP]),
            "thumb_middle": self._distance(lm[self.THUMB_TIP], lm[self.MIDDLE_TIP]),
            "thumb_ring": self._distance(lm[self.THUMB_TIP], lm[self.RING_TIP]),
            "thumb_pinky": self._distance(lm[self.THUMB_TIP], lm[self.PINKY_TIP]),
            "index_middle": self._distance(lm[self.INDEX_TIP], lm[self.MIDDLE_TIP]),
            "middle_ring": self._distance(lm[self.MIDDLE_TIP], lm[self.RING_TIP]),
            "ring_pinky": self._distance(lm[self.RING_TIP], lm[self.PINKY_TIP]),
            "palm_span": self._distance(lm[self.INDEX_MCP], lm[self.PINKY_MCP]),
        }

    @staticmethod
    def _compute_angle(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        c: Tuple[float, float, float],
    ) -> float:
        """Compute angle at point b formed by points a-b-c."""
        ba = np.array([a[0] - b[0], a[1] - b[1]])
        bc = np.array([c[0] - b[0], c[1] - b[1]])

        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        return angle

    @staticmethod
    def _distance(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
    ) -> float:
        """Euclidean distance between two 3D landmarks."""
        return math.sqrt(
            (a[0] - b[0]) ** 2
            + (a[1] - b[1]) ** 2
            + (a[2] - b[2]) ** 2
        )

    def release(self):
        """Release MediaPipe resources."""
        if self._detector:
            self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
