"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Gesture Classifier                          ║
║  Rule-based + ML gesture classification engine              ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from loguru import logger
import time

from .hand_tracker import HandData, HandTracker


@dataclass
class GestureResult:
    """Classification result for a gesture."""
    gesture_name: str
    confidence: float
    finger_states: List[bool]
    handedness: str
    timestamp: float
    action: Optional[str] = None


class GestureClassifier:
    """
    Advanced gesture classifier supporting 15+ gestures.

    Uses a combination of:
    - Finger extension state analysis
    - Inter-finger distance ratios
    - Joint angle computation
    - Temporal smoothing for stability
    """

    # Gesture definitions: (thumb, index, middle, ring, pinky)
    GESTURE_PATTERNS = {
        "fist":         (False, False, False, False, False),
        "open_palm":    (True,  True,  True,  True,  True),
        "pointing":     (False, True,  False, False, False),
        "peace":        (False, True,  True,  False, False),
        "thumbs_up":    (True,  False, False, False, False),
        "thumbs_down":  (True,  False, False, False, False),  # + orientation check
        "rock":         (False, True,  False, False, True),
        "call_me":      (True,  False, False, False, True),
        "three":        (False, True,  True,  True,  False),
        "four":         (False, True,  True,  True,  True),
        "ok_sign":      (False, False, True,  True,  True),   # + pinch check
        "pinch":        (False, False, False, False, False),   # special distance check
        "gun":          (True,  True,  False, False, False),
        "middle_finger":(False, False, True,  False, False),
        "love":         (True,  True,  False, False, True),
    }

    # Default action mapping
    DEFAULT_ACTIONS = {
        "thumbs_up": "confirm",
        "thumbs_down": "reject",
        "peace": "screenshot",
        "fist": "pause",
        "open_palm": "stop",
        "pointing": "select",
        "ok_sign": "approve",
        "pinch": "zoom",
        "rock": "rock_on",
        "call_me": "call",
        "three": "count_3",
        "four": "count_4",
        "gun": "bang",
        "love": "love",
    }

    def __init__(
        self,
        action_mapping: Dict[str, str] = None,
        smoothing_window: int = 5,
        min_confidence: float = 0.6,
    ):
        self.action_mapping = action_mapping or self.DEFAULT_ACTIONS
        self.smoothing_window = smoothing_window
        self.min_confidence = min_confidence

        self._history: List[str] = []
        self._gesture_start_time: Dict[str, float] = {}
        self._tracker = None

    def classify(
        self,
        hand: HandData,
        tracker: HandTracker,
    ) -> Optional[GestureResult]:
        """
        Classify the gesture from hand landmarks.

        Args:
            hand: HandData from HandTracker
            tracker: HandTracker instance for helper methods

        Returns:
            GestureResult or None if no confident match
        """
        finger_states = tracker.get_finger_states(hand)
        distances = tracker.get_finger_distances(hand)
        angles = tracker.get_finger_angles(hand)

        best_gesture = None
        best_score = 0.0

        for gesture_name, pattern in self.GESTURE_PATTERNS.items():
            score = self._compute_match_score(
                gesture_name, finger_states, pattern, distances, angles, hand
            )

            if score > best_score:
                best_score = score
                best_gesture = gesture_name

        if best_gesture and best_score >= self.min_confidence:
            # Apply temporal smoothing
            smoothed_gesture = self._smooth_gesture(best_gesture)

            result = GestureResult(
                gesture_name=smoothed_gesture,
                confidence=best_score,
                finger_states=finger_states,
                handedness=hand.handedness,
                timestamp=time.time(),
                action=self.action_mapping.get(smoothed_gesture),
            )
            return result

        return None

    def _compute_match_score(
        self,
        gesture_name: str,
        finger_states: List[bool],
        pattern: Tuple[bool, ...],
        distances: Dict[str, float],
        angles: List[float],
        hand: HandData,
    ) -> float:
        """Compute how well finger states match a gesture pattern."""

        # Base score from finger state matching
        matches = sum(
            1 for actual, expected in zip(finger_states, pattern)
            if actual == expected
        )
        base_score = matches / 5.0

        # Additional checks for ambiguous gestures
        if gesture_name == "thumbs_up":
            # Only thumb extended + wrist below thumb
            if finger_states[0] and not any(finger_states[1:]):
                if hand.landmarks[HandTracker.THUMB_TIP][1] < hand.landmarks[HandTracker.WRIST][1]:
                    return base_score * 1.2
                else:
                    return 0.0  # This is thumbs_down, not up

        elif gesture_name == "thumbs_down":
            if finger_states[0] and not any(finger_states[1:]):
                if hand.landmarks[HandTracker.THUMB_TIP][1] > hand.landmarks[HandTracker.WRIST][1]:
                    return base_score * 1.2
                else:
                    return 0.0

        elif gesture_name == "ok_sign":
            # Thumb and index forming a circle (close distance)
            if distances["thumb_index"] < 0.05:
                return max(base_score, 0.85)
            return base_score * 0.5

        elif gesture_name == "pinch":
            # Thumb and index very close
            if distances["thumb_index"] < 0.04:
                return 0.9
            return 0.0

        elif gesture_name == "pointing":
            # Only index finger extended, and it should be straight
            if finger_states[1] and not any([finger_states[0], *finger_states[2:]]):
                if angles[1] > 150:  # Straight index finger
                    return base_score * 1.1

        return base_score

    def _smooth_gesture(self, gesture: str) -> str:
        """Apply temporal smoothing to reduce flickering."""
        self._history.append(gesture)

        if len(self._history) > self.smoothing_window:
            self._history = self._history[-self.smoothing_window:]

        # Return most frequent gesture in window
        if self._history:
            from collections import Counter
            counter = Counter(self._history)
            most_common = counter.most_common(1)[0][0]
            return most_common

        return gesture

    def get_gesture_duration(self, gesture_name: str) -> float:
        """Get how long a gesture has been held (seconds)."""
        if gesture_name in self._gesture_start_time:
            return time.time() - self._gesture_start_time[gesture_name]
        return 0.0

    def reset_history(self):
        """Clear gesture history."""
        self._history.clear()
        self._gesture_start_time.clear()

    @property
    def available_gestures(self) -> List[str]:
        """List all recognizable gestures."""
        return list(self.GESTURE_PATTERNS.keys())

    @property
    def current_gesture(self) -> Optional[str]:
        """Get the currently active gesture."""
        if self._history:
            return self._history[-1]
        return None
