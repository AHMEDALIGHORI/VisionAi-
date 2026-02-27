"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Sign Language Detector                      ║
║  ASL/BSL alphabet recognition using hand landmarks          ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from loguru import logger
import time
import math

from ..gesture_recognition.hand_tracker import HandData, HandTracker


@dataclass
class SignResult:
    """Result of sign language detection."""
    letter: str
    confidence: float
    handedness: str
    timestamp: float


@dataclass
class WordBuffer:
    """Buffer for building words from individual letters."""
    letters: List[str] = field(default_factory=list)
    word: str = ""
    sentence: str = ""
    last_letter_time: float = 0.0
    letter_timeout: float = 2.0  # seconds to wait before finalizing word

    def add_letter(self, letter: str):
        current_time = time.time()

        # If too much time has passed, finalize current word
        if (
            self.last_letter_time > 0
            and current_time - self.last_letter_time > self.letter_timeout
        ):
            if self.word:
                self.sentence += self.word + " "
                self.word = ""
                self.letters.clear()

        if letter == "SPACE":
            if self.word:
                self.sentence += self.word + " "
                self.word = ""
                self.letters.clear()
        elif letter == "DELETE":
            if self.word:
                self.word = self.word[:-1]
                if self.letters:
                    self.letters.pop()
        else:
            self.word += letter
            self.letters.append(letter)

        self.last_letter_time = current_time

    def get_display_text(self) -> str:
        return self.sentence + self.word

    def clear(self):
        self.letters.clear()
        self.word = ""
        self.sentence = ""
        self.last_letter_time = 0.0


class SignLanguageDetector:
    """
    ASL (American Sign Language) alphabet detector.

    Recognizes A-Z letters using hand landmark geometry.
    Uses a rule-based approach with finger states, angles,
    and relative positions for robust classification.
    """

    # ASL letter definitions based on finger states and geometry
    # Each letter maps to a function that checks the hand configuration
    ASL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(
        self,
        mode: str = "asl",
        min_confidence: float = 0.6,
        word_timeout: float = 2.0,
        smoothing_window: int = 8,
    ):
        self.mode = mode
        self.min_confidence = min_confidence
        self.smoothing_window = smoothing_window

        self.word_buffer = WordBuffer(letter_timeout=word_timeout)
        self._history: List[str] = []
        self._stable_letter: Optional[str] = None
        self._stable_count = 0
        self._last_committed = ""
        self._commit_cooldown = 0.8  # seconds
        self._last_commit_time = 0.0

        logger.info(f"Sign language detector initialized (mode={mode})")

    def detect(
        self,
        hand: HandData,
        tracker: HandTracker,
    ) -> Optional[SignResult]:
        """
        Detect ASL letter from hand landmarks.

        Args:
            hand: HandData from tracker
            tracker: HandTracker instance

        Returns:
            SignResult or None
        """
        finger_states = tracker.get_finger_states(hand)
        distances = tracker.get_finger_distances(hand)
        angles = tracker.get_finger_angles(hand)
        landmarks = hand.landmarks

        # Try to classify each letter
        best_letter = None
        best_confidence = 0.0

        for letter in self.ASL_LETTERS:
            confidence = self._check_letter(
                letter, finger_states, distances, angles, landmarks, hand
            )
            if confidence > best_confidence:
                best_confidence = confidence
                best_letter = letter

        if best_letter and best_confidence >= self.min_confidence:
            # Apply smoothing
            smoothed = self._smooth_letter(best_letter)

            # Auto-commit stable letters to word buffer
            self._auto_commit(smoothed)

            return SignResult(
                letter=smoothed,
                confidence=best_confidence,
                handedness=hand.handedness,
                timestamp=time.time(),
            )

        return None

    def _check_letter(
        self,
        letter: str,
        finger_states: List[bool],
        distances: Dict[str, float],
        angles: List[float],
        landmarks: List[Tuple[float, float, float]],
        hand: HandData,
    ) -> float:
        """Check if hand configuration matches a specific ASL letter."""

        thumb, index, middle, ring, pinky = finger_states
        t = HandTracker  # shortcut

        # ═══════════════════════════════════════════════════
        # ASL ALPHABET RULES
        # ═══════════════════════════════════════════════════

        if letter == "A":
            # Fist with thumb alongside (not wrapped over)
            if not index and not middle and not ring and not pinky:
                if landmarks[t.THUMB_TIP][0] < landmarks[t.INDEX_MCP][0]:
                    return 0.85
            return 0.0

        elif letter == "B":
            # All fingers extended, thumb tucked across palm
            if index and middle and ring and pinky and not thumb:
                return 0.88

        elif letter == "C":
            # Curved hand like holding a cup
            all_slightly = all(a < 150 for a in angles[1:])
            if all_slightly and thumb:
                if 0.04 < distances["thumb_index"] < 0.15:
                    return 0.82

        elif letter == "D":
            # Index up, others curled to touch thumb
            if index and not middle and not ring and not pinky:
                if distances["thumb_middle"] < 0.05:
                    return 0.85
            return 0.0

        elif letter == "E":
            # All fingers curled, tips touching thumb
            if not index and not middle and not ring and not pinky and not thumb:
                avg_angle = np.mean(angles[1:])
                if avg_angle < 90:
                    return 0.80

        elif letter == "F":
            # OK sign with 3 fingers extended
            if not index and middle and ring and pinky:
                if distances["thumb_index"] < 0.04:
                    return 0.85

        elif letter == "G":
            # Index and thumb pointing sideways
            if index and thumb and not middle and not ring and not pinky:
                # Check horizontal orientation
                dx = abs(landmarks[t.INDEX_TIP][0] - landmarks[t.WRIST][0])
                dy = abs(landmarks[t.INDEX_TIP][1] - landmarks[t.WRIST][1])
                if dx > dy:  # More horizontal than vertical
                    return 0.83

        elif letter == "H":
            # Index and middle pointing sideways
            if index and middle and not ring and not pinky:
                dx = abs(landmarks[t.INDEX_TIP][0] - landmarks[t.WRIST][0])
                dy = abs(landmarks[t.INDEX_TIP][1] - landmarks[t.WRIST][1])
                if dx > dy:
                    return 0.82

        elif letter == "I":
            # Pinky extended, all others closed
            if not thumb and not index and not middle and not ring and pinky:
                return 0.90

        elif letter == "J":
            # Like I but with motion (J requires movement detection)
            # Static approximation: pinky extended, slight rotation
            if not index and not middle and not ring and pinky:
                return 0.65  # Lower confidence due to motion requirement

        elif letter == "K":
            # Index and middle up, spread apart, thumb between
            if index and middle and not ring and not pinky:
                if distances["index_middle"] > 0.06:
                    return 0.82

        elif letter == "L":
            # L-shape: thumb and index extended at right angle
            if thumb and index and not middle and not ring and not pinky:
                angle_thumb_index = self._angle_between_fingers(
                    landmarks, t.THUMB_TIP, t.WRIST, t.INDEX_TIP
                )
                if 60 < angle_thumb_index < 120:
                    return 0.88

        elif letter == "M":
            # Three fingers over thumb
            if not index and not middle and not ring and not pinky and not thumb:
                # Thumb under first 3 fingers
                if (landmarks[t.THUMB_TIP][1] > landmarks[t.INDEX_MCP][1]):
                    return 0.72

        elif letter == "N":
            # Two fingers over thumb
            if not index and not middle and not ring and not pinky and not thumb:
                if (landmarks[t.THUMB_TIP][1] > landmarks[t.MIDDLE_MCP][1]):
                    return 0.70

        elif letter == "O":
            # All fingertips touch thumb tip forming an O
            if distances["thumb_index"] < 0.06 and distances["thumb_pinky"] < 0.10:
                return 0.80

        elif letter == "P":
            # Like K but pointing down
            if index and middle and not ring and not pinky:
                if landmarks[t.INDEX_TIP][1] > landmarks[t.WRIST][1]:
                    return 0.78

        elif letter == "Q":
            # Like G but pointing down
            if index and thumb and not middle and not ring and not pinky:
                if landmarks[t.INDEX_TIP][1] > landmarks[t.WRIST][1]:
                    return 0.78

        elif letter == "R":
            # Index and middle crossed
            if index and middle and not ring and not pinky:
                # Check if index and middle are very close (crossed)
                if distances["index_middle"] < 0.03:
                    return 0.82

        elif letter == "S":
            # Fist with thumb over fingers
            if not index and not middle and not ring and not pinky:
                if landmarks[t.THUMB_TIP][1] < landmarks[t.INDEX_PIP][1]:
                    return 0.78

        elif letter == "T":
            # Thumb between index and middle
            if not index and not middle and not ring and not pinky:
                thumb_x = landmarks[t.THUMB_TIP][0]
                idx_x = landmarks[t.INDEX_MCP][0]
                mid_x = landmarks[t.MIDDLE_MCP][0]
                if min(idx_x, mid_x) < thumb_x < max(idx_x, mid_x):
                    return 0.75

        elif letter == "U":
            # Index and middle together, pointing up
            if index and middle and not ring and not pinky:
                if distances["index_middle"] < 0.04:
                    if landmarks[t.INDEX_TIP][1] < landmarks[t.WRIST][1]:
                        return 0.82

        elif letter == "V":
            # Peace sign (index and middle spread)
            if index and middle and not ring and not pinky:
                if distances["index_middle"] > 0.05:
                    if landmarks[t.INDEX_TIP][1] < landmarks[t.WRIST][1]:
                        return 0.85

        elif letter == "W":
            # Three fingers spread
            if index and middle and ring and not pinky:
                if distances["index_middle"] > 0.04 and distances["middle_ring"] > 0.04:
                    return 0.84

        elif letter == "X":
            # Index finger hooked
            if not middle and not ring and not pinky:
                if angles[1] < 120 and angles[1] > 50:  # Partially bent
                    return 0.78

        elif letter == "Y":
            # Thumb and pinky extended (hang loose)
            if thumb and not index and not middle and not ring and pinky:
                return 0.90

        elif letter == "Z":
            # Index finger traces Z shape (motion required)
            # Static approximation
            if index and not middle and not ring and not pinky:
                return 0.60  # Low confidence for motion letter

        return 0.0

    def _angle_between_fingers(
        self,
        landmarks: List[Tuple[float, float, float]],
        tip1_idx: int,
        pivot_idx: int,
        tip2_idx: int,
    ) -> float:
        """Compute angle between two finger tips at pivot point."""
        a = np.array(landmarks[tip1_idx][:2])
        b = np.array(landmarks[pivot_idx][:2])
        c = np.array(landmarks[tip2_idx][:2])

        ba = a - b
        bc = c - b

        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        return angle

    def _smooth_letter(self, letter: str) -> str:
        """Temporal smoothing to reduce letter flickering."""
        self._history.append(letter)
        if len(self._history) > self.smoothing_window:
            self._history = self._history[-self.smoothing_window:]

        from collections import Counter
        counter = Counter(self._history)
        most_common, count = counter.most_common(1)[0]

        # Require majority agreement
        if count >= self.smoothing_window * 0.6:
            return most_common
        return letter

    def _auto_commit(self, letter: str):
        """Auto-commit letter to word buffer when stable."""
        if letter == self._stable_letter:
            self._stable_count += 1
        else:
            self._stable_letter = letter
            self._stable_count = 1

        now = time.time()
        # Commit when letter is stable for enough frames and cooldown passed
        if (
            self._stable_count >= self.smoothing_window
            and letter != self._last_committed
            and now - self._last_commit_time > self._commit_cooldown
        ):
            self.word_buffer.add_letter(letter)
            self._last_committed = letter
            self._last_commit_time = now

    def get_current_word(self) -> str:
        """Get the current word being formed."""
        return self.word_buffer.word

    def get_sentence(self) -> str:
        """Get the full sentence formed so far."""
        return self.word_buffer.get_display_text()

    def clear_buffer(self):
        """Clear word and sentence buffers."""
        self.word_buffer.clear()
        self._history.clear()
        self._stable_letter = None
        self._stable_count = 0
        self._last_committed = ""

    @property
    def supported_letters(self) -> str:
        return self.ASL_LETTERS
