"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Visualization Engine                        ║
║  Advanced rendering, overlays, and HUD drawing              ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import math
import time


class Theme:
    """Color themes for visualization."""

    THEMES = {
        "dark": {
            "primary": (0, 255, 136),
            "secondary": (255, 100, 0),
            "accent": (0, 200, 255),
            "danger": (0, 0, 255),
            "success": (0, 255, 0),
            "text": (255, 255, 255),
            "text_shadow": (0, 0, 0),
            "background": (30, 30, 30),
            "panel": (40, 40, 40),
        },
        "neon": {
            "primary": (0, 255, 0),
            "secondary": (255, 0, 255),
            "accent": (255, 255, 0),
            "danger": (0, 0, 255),
            "success": (0, 255, 128),
            "text": (255, 255, 255),
            "text_shadow": (0, 0, 0),
            "background": (10, 10, 10),
            "panel": (20, 20, 30),
        },
        "cyberpunk": {
            "primary": (255, 0, 128),
            "secondary": (0, 255, 255),
            "accent": (255, 200, 0),
            "danger": (0, 50, 255),
            "success": (0, 255, 100),
            "text": (255, 255, 255),
            "text_shadow": (50, 0, 50),
            "background": (15, 5, 25),
            "panel": (30, 10, 45),
        },
    }

    def __init__(self, theme_name: str = "dark"):
        self.colors = self.THEMES.get(theme_name, self.THEMES["dark"])

    def get(self, key: str) -> Tuple[int, int, int]:
        return self.colors.get(key, (255, 255, 255))


class VisualizationEngine:
    """Advanced rendering engine for overlays, HUDs, and annotations."""

    def __init__(self, theme: str = "dark"):
        self.theme = Theme(theme)
        self._animation_timer = time.time()

    def draw_rounded_rect(
        self,
        frame: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        radius: int = 15,
        thickness: int = -1,
        alpha: float = 1.0,
    ) -> np.ndarray:
        """Draw a rounded rectangle with optional transparency."""
        overlay = frame.copy()
        x1, y1 = pt1
        x2, y2 = pt2

        # Clamp radius
        r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

        # Draw filled rounded rectangle
        cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, thickness)
        cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, thickness)

        cv2.ellipse(overlay, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)

        if alpha < 1.0:
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            return frame
        return overlay

    def draw_glowing_text(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int] = None,
        font_scale: float = 0.7,
        thickness: int = 2,
        glow: bool = True,
    ) -> np.ndarray:
        """Draw text with a neon glow effect."""
        if color is None:
            color = self.theme.get("text")

        x, y = position
        font = cv2.FONT_HERSHEY_SIMPLEX

        if glow:
            # Shadow layers for glow effect
            shadow_color = self.theme.get("text_shadow")
            for offset in [3, 2, 1]:
                cv2.putText(
                    frame, text, (x + offset, y + offset),
                    font, font_scale, shadow_color, thickness + 2,
                    cv2.LINE_AA,
                )
            # Glow layer
            glow_color = tuple(min(255, int(c * 0.5)) for c in color)
            cv2.putText(
                frame, text, (x, y),
                font, font_scale, glow_color, thickness + 1,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame, text, (x, y),
            font, font_scale, color, thickness,
            cv2.LINE_AA,
        )
        return frame

    def draw_detection_box(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        label: str = "",
        confidence: float = 0.0,
        color: Tuple[int, int, int] = None,
        style: str = "modern",  # modern, classic, corners
    ) -> np.ndarray:
        """Draw styled detection bounding box."""
        if color is None:
            color = self.theme.get("primary")

        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        if style == "corners":
            frame = self._draw_corner_box(frame, (x1, y1, x2, y2), color)
        elif style == "modern":
            frame = self._draw_modern_box(frame, (x1, y1, x2, y2), color)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label
        if label:
            conf_text = f" {confidence:.0%}" if confidence > 0 else ""
            full_label = f"{label}{conf_text}"

            (tw, th), _ = cv2.getTextSize(
                full_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
            )

            # Label background
            frame = self.draw_rounded_rect(
                frame,
                (x1, y1 - th - 16),
                (x1 + tw + 16, y1),
                color,
                radius=8,
                alpha=0.85,
            )

            cv2.putText(
                frame, full_label, (x1 + 8, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA,
            )

        return frame

    def _draw_corner_box(
        self, frame: np.ndarray, bbox: Tuple, color: Tuple
    ) -> np.ndarray:
        """Draw futuristic corner-style bounding box."""
        x1, y1, x2, y2 = bbox
        corner_len = min(30, (x2 - x1) // 4, (y2 - y1) // 4)
        t = 3

        # Semi-transparent fill
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # Corners
        # Top-left
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t)

        return frame

    def _draw_modern_box(
        self, frame: np.ndarray, bbox: Tuple, color: Tuple
    ) -> np.ndarray:
        """Draw modern detection box with gradient top bar."""
        x1, y1, x2, y2 = bbox

        # Outer box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Animated scanning line
        elapsed = time.time() - self._animation_timer
        scan_y = y1 + int((elapsed * 100) % (y2 - y1))
        cv2.line(frame, (x1, scan_y), (x2, scan_y), color, 1)

        return frame

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float = 0,
        mode: str = "",
        detections: int = 0,
        extra_info: Dict[str, str] = None,
    ) -> np.ndarray:
        """Draw heads-up display with system metrics."""
        h, w = frame.shape[:2]

        # Top bar
        frame = self.draw_rounded_rect(
            frame, (10, 10), (350, 130),
            self.theme.get("panel"), radius=12, alpha=0.7,
        )

        # Title
        self.draw_glowing_text(
            frame, "VISIONAI PRO", (25, 38),
            self.theme.get("primary"), 0.7, 2,
        )

        # FPS
        fps_color = (
            self.theme.get("success") if fps >= 24
            else self.theme.get("danger")
        )
        self.draw_glowing_text(
            frame, f"FPS: {fps:.1f}", (25, 65),
            fps_color, 0.5, 1, glow=False,
        )

        # Mode
        if mode:
            self.draw_glowing_text(
                frame, f"Mode: {mode}", (25, 90),
                self.theme.get("accent"), 0.5, 1, glow=False,
            )

        # Detections
        self.draw_glowing_text(
            frame, f"Detections: {detections}", (25, 115),
            self.theme.get("secondary"), 0.5, 1, glow=False,
        )

        # Extra info panel (right side)
        if extra_info:
            panel_y = 10
            frame = self.draw_rounded_rect(
                frame, (w - 310, panel_y), (w - 10, panel_y + 30 + len(extra_info) * 28),
                self.theme.get("panel"), radius=12, alpha=0.7,
            )
            for i, (key, value) in enumerate(extra_info.items()):
                self.draw_glowing_text(
                    frame, f"{key}: {value}",
                    (w - 295, panel_y + 28 + i * 28),
                    self.theme.get("text"), 0.5, 1, glow=False,
                )

        return frame

    def draw_hand_landmarks(
        self,
        frame: np.ndarray,
        landmarks: List,
        connections: List[Tuple[int, int]],
        color: Tuple[int, int, int] = None,
        point_size: int = 5,
    ) -> np.ndarray:
        """Draw hand skeleton with glowing joints."""
        if color is None:
            color = self.theme.get("accent")

        h, w = frame.shape[:2]

        # Draw connections
        for start_idx, end_idx in connections:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                pt1 = (int(start[0] * w), int(start[1] * h))
                pt2 = (int(end[0] * w), int(end[1] * h))

                # Gradient line
                cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)

        # Draw joints
        for lm in landmarks:
            cx, cy = int(lm[0] * w), int(lm[1] * h)

            # Glow effect
            cv2.circle(frame, (cx, cy), point_size + 3, color, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), point_size, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), point_size - 2, color, -1, cv2.LINE_AA)

        return frame

    def draw_progress_bar(
        self,
        frame: np.ndarray,
        position: Tuple[int, int],
        width: int,
        progress: float,
        label: str = "",
        color: Tuple[int, int, int] = None,
    ) -> np.ndarray:
        """Draw animated progress bar."""
        if color is None:
            color = self.theme.get("primary")

        x, y = position
        bar_h = 20
        progress = max(0.0, min(1.0, progress))

        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + bar_h), (50, 50, 50), -1)

        # Fill
        fill_w = int(width * progress)
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + bar_h), color, -1)

        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + bar_h), color, 1)

        # Label
        if label:
            cv2.putText(
                frame, f"{label} {progress:.0%}",
                (x + 5, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                cv2.LINE_AA,
            )

        return frame

    def draw_status_indicator(
        self,
        frame: np.ndarray,
        position: Tuple[int, int],
        label: str,
        active: bool = True,
    ) -> np.ndarray:
        """Draw pulsing status indicator dot."""
        x, y = position
        color = self.theme.get("success") if active else self.theme.get("danger")

        # Pulsing effect
        pulse = abs(math.sin(time.time() * 3)) if active else 0.5
        radius = int(6 + pulse * 3)

        cv2.circle(frame, (x, y), radius + 2, color, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)

        cv2.putText(
            frame, label, (x + 15, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.theme.get("text"), 1,
            cv2.LINE_AA,
        )

        return frame
