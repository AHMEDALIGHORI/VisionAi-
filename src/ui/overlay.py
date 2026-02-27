"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - UI Overlay System                           ║
║  Interactive HUD, mode selector, and status panels          ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import math

from ..utils.visualization import VisualizationEngine


class OverlayManager:
    """
    Manages the full-screen overlay UI including:
    - Mode selector panel
    - Detection results panel
    - Sign language text display
    - Gesture action feedback
    - System status indicators
    - Help overlay
    """

    MODES = {
        "1": "Product Detection",
        "2": "Gesture Recognition",
        "3": "Sign Language",
        "4": "All Modes",
    }

    def __init__(self, theme: str = "dark"):
        self.viz = VisualizationEngine(theme)
        self._show_help = False
        self._notification_queue: List[Dict] = []
        self._notification_duration = 3.0
        self._animation_phase = 0.0
        # Button regions for mouse click detection: list of (x1, y1, x2, y2, mode_key)
        self._mode_button_regions: List[Tuple[int, int, int, int, str]] = []

    def render_mode_selector(
        self, frame: np.ndarray, current_mode: str
    ) -> np.ndarray:
        """Render mode selection panel at bottom (clickable)."""
        h, w = frame.shape[:2]

        # Bottom bar
        bar_h = 50
        frame = self.viz.draw_rounded_rect(
            frame,
            (10, h - bar_h - 10),
            (w - 10, h - 10),
            self.viz.theme.get("panel"),
            radius=12,
            alpha=0.75,
        )

        # Mode buttons - store regions for click detection
        self._mode_button_regions = []
        mode_map = {
            "1": "product",
            "2": "gesture",
            "3": "sign_language",
            "4": "all",
        }
        btn_w = (w - 40) // len(self.MODES)
        for i, (key, mode_name) in enumerate(self.MODES.items()):
            x = 20 + i * btn_w
            y = h - bar_h - 2

            # Store clickable region: (x1, y1, x2, y2, mode_key)
            self._mode_button_regions.append(
                (x, y + 5, x + btn_w - 10, y + bar_h - 5, mode_map.get(key, "all"))
            )

            is_active = mode_name.lower().replace(" ", "_") == current_mode.lower().replace(" ", "_")
            if mode_map.get(key, "") in current_mode.lower():
                is_active = True

            color = (
                self.viz.theme.get("primary") if is_active
                else self.viz.theme.get("text")
            )

            # Active indicator
            if is_active:
                frame = self.viz.draw_rounded_rect(
                    frame,
                    (x, y + 5),
                    (x + btn_w - 10, y + bar_h - 5),
                    self.viz.theme.get("primary"),
                    radius=8,
                    alpha=0.3,
                )

            self.viz.draw_glowing_text(
                frame,
                f"[{key}] {mode_name}",
                (x + 10, y + 32),
                color,
                0.45,
                1,
                glow=is_active,
            )

        return frame

    def get_clicked_mode(self, x: int, y: int) -> Optional[str]:
        """Check if a mouse click (x, y) falls on a mode button.
        Returns the mode string (e.g. 'product', 'gesture', 'sign_language', 'all')
        or None if no button was clicked.
        """
        for (x1, y1, x2, y2, mode) in self._mode_button_regions:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return mode
        return None

    def render_detection_panel(
        self,
        frame: np.ndarray,
        detections: List[Dict],
    ) -> np.ndarray:
        """Render detection results panel on the left side."""
        if not detections:
            return frame

        h, w = frame.shape[:2]
        panel_w = 280
        panel_h = min(50 + len(detections) * 35, h - 200)

        frame = self.viz.draw_rounded_rect(
            frame,
            (10, 150),
            (10 + panel_w, 150 + panel_h),
            self.viz.theme.get("panel"),
            radius=12,
            alpha=0.75,
        )

        # Header
        self.viz.draw_glowing_text(
            frame,
            f"DETECTIONS ({len(detections)})",
            (25, 180),
            self.viz.theme.get("accent"),
            0.55,
            1,
        )

        # List items
        for i, det in enumerate(detections[:10]):  # Max 10 entries
            y = 205 + i * 35
            name = det.get("name", "Unknown")
            conf = det.get("confidence", 0)

            # Confidence bar
            bar_w = 80
            bar_x = 200
            fill = int(bar_w * conf)

            cv2.rectangle(frame, (bar_x, y - 10), (bar_x + bar_w, y + 2), (50, 50, 50), -1)
            cv2.rectangle(frame, (bar_x, y - 10), (bar_x + fill, y + 2),
                          self.viz.theme.get("primary"), -1)

            self.viz.draw_glowing_text(
                frame,
                f"{name[:18]}",
                (25, y),
                self.viz.theme.get("text"),
                0.42,
                1,
                glow=False,
            )

        return frame

    def render_gesture_feedback(
        self,
        frame: np.ndarray,
        gesture: Optional[str] = None,
        action: Optional[str] = None,
        confidence: float = 0.0,
    ) -> np.ndarray:
        """Render gesture recognition feedback."""
        if not gesture:
            return frame

        h, w = frame.shape[:2]

        # Gesture display bubble
        frame = self.viz.draw_rounded_rect(
            frame,
            (w // 2 - 150, 140),
            (w // 2 + 150, 210),
            self.viz.theme.get("panel"),
            radius=15,
            alpha=0.8,
        )

        # Gesture icon/emoji text
        gesture_icons = {
            "thumbs_up": "THUMBS UP",
            "thumbs_down": "THUMBS DOWN",
            "peace": "PEACE",
            "fist": "FIST",
            "open_palm": "OPEN PALM",
            "pointing": "POINTING",
            "ok_sign": "OK",
            "rock": "ROCK",
            "call_me": "CALL ME",
            "pinch": "PINCH",
            "love": "LOVE",
        }

        icon_text = gesture_icons.get(gesture, gesture.upper())

        self.viz.draw_glowing_text(
            frame,
            icon_text,
            (w // 2 - 80, 175),
            self.viz.theme.get("primary"),
            0.8,
            2,
        )

        # Action text
        if action:
            self.viz.draw_glowing_text(
                frame,
                f"Action: {action}",
                (w // 2 - 80, 200),
                self.viz.theme.get("accent"),
                0.45,
                1,
                glow=False,
            )

        return frame

    def render_sign_language_display(
        self,
        frame: np.ndarray,
        current_letter: Optional[str] = None,
        word: str = "",
        sentence: str = "",
        confidence: float = 0.0,
    ) -> np.ndarray:
        """Render sign language recognition display."""
        h, w = frame.shape[:2]

        # ── Current letter display ──
        if current_letter:
            # Large letter display
            frame = self.viz.draw_rounded_rect(
                frame,
                (w - 120, 150),
                (w - 20, 260),
                self.viz.theme.get("panel"),
                radius=15,
                alpha=0.85,
            )

            # Animated pulsing letter
            pulse = abs(math.sin(time.time() * 2))
            scale = 2.0 + pulse * 0.3

            self.viz.draw_glowing_text(
                frame,
                current_letter,
                (w - 95, 230),
                self.viz.theme.get("primary"),
                scale,
                3,
            )

            # Confidence bar under letter
            self.viz.draw_progress_bar(
                frame,
                (w - 115, 245),
                90,
                confidence,
                "",
                self.viz.theme.get("accent"),
            )

        # ── Word/Sentence display ──
        display_text = sentence + word
        if display_text:
            text_panel_w = min(len(display_text) * 20 + 40, w - 40)

            frame = self.viz.draw_rounded_rect(
                frame,
                (w // 2 - text_panel_w // 2, h - 120),
                (w // 2 + text_panel_w // 2, h - 70),
                self.viz.theme.get("panel"),
                radius=12,
                alpha=0.85,
            )

            # Blinking cursor
            cursor = "|" if int(time.time() * 2) % 2 == 0 else " "

            self.viz.draw_glowing_text(
                frame,
                display_text + cursor,
                (w // 2 - text_panel_w // 2 + 15, h - 85),
                self.viz.theme.get("text"),
                0.7,
                2,
            )

        return frame

    def render_help_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Render help screen overlay."""
        if not self._show_help:
            return frame

        h, w = frame.shape[:2]

        # Dim background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Help panel
        frame = self.viz.draw_rounded_rect(
            frame,
            (w // 2 - 250, h // 2 - 220),
            (w // 2 + 250, h // 2 + 220),
            self.viz.theme.get("panel"),
            radius=20,
            alpha=0.95,
        )

        # Title
        self.viz.draw_glowing_text(
            frame, "VISIONAI PRO - CONTROLS",
            (w // 2 - 180, h // 2 - 185),
            self.viz.theme.get("primary"), 0.7, 2,
        )

        controls = [
            ("[1]  Product Detection Mode", self.viz.theme.get("text")),
            ("[2]  Gesture Recognition Mode", self.viz.theme.get("text")),
            ("[3]  Sign Language Mode", self.viz.theme.get("text")),
            ("[4]  All Modes Active", self.viz.theme.get("text")),
            ("", (0, 0, 0)),
            ("[H]  Toggle Help", self.viz.theme.get("accent")),
            ("[T]  Change Theme", self.viz.theme.get("accent")),
            ("[S]  Screenshot", self.viz.theme.get("accent")),
            ("[C]  Clear Sign Buffer", self.viz.theme.get("accent")),
            ("[R]  Register Product", self.viz.theme.get("accent")),
            ("[Q/ESC]  Quit", self.viz.theme.get("danger")),
        ]

        for i, (text, color) in enumerate(controls):
            if text:
                self.viz.draw_glowing_text(
                    frame, text,
                    (w // 2 - 200, h // 2 - 140 + i * 33),
                    color, 0.5, 1, glow=False,
                )

        return frame

    def add_notification(self, message: str, type: str = "info"):
        """Add a notification to the queue."""
        color_map = {
            "info": "accent",
            "success": "success",
            "warning": "secondary",
            "error": "danger",
        }
        self._notification_queue.append({
            "message": message,
            "type": type,
            "color_key": color_map.get(type, "text"),
            "time": time.time(),
        })

    def render_notifications(self, frame: np.ndarray) -> np.ndarray:
        """Render notification toasts."""
        h, w = frame.shape[:2]
        now = time.time()

        # Remove expired notifications
        self._notification_queue = [
            n for n in self._notification_queue
            if now - n["time"] < self._notification_duration
        ]

        for i, notif in enumerate(self._notification_queue[-3:]):
            alpha = 1.0 - (now - notif["time"]) / self._notification_duration
            y = 150 + i * 45

            frame = self.viz.draw_rounded_rect(
                frame,
                (w - 350, y),
                (w - 10, y + 38),
                self.viz.theme.get("panel"),
                radius=10,
                alpha=0.8 * alpha,
            )

            self.viz.draw_glowing_text(
                frame,
                notif["message"][:35],
                (w - 340, y + 25),
                self.viz.theme.get(notif["color_key"]),
                0.45,
                1,
                glow=False,
            )

        return frame

    def render_status_bar(
        self,
        frame: np.ndarray,
        modules_active: Dict[str, bool],
    ) -> np.ndarray:
        """Render module status indicators."""
        h, w = frame.shape[:2]

        x_start = 370
        y = 25

        for module_name, active in modules_active.items():
            frame = self.viz.draw_status_indicator(
                frame, (x_start, y), module_name, active
            )
            x_start += len(module_name) * 9 + 35

        return frame

    def toggle_help(self):
        self._show_help = not self._show_help
