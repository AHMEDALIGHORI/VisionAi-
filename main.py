"""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║    ██╗   ██╗██╗███████╗██╗ ██████╗ ███╗   ██╗ █████╗ ██╗            ║
║    ██║   ██║██║██╔════╝██║██╔═══██╗████╗  ██║██╔══██╗██║            ║
║    ██║   ██║██║███████╗██║██║   ██║██╔██╗ ██║███████║██║            ║
║    ╚██╗ ██╔╝██║╚════██║██║██║   ██║██║╚██╗██║██╔══██║██║            ║
║     ╚████╔╝ ██║███████║██║╚██████╔╝██║ ╚████║██║  ██║██║            ║
║      ╚═══╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝            ║
║                         PRO v2.0                                     ║
║  Product Recognition | Gesture Control | Sign Language Detection     ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝

Main Application Entry Point
"""

import cv2
import sys
import time
import yaml
import argparse
import numpy as np
from pathlib import Path
from loguru import logger

# ── Project imports ──
from src.utils.camera import CameraManager
from src.utils.visualization import VisualizationEngine
from src.utils.app_logger import setup_logger
from src.product_recognition.detector import ProductDetector
from src.product_recognition.product_db import ProductDatabase
from src.gesture_recognition.hand_tracker import HandTracker
from src.gesture_recognition.gesture_classifier import GestureClassifier
from src.sign_language.sign_detector import SignLanguageDetector
from src.ui.overlay import OverlayManager


class VisionAIPro:
    """
    ╔═══════════════════════════════════════════════╗
    ║  VisionAI Pro - Main Application Controller   ║
    ╠═══════════════════════════════════════════════╣
    ║  Modes:                                       ║
    ║  [1] Product Detection & Recognition          ║
    ║  [2] Finger Gesture Recognition               ║
    ║  [3] Sign Language (ASL) Detection            ║
    ║  [4] All Modes Combined                       ║
    ╚═══════════════════════════════════════════════╝
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self._setup_logging()

        logger.info("=" * 60)
        logger.info("  VisionAI Pro v2.0 - Starting Up")
        logger.info("=" * 60)

        # ── Current state ──
        self.current_mode = "all"  # product, gesture, sign_language, all
        self.running = False
        self._pending_mode = None  # Set by mouse click callback

        # ── Initialize modules ──
        self._init_camera()
        self._init_product_detection()
        self._init_gesture_recognition()
        self._init_sign_language()
        self._init_ui()

        logger.info("All modules initialized successfully!")

    def _load_config(self, path: str) -> dict:
        """Load YAML configuration."""
        config_path = Path(path)
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                return yaml.safe_load(f)
        else:
            logger.warning(f"Config not found: {path}. Using defaults.")
            return {}

    def _setup_logging(self):
        """Configure application logging."""
        log_level = self.config.get("app", {}).get("log_level", "INFO")
        setup_logger(log_level)

    def _init_camera(self):
        """Initialize camera manager."""
        cam_cfg = self.config.get("camera", {})
        self.camera = CameraManager(
            device_id=cam_cfg.get("device_id", 0),
            width=cam_cfg.get("width", 1280),
            height=cam_cfg.get("height", 720),
            fps=cam_cfg.get("fps", 30),
            flip_horizontal=cam_cfg.get("flip_horizontal", True),
            use_threading=self.config.get("performance", {}).get("threading", True),
        )

    def _init_product_detection(self):
        """Initialize product detection module."""
        prod_cfg = self.config.get("product_recognition", {})

        self.product_detector = ProductDetector(
            model_path=prod_cfg.get("model", "yolov8n.pt"),
            confidence_threshold=prod_cfg.get("confidence_threshold", 0.45),
            nms_threshold=prod_cfg.get("nms_threshold", 0.5),
            feature_extractor=prod_cfg.get("feature_extractor", "orb"),
            use_gpu=self.config.get("performance", {}).get("use_gpu", True),
        )

        self.product_db = ProductDatabase(
            db_path=prod_cfg.get("database_path", "data/products.json"),
        )

        logger.info(f"Product detector ready ({self.product_db.count} products in DB)")

    def _init_gesture_recognition(self):
        """Initialize gesture recognition module."""
        gest_cfg = self.config.get("gesture_recognition", {})

        self.hand_tracker = HandTracker(
            max_num_hands=gest_cfg.get("max_num_hands", 2),
            model_complexity=gest_cfg.get("model_complexity", 1),
            min_detection_confidence=gest_cfg.get("min_detection_confidence", 0.7),
            min_tracking_confidence=gest_cfg.get("min_tracking_confidence", 0.5),
        )

        action_mapping = gest_cfg.get("action_mapping", {})
        self.gesture_classifier = GestureClassifier(
            action_mapping=action_mapping if action_mapping else None,
            min_confidence=0.6,
        )

        logger.info(
            f"Gesture recognizer ready "
            f"({len(self.gesture_classifier.available_gestures)} gestures)"
        )

    def _init_sign_language(self):
        """Initialize sign language detection module."""
        sign_cfg = self.config.get("sign_language", {})

        self.sign_detector = SignLanguageDetector(
            mode=sign_cfg.get("mode", "asl"),
            min_confidence=sign_cfg.get("min_confidence", 0.6),
            word_timeout=sign_cfg.get("word_timeout_ms", 2000) / 1000.0,
        )

        logger.info(f"Sign language detector ready (mode={sign_cfg.get('mode', 'asl').upper()})")

    def _init_ui(self):
        """Initialize UI overlay manager."""
        viz_cfg = self.config.get("visualization", {})
        theme = viz_cfg.get("theme", "dark")

        self.overlay = OverlayManager(theme=theme)
        self.viz = VisualizationEngine(theme=theme)

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse click events on the OpenCV window."""
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_mode = self.overlay.get_clicked_mode(x, y)
            if clicked_mode:
                self._pending_mode = clicked_mode

    def run(self):
        """Main application loop."""
        if not self.camera.start():
            logger.error("Failed to start camera. Exiting.")
            return

        self.running = True
        self.overlay.add_notification("VisionAI Pro Started!", "success")

        # Register mouse callback for clickable mode buttons
        cv2.namedWindow("VisionAI Pro")
        cv2.setMouseCallback("VisionAI Pro", self._mouse_callback)

        logger.info("Application running. Press 'H' for help, 'Q' to quit.")
        logger.info("Click mode buttons at the bottom bar to switch modes.")

        frame_count = 0
        process_every_n = self.config.get("performance", {}).get("frame_skip", 0) + 1

        try:
            while self.running:
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                frame_count += 1
                process_this_frame = (frame_count % process_every_n == 0)

                # ── Process frame based on mode ──
                detections = []
                gesture_result = None
                sign_result = None
                hands = []

                if process_this_frame:
                    if self.current_mode in ("product", "all"):
                        detections = self._process_product_detection(frame)

                    if self.current_mode in ("gesture", "sign_language", "all"):
                        hands = self.hand_tracker.process(frame)

                        if self.current_mode in ("gesture", "all"):
                            gesture_result = self._process_gesture(hands)

                        if self.current_mode in ("sign_language", "all"):
                            sign_result = self._process_sign_language(hands)

                # ── Render overlays ──
                frame = self._render_frame(
                    frame, detections, hands, gesture_result, sign_result
                )

                # ── Display ──
                cv2.imshow("VisionAI Pro", frame)

                # ── Handle mouse click mode switch ──
                if self._pending_mode:
                    mode_names = {
                        "product": "Product Detection",
                        "gesture": "Gesture Recognition",
                        "sign_language": "Sign Language",
                        "all": "All Active",
                    }
                    self.current_mode = self._pending_mode
                    display = mode_names.get(self._pending_mode, self._pending_mode)
                    self.overlay.add_notification(f"Mode: {display}", "info")
                    logger.info(f"Switched to {display} mode (click)")
                    self._pending_mode = None

                # ── Handle input ──
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_input(key, frame):
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._cleanup()

    def _process_product_detection(self, frame: np.ndarray) -> list:
        """Run product detection pipeline."""
        detections = self.product_detector.detect(frame)

        # Also try to match against registered products
        if self.product_db.count > 0:
            match = self.product_detector.identify_product(frame)
            if match:
                name, score, homography = match
                product = self.product_db.get_product(name)
                if product:
                    logger.debug(f"Product matched: {name} (score={score:.2f})")

        return detections

    def _process_gesture(self, hands: list) -> dict:
        """Run gesture classification on detected hands."""
        for hand in hands:
            result = self.gesture_classifier.classify(hand, self.hand_tracker)
            if result:
                return result
        return None

    def _process_sign_language(self, hands: list) -> dict:
        """Run sign language detection on detected hands."""
        for hand in hands:
            result = self.sign_detector.detect(hand, self.hand_tracker)
            if result:
                return result
        return None

    def _render_frame(
        self,
        frame: np.ndarray,
        detections: list,
        hands: list,
        gesture_result,
        sign_result,
    ) -> np.ndarray:
        """Compose all visual overlays onto the frame."""

        # ── Product detection boxes ──
        if detections:
            for det in detections:
                frame = self.viz.draw_detection_box(
                    frame,
                    det.bbox,
                    det.class_name,
                    det.confidence,
                    style="corners",
                )

        # ── Hand landmarks ──
        if hands:
            for hand in hands:
                frame = self.viz.draw_hand_landmarks(
                    frame,
                    hand.landmarks,
                    HandTracker.CONNECTIONS,
                )

        # ── Gesture feedback ──
        if gesture_result:
            frame = self.overlay.render_gesture_feedback(
                frame,
                gesture_result.gesture_name,
                gesture_result.action,
                gesture_result.confidence,
            )

        # ── Sign language display ──
        if sign_result or self.current_mode in ("sign_language", "all"):
            current_letter = sign_result.letter if sign_result else None
            confidence = sign_result.confidence if sign_result else 0.0

            frame = self.overlay.render_sign_language_display(
                frame,
                current_letter=current_letter,
                word=self.sign_detector.get_current_word(),
                sentence=self.sign_detector.get_sentence(),
                confidence=confidence,
            )

        # ── Detection panel ──
        if detections:
            det_list = [
                {"name": d.class_name, "confidence": d.confidence}
                for d in detections
            ]
            frame = self.overlay.render_detection_panel(frame, det_list)

        # ── HUD ──
        mode_display = self.current_mode.replace("_", " ").title()
        frame = self.viz.draw_hud(
            frame,
            fps=self.camera.current_fps,
            mode=mode_display,
            detections=len(detections),
        )

        # ── Module status ──
        modules = {
            "Product": self.current_mode in ("product", "all"),
            "Gesture": self.current_mode in ("gesture", "all"),
            "Sign": self.current_mode in ("sign_language", "all"),
        }
        frame = self.overlay.render_status_bar(frame, modules)

        # ── Mode selector bar ──
        frame = self.overlay.render_mode_selector(frame, self.current_mode)

        # ── Notifications ──
        frame = self.overlay.render_notifications(frame)

        # ── Help overlay ──
        frame = self.overlay.render_help_overlay(frame)

        return frame

    def _handle_input(self, key: int, frame: np.ndarray) -> bool:
        """Handle keyboard input. Returns False to quit."""

        if key == ord("q") or key == 27:  # Q or ESC
            logger.info("Quit requested.")
            return False

        elif key == ord("1"):
            self.current_mode = "product"
            self.overlay.add_notification("Mode: Product Detection", "info")
            logger.info("Switched to Product Detection mode")

        elif key == ord("2"):
            self.current_mode = "gesture"
            self.overlay.add_notification("Mode: Gesture Recognition", "info")
            logger.info("Switched to Gesture Recognition mode")

        elif key == ord("3"):
            self.current_mode = "sign_language"
            self.overlay.add_notification("Mode: Sign Language", "info")
            logger.info("Switched to Sign Language mode")

        elif key == ord("4"):
            self.current_mode = "all"
            self.overlay.add_notification("Mode: All Active", "info")
            logger.info("Switched to All Modes")

        elif key == ord("h") or key == ord("H"):
            self.overlay.toggle_help()

        elif key == ord("s") or key == ord("S"):
            self._take_screenshot(frame)

        elif key == ord("c") or key == ord("C"):
            self.sign_detector.clear_buffer()
            self.overlay.add_notification("Sign buffer cleared", "info")

        elif key == ord("r") or key == ord("R"):
            self._register_product_interactive(frame)

        elif key == ord("t") or key == ord("T"):
            self._cycle_theme()

        return True

    def _take_screenshot(self, frame: np.ndarray):
        """Save a screenshot."""
        screenshots_dir = Path("screenshots")
        screenshots_dir.mkdir(exist_ok=True)

        filename = f"visionai_{int(time.time())}.jpg"
        path = str(screenshots_dir / filename)
        cv2.imwrite(path, frame)

        self.overlay.add_notification(f"Screenshot: {filename}", "success")
        logger.info(f"Screenshot saved: {path}")

    def _register_product_interactive(self, frame: np.ndarray):
        """Register a product from current frame."""
        detections = self.product_detector.detect(frame)
        if detections:
            det = detections[0]  # Take first detection
            roi = frame[det.bbox[1]:det.bbox[3], det.bbox[0]:det.bbox[2]]

            name = f"product_{int(time.time())}"
            self.product_db.add_product(
                name=name,
                category=det.class_name,
                templates=[roi],
            )
            self.product_detector.register_product(name, roi)

            self.overlay.add_notification(f"Product registered: {name}", "success")
        else:
            self.overlay.add_notification("No product detected to register", "warning")

    def _cycle_theme(self):
        """Cycle through available themes."""
        themes = ["dark", "neon", "cyberpunk"]
        current = getattr(self.viz.theme, "name", "dark")

        try:
            idx = themes.index(current)
            next_theme = themes[(idx + 1) % len(themes)]
        except ValueError:
            next_theme = themes[0]

        self.viz = VisualizationEngine(next_theme)
        self.overlay = OverlayManager(next_theme)
        self.overlay.add_notification(f"Theme: {next_theme}", "info")

    def _cleanup(self):
        """Release all resources."""
        logger.info("Cleaning up resources...")
        self.camera.stop()
        self.hand_tracker.release()
        cv2.destroyAllWindows()
        logger.info("VisionAI Pro shutdown complete.")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="VisionAI Pro - Advanced Computer Vision System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
╔══════════════════════════════════════════════════════════════╗
║  Examples:                                                   ║
║    python main.py                    # Default settings      ║
║    python main.py --mode gesture     # Gesture mode only     ║
║    python main.py --camera 1         # Use camera 1          ║
║    python main.py --theme cyberpunk  # Cyberpunk theme       ║
╚══════════════════════════════════════════════════════════════╝
        """,
    )

    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["product", "gesture", "sign_language", "all"],
        help="Initial operating mode",
    )
    parser.add_argument(
        "--camera", type=int, default=None,
        help="Camera device ID",
    )
    parser.add_argument(
        "--theme", type=str, default=None,
        choices=["dark", "neon", "cyberpunk"],
        help="UI theme",
    )
    parser.add_argument(
        "--width", type=int, default=None,
        help="Camera width",
    )
    parser.add_argument(
        "--height", type=int, default=None,
        help="Camera height",
    )

    return parser.parse_args()


def main():
    """Application entry point."""
    args = parse_args()

    # Load and override config with CLI args
    app = VisionAIPro(config_path=args.config)

    if args.mode:
        app.current_mode = args.mode
    if args.camera is not None:
        app.camera.device_id = args.camera
    if args.theme:
        app._cycle_theme()

    app.run()


if __name__ == "__main__":
    main()
