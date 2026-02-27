"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Core Unit Tests                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import pytest
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestProductDetector:
    """Tests for product detection module."""

    def test_detection_dataclass(self):
        """Test Detection dataclass creation and properties."""
        from src.product_recognition.detector import Detection

        det = Detection(
            class_id=0,
            class_name="bottle",
            confidence=0.95,
            bbox=(100, 200, 300, 400),
        )

        assert det.class_name == "bottle"
        assert det.confidence == 0.95
        assert det.center == (200, 300)
        assert det.area == 40000

    def test_detector_initialization(self):
        """Test ProductDetector initializes without crash."""
        from src.product_recognition.detector import ProductDetector

        detector = ProductDetector(
            model_path="yolov8n.pt",
            confidence_threshold=0.5,
            feature_extractor="orb",
            use_gpu=False,
        )

        assert detector.confidence_threshold == 0.5
        assert detector._feature_extractor is not None

    def test_feature_extractor_types(self):
        """Test different feature extractors initialize correctly."""
        from src.product_recognition.detector import ProductDetector

        for ext_type in ["orb", "akaze", "brisk"]:
            detector = ProductDetector(
                feature_extractor=ext_type,
                use_gpu=False,
            )
            assert detector._feature_extractor is not None

    def test_nms_empty_list(self):
        """Test NMS with empty detection list."""
        from src.product_recognition.detector import ProductDetector

        detector = ProductDetector(use_gpu=False)
        result = detector._apply_nms([])
        assert result == []

    def test_nms_single_detection(self):
        """Test NMS with single detection passes through."""
        from src.product_recognition.detector import ProductDetector, Detection

        detector = ProductDetector(use_gpu=False)
        det = Detection(class_id=0, class_name="test", confidence=0.9, bbox=(0, 0, 100, 100))
        result = detector._apply_nms([det])
        assert len(result) == 1

    def test_detect_on_blank_frame(self):
        """Test detection on blank frame returns list."""
        from src.product_recognition.detector import ProductDetector

        detector = ProductDetector(use_gpu=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert isinstance(result, list)

    def test_extract_roi_features(self):
        """Test feature extraction from ROI."""
        from src.product_recognition.detector import ProductDetector

        detector = ProductDetector(use_gpu=False)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        features = detector.extract_roi_features(frame, (50, 50, 200, 200))
        assert len(features) > 0

    def test_register_and_list_products(self):
        """Test product registration."""
        from src.product_recognition.detector import ProductDetector

        detector = ProductDetector(use_gpu=False)
        template = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        detector.register_product("test_product", template)
        assert "test_product" in detector.registered_products


class TestProductDatabase:
    """Tests for product database manager."""

    def test_db_initialization(self):
        """Test database initializes correctly."""
        from src.product_recognition.product_db import ProductDatabase

        db = ProductDatabase("data/test_products.json")
        assert db.count == 0

    def test_product_entry(self):
        """Test ProductEntry dataclass."""
        from src.product_recognition.product_db import ProductEntry

        entry = ProductEntry(
            name="Test Product",
            category="Electronics",
            description="A test product",
        )
        assert entry.name == "Test Product"
        d = entry.to_dict()
        assert d["category"] == "Electronics"

    def test_search_empty(self):
        """Test search on empty database."""
        from src.product_recognition.product_db import ProductDatabase

        db = ProductDatabase("data/test_empty.json")
        results = db.search("laptop")
        assert len(results) == 0


class TestHandTracker:
    """Tests for hand tracking module."""

    def test_hand_data_namedtuple(self):
        """Test HandData creation."""
        from src.gesture_recognition.hand_tracker import HandData

        landmarks = [(0.5, 0.5, 0.0)] * 21
        pixel_landmarks = [(320, 240)] * 21

        hand = HandData(
            landmarks=landmarks,
            pixel_landmarks=pixel_landmarks,
            handedness="Right",
            confidence=0.95,
            bbox=(100, 100, 500, 400),
        )

        assert hand.handedness == "Right"
        assert len(hand.landmarks) == 21

    def test_tracker_connections(self):
        """Test hand tracker has correct connections."""
        from src.gesture_recognition.hand_tracker import HandTracker

        assert len(HandTracker.CONNECTIONS) > 0
        assert len(HandTracker.FINGER_TIPS) == 5

    def test_distance_computation(self):
        """Test distance calculation between landmarks."""
        from src.gesture_recognition.hand_tracker import HandTracker

        a = (0.0, 0.0, 0.0)
        b = (3.0, 4.0, 0.0)
        dist = HandTracker._distance(a, b)
        assert abs(dist - 5.0) < 0.001

    def test_angle_computation(self):
        """Test angle calculation at joint."""
        from src.gesture_recognition.hand_tracker import HandTracker

        a = (0.0, 1.0, 0.0)
        b = (0.0, 0.0, 0.0)
        c = (1.0, 0.0, 0.0)
        angle = HandTracker._compute_angle(a, b, c)
        assert abs(angle - 90.0) < 1.0


class TestGestureClassifier:
    """Tests for gesture classification."""

    def test_classifier_init(self):
        """Test classifier initialization."""
        from src.gesture_recognition.gesture_classifier import GestureClassifier

        gc = GestureClassifier()
        assert len(gc.available_gestures) >= 14
        assert gc.current_gesture is None

    def test_custom_action_mapping(self):
        """Test custom action mapping."""
        from src.gesture_recognition.gesture_classifier import GestureClassifier

        custom_actions = {"thumbs_up": "custom_action"}
        gc = GestureClassifier(action_mapping=custom_actions)
        assert gc.action_mapping["thumbs_up"] == "custom_action"

    def test_gesture_result_dataclass(self):
        """Test GestureResult creation."""
        from src.gesture_recognition.gesture_classifier import GestureResult

        result = GestureResult(
            gesture_name="thumbs_up",
            confidence=0.92,
            finger_states=[True, False, False, False, False],
            handedness="Right",
            timestamp=0.0,
            action="confirm",
        )
        assert result.gesture_name == "thumbs_up"
        assert result.action == "confirm"

    def test_history_reset(self):
        """Test history clearing."""
        from src.gesture_recognition.gesture_classifier import GestureClassifier

        gc = GestureClassifier()
        gc._history = ["thumbs_up", "peace", "fist"]
        gc.reset_history()
        assert len(gc._history) == 0


class TestSignLanguageDetector:
    """Tests for sign language detection."""

    def test_detector_init(self):
        """Test sign language detector initialization."""
        from src.sign_language.sign_detector import SignLanguageDetector

        sld = SignLanguageDetector(mode="asl")
        assert sld.mode == "asl"
        assert len(sld.supported_letters) == 26

    def test_word_buffer(self):
        """Test word buffer functionality."""
        from src.sign_language.sign_detector import WordBuffer

        buf = WordBuffer(letter_timeout=2.0)
        buf.add_letter("H")
        buf.add_letter("I")
        assert buf.word == "HI"

        buf.add_letter("SPACE")
        assert buf.sentence == "HI "
        assert buf.word == ""

    def test_word_buffer_delete(self):
        """Test word buffer delete functionality."""
        from src.sign_language.sign_detector import WordBuffer

        buf = WordBuffer()
        buf.add_letter("A")
        buf.add_letter("B")
        buf.add_letter("C")
        buf.add_letter("DELETE")
        assert buf.word == "AB"

    def test_word_buffer_clear(self):
        """Test word buffer clear."""
        from src.sign_language.sign_detector import WordBuffer

        buf = WordBuffer()
        buf.add_letter("T")
        buf.add_letter("E")
        buf.clear()
        assert buf.word == ""
        assert buf.sentence == ""

    def test_sign_result_dataclass(self):
        """Test SignResult creation."""
        from src.sign_language.sign_detector import SignResult

        result = SignResult(
            letter="A",
            confidence=0.88,
            handedness="Right",
            timestamp=0.0,
        )
        assert result.letter == "A"


class TestVisualizationEngine:
    """Tests for visualization module."""

    def test_theme_loading(self):
        """Test theme initialization."""
        from src.utils.visualization import Theme

        for theme_name in ["dark", "neon", "cyberpunk"]:
            theme = Theme(theme_name)
            assert theme.get("primary") is not None
            assert len(theme.get("primary")) == 3

    def test_theme_fallback(self):
        """Test invalid theme falls back to dark."""
        from src.utils.visualization import Theme

        theme = Theme("nonexistent")
        assert theme.get("primary") == (0, 255, 136)  # Dark theme primary

    def test_viz_engine_init(self):
        """Test VisualizationEngine initialization."""
        from src.utils.visualization import VisualizationEngine

        viz = VisualizationEngine("neon")
        assert viz.theme is not None

    def test_draw_on_frame(self):
        """Test drawing on a frame doesn't crash."""
        from src.utils.visualization import VisualizationEngine

        viz = VisualizationEngine()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Test various drawing methods
        frame = viz.draw_glowing_text(frame, "Test", (50, 50))
        frame = viz.draw_detection_box(frame, (50, 50, 200, 200), "test", 0.9)
        frame = viz.draw_hud(frame, fps=30, mode="test", detections=5)
        frame = viz.draw_progress_bar(frame, (10, 400), 200, 0.75, "Loading")

        assert frame.shape == (480, 640, 3)


class TestCameraManager:
    """Tests for camera manager."""

    def test_camera_properties(self):
        """Test camera manager properties."""
        from src.utils.camera import CameraManager

        cam = CameraManager(
            device_id=0,
            width=640,
            height=480,
            fps=30,
        )
        assert cam.width == 640
        assert cam.height == 480
        assert cam.fps == 30
        assert cam.is_running is False


class TestOverlayManager:
    """Tests for overlay manager."""

    def test_overlay_init(self):
        """Test overlay manager initialization."""
        from src.ui.overlay import OverlayManager

        overlay = OverlayManager(theme="dark")
        assert len(overlay.MODES) == 4

    def test_notifications(self):
        """Test notification system."""
        from src.ui.overlay import OverlayManager

        overlay = OverlayManager()
        overlay.add_notification("Test message", "info")
        assert len(overlay._notification_queue) == 1

    def test_help_toggle(self):
        """Test help overlay toggle."""
        from src.ui.overlay import OverlayManager

        overlay = OverlayManager()
        assert overlay._show_help is False
        overlay.toggle_help()
        assert overlay._show_help is True
        overlay.toggle_help()
        assert overlay._show_help is False

    def test_render_on_frame(self):
        """Test rendering overlays on a frame."""
        from src.ui.overlay import OverlayManager

        overlay = OverlayManager()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        frame = overlay.render_mode_selector(frame, "all")
        frame = overlay.render_notifications(frame)
        frame = overlay.render_status_bar(
            frame, {"Product": True, "Gesture": False, "Sign": True}
        )

        assert frame.shape == (720, 1280, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
