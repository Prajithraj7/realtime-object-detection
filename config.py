"""
Configuration file for Real-Time Object Detection Application
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
SCREENSHOTS_DIR = OUTPUT_DIR / "screenshots"
VIDEOS_DIR = OUTPUT_DIR / "videos"

# Create directories if they don't exist
OUTPUT_DIR.mkdir(exist_ok=True)
SCREENSHOTS_DIR.mkdir(exist_ok=True)
VIDEOS_DIR.mkdir(exist_ok=True)

# Detection settings
DETECTION_CONFIG = {
    # Model settings
    "model_name": "yolov5s",  # yolov5s, yolov5m, yolov5l, yolov5x
    "model_source": "ultralytics/yolov5",  # Source for model download
    "confidence_threshold": 0.5,  # Minimum confidence for detections
    "iou_threshold": 0.45,  # Intersection over Union threshold for NMS
    
    # Device settings
    "device": "auto",  # auto, cpu, cuda
    "half_precision": False,  # Use half precision for faster inference
    
    # Input settings
    "input_size": 640,  # Input image size for YOLO
    "max_detections": 1000,  # Maximum number of detections per image
    
    # Video settings
    "default_fps": 30,
    "video_codec": "mp4v",
    "video_extension": ".mp4"
}

# Object categories and their colors (BGR format for OpenCV)
OBJECT_CATEGORIES = {
    "person": {
        "color": (0, 255, 0),  # Green
        "priority": 1,
        "description": "Human beings"
    },
    "traffic": {
        "color": (0, 0, 255),  # Red
        "priority": 2,
        "description": "Traffic signs and signals"
    },
    "vehicle": {
        "color": (255, 0, 255),  # Magenta
        "priority": 3,
        "description": "Vehicles and transportation"
    },
    "food": {
        "color": (255, 255, 0),  # Cyan
        "priority": 4,
        "description": "Food items and edibles"
    },
    "animal": {
        "color": (0, 255, 255),  # Yellow
        "priority": 5,
        "description": "Animals and pets"
    },
    "object": {
        "color": (255, 0, 0),  # Blue
        "priority": 6,
        "description": "General objects"
    },
    "default": {
        "color": (128, 128, 128),  # Gray
        "priority": 7,
        "description": "Uncategorized objects"
    }
}

# COCO class mappings to categories
CLASS_TO_CATEGORY = {
    # Person
    "person": "person",
    
    # Traffic signs and signals
    "stop sign": "traffic",
    "traffic light": "traffic",
    "parking meter": "traffic",
    
    # Vehicles
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "airplane": "vehicle",
    "train": "vehicle",
    "boat": "vehicle",
    
    # Food items
    "apple": "food",
    "banana": "food",
    "orange": "food",
    "broccoli": "food",
    "carrot": "food",
    "hot dog": "food",
    "pizza": "food",
    "donut": "food",
    "cake": "food",
    "sandwich": "food",
    
    # Animals
    "dog": "animal",
    "cat": "animal",
    "bird": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
    "bear": "animal",
    "zebra": "animal",
    "giraffe": "animal",
    
    # General objects (everything else)
    "book": "object",
    "laptop": "object",
    "cell phone": "object",
    "keyboard": "object",
    "mouse": "object",
    "remote": "object",
    "bottle": "object",
    "wine glass": "object",
    "cup": "object",
    "fork": "object",
    "knife": "object",
    "spoon": "object",
    "bowl": "object",
    "chair": "object",
    "couch": "object",
    "potted plant": "object",
    "bed": "object",
    "dining table": "object",
    "toilet": "object",
    "tv": "object",
    "microwave": "object",
    "oven": "object",
    "toaster": "object",
    "sink": "object",
    "refrigerator": "object",
    "clock": "object",
    "vase": "object",
    "scissors": "object",
    "teddy bear": "object",
    "hair drier": "object",
    "toothbrush": "object",
    "backpack": "object",
    "umbrella": "object",
    "handbag": "object",
    "tie": "object",
    "suitcase": "object",
    "frisbee": "object",
    "skis": "object",
    "snowboard": "object",
    "sports ball": "object",
    "kite": "object",
    "baseball bat": "object",
    "baseball glove": "object",
    "skateboard": "object",
    "surfboard": "object",
    "tennis racket": "object",
    "fire hydrant": "object",
    "bench": "object"
}

# UI settings
UI_CONFIG = {
    "window_title": "Real-Time Object Detection",
    "info_panel_height": 120,
    "info_panel_opacity": 0.7,
    "font_scale": 0.7,
    "font_thickness": 2,
    "bbox_thickness": 2,
    "label_padding": 5,
    "show_fps": True,
    "show_detection_count": True,
    "show_categories": True
}

# Keyboard controls
KEYBOARD_CONTROLS = {
    "quit": ord('q'),
    "screenshot": ord('s'),
    "console_output": ord('c'),
    "toggle_recording": ord('r'),
    "increase_confidence": ord('+'),
    "decrease_confidence": ord('-'),
    "toggle_fullscreen": ord('f')
}

# Performance settings
PERFORMANCE_CONFIG = {
    "fps_update_interval": 1.0,  # Update FPS display every N seconds
    "memory_cleanup_interval": 100,  # Clean up memory every N frames
    "max_queue_size": 10,  # Maximum size of detection queue
    "enable_profiling": False,  # Enable performance profiling
    "log_level": "INFO"  # DEBUG, INFO, WARNING, ERROR
}

# File paths
FILE_PATHS = {
    "default_output_video": VIDEOS_DIR / "detection_output.mp4",
    "screenshot_prefix": "screenshot_",
    "log_file": OUTPUT_DIR / "detection.log",
    "config_backup": OUTPUT_DIR / "config_backup.json"
}

# Model download settings
MODEL_CONFIG = {
    "cache_dir": BASE_DIR / "models",
    "download_timeout": 300,  # 5 minutes
    "retry_attempts": 3,
    "verify_ssl": True
}

# Create model cache directory
MODEL_CONFIG["cache_dir"].mkdir(exist_ok=True)

# Export settings for easy access
__all__ = [
    "DETECTION_CONFIG",
    "OBJECT_CATEGORIES", 
    "CLASS_TO_CATEGORY",
    "UI_CONFIG",
    "KEYBOARD_CONTROLS",
    "PERFORMANCE_CONFIG",
    "FILE_PATHS",
    "MODEL_CONFIG",
    "OUTPUT_DIR",
    "SCREENSHOTS_DIR", 
    "VIDEOS_DIR"
]
