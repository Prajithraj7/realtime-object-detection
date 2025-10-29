"""
Utility functions for Real-Time Object Detection Application
"""

import cv2
import numpy as np
import time
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

from config import (
    OBJECT_CATEGORIES, 
    CLASS_TO_CATEGORY, 
    UI_CONFIG, 
    FILE_PATHS,
    SCREENSHOTS_DIR
)

def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger("realtime_detection")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create file handler
    file_handler = logging.FileHandler(FILE_PATHS["log_file"])
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

def get_object_category(class_name: str) -> str:
    """
    Get category for an object class
    
    Args:
        class_name: Name of the detected object class
        
    Returns:
        Category name
    """
    return CLASS_TO_CATEGORY.get(class_name, "default")

def get_category_color(category: str) -> Tuple[int, int, int]:
    """
    Get color for a category
    
    Args:
        category: Category name
        
    Returns:
        BGR color tuple
    """
    return OBJECT_CATEGORIES.get(category, OBJECT_CATEGORIES["default"])["color"]

def draw_bounding_box(
    frame: np.ndarray, 
    bbox: List[int], 
    label: str, 
    confidence: float,
    category: str
) -> np.ndarray:
    """
    Draw bounding box with label on frame
    
    Args:
        frame: Input frame
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        label: Object label
        confidence: Detection confidence
        category: Object category
        
    Returns:
        Annotated frame
    """
    x1, y1, x2, y2 = bbox
    color = get_category_color(category)
    
    # Draw bounding box
    cv2.rectangle(
        frame, 
        (x1, y1), 
        (x2, y2), 
        color, 
        UI_CONFIG["bbox_thickness"]
    )
    
    # Prepare label text
    label_text = f"{label}: {confidence:.2f}"
    
    # Get text size
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = UI_CONFIG["font_scale"]
    thickness = UI_CONFIG["font_thickness"]
    
    (text_width, text_height), baseline = cv2.getTextSize(
        label_text, font, font_scale, thickness
    )
    
    # Draw label background
    label_y = y1 - UI_CONFIG["label_padding"]
    if label_y - text_height < 0:
        label_y = y2 + text_height + UI_CONFIG["label_padding"]
    
    cv2.rectangle(
        frame,
        (x1, label_y - text_height - baseline),
        (x1 + text_width, label_y + baseline),
        color,
        -1
    )
    
    # Draw label text
    cv2.putText(
        frame,
        label_text,
        (x1, label_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )
    
    return frame

def draw_info_panel(
    frame: np.ndarray, 
    detections: List[Dict], 
    fps: float,
    additional_info: Optional[Dict] = None
) -> np.ndarray:
    """
    Draw information panel on frame
    
    Args:
        frame: Input frame
        detections: List of detection results
        fps: Current FPS
        additional_info: Additional information to display
        
    Returns:
        Frame with info panel
    """
    height, width = frame.shape[:2]
    panel_height = UI_CONFIG["info_panel_height"]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(
        overlay, 
        (10, 10), 
        (width - 10, panel_height), 
        (0, 0, 0), 
        -1
    )
    
    # Blend overlay with frame
    cv2.addWeighted(
        overlay, 
        UI_CONFIG["info_panel_opacity"], 
        frame, 
        1 - UI_CONFIG["info_panel_opacity"], 
        0, 
        frame
    )
    
    # Add text information
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = UI_CONFIG["font_scale"]
    thickness = UI_CONFIG["font_thickness"]
    text_color = (255, 255, 255)
    
    y_offset = 35
    line_height = 25
    
    # FPS
    if UI_CONFIG["show_fps"]:
        cv2.putText(
            frame, 
            f"FPS: {fps:.1f}", 
            (20, y_offset), 
            font, 
            font_scale, 
            text_color, 
            thickness
        )
        y_offset += line_height
    
    # Detection count
    if UI_CONFIG["show_detection_count"]:
        cv2.putText(
            frame, 
            f"Objects Detected: {len(detections)}", 
            (20, y_offset), 
            font, 
            font_scale, 
            text_color, 
            thickness
        )
        y_offset += line_height
    
    # Categories
    if UI_CONFIG["show_categories"] and detections:
        categories = {}
        for det in detections:
            cat = det.get('category', 'default')
            categories[cat] = categories.get(cat, 0) + 1
        
        for cat, count in sorted(categories.items()):
            color = get_category_color(cat)
            cv2.putText(
                frame, 
                f"{cat.title()}: {count}", 
                (20, y_offset), 
                font, 
                font_scale * 0.8, 
                color, 
                thickness
            )
            y_offset += line_height - 5
    
    # Additional info
    if additional_info:
        for key, value in additional_info.items():
            cv2.putText(
                frame, 
                f"{key}: {value}", 
                (20, y_offset), 
                font, 
                font_scale * 0.8, 
                text_color, 
                thickness
            )
            y_offset += line_height - 5
    
    return frame

def save_screenshot(frame: np.ndarray, prefix: str = None) -> str:
    """
    Save screenshot of current frame
    
    Args:
        frame: Frame to save
        prefix: Optional prefix for filename
        
    Returns:
        Path to saved screenshot
    """
    if prefix is None:
        prefix = FILE_PATHS["screenshot_prefix"]
    
    timestamp = int(time.time())
    filename = f"{prefix}{timestamp}.jpg"
    filepath = SCREENSHOTS_DIR / filename
    
    success = cv2.imwrite(str(filepath), frame)
    if success:
        return str(filepath)
    else:
        raise Exception(f"Failed to save screenshot: {filepath}")

def resize_frame(frame: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
    """
    Resize frame while maintaining aspect ratio
    
    Args:
        frame: Input frame
        max_width: Maximum width
        max_height: Maximum height
        
    Returns:
        Resized frame
    """
    height, width = frame.shape[:2]
    
    # Calculate scaling factor
    scale_w = max_width / width
    scale_h = max_height / height
    scale = min(scale_w, scale_h, 1.0)  # Don't upscale
    
    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return frame

def enhance_frame(frame: np.ndarray, brightness: float = 1.0, contrast: float = 1.0) -> np.ndarray:
    """
    Enhance frame brightness and contrast
    
    Args:
        frame: Input frame
        brightness: Brightness multiplier (1.0 = no change)
        contrast: Contrast multiplier (1.0 = no change)
        
    Returns:
        Enhanced frame
    """
    # Apply brightness and contrast
    enhanced = cv2.convertScaleAbs(frame, alpha=contrast, beta=(brightness - 1.0) * 127)
    
    # Apply slight sharpening
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # Blend original and sharpened
    result = cv2.addWeighted(enhanced, 0.7, sharpened, 0.3, 0)
    
    return result

def calculate_fps(prev_time: float, frame_count: int) -> Tuple[float, float, int]:
    """
    Calculate current FPS
    
    Args:
        prev_time: Previous time measurement
        frame_count: Current frame count
        
    Returns:
        Tuple of (current_fps, current_time, new_frame_count)
    """
    current_time = time.time()
    fps = frame_count / (current_time - prev_time) if current_time > prev_time else 0
    return fps, current_time, frame_count

def validate_video_source(source) -> bool:
    """
    Validate video source
    
    Args:
        source: Video source (camera index or file path)
        
    Returns:
        True if valid, False otherwise
    """
    if isinstance(source, int):
        # Camera source
        cap = cv2.VideoCapture(source)
        is_valid = cap.isOpened()
        cap.release()
        return is_valid
    else:
        # File source
        return os.path.exists(source)

def get_video_properties(source) -> Dict:
    """
    Get video properties
    
    Args:
        source: Video source
        
    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        return {}
    
    properties = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS) or 30,
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC))
    }
    
    cap.release()
    return properties

def create_video_writer(output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """
    Create video writer
    
    Args:
        output_path: Output video path
        fps: Video FPS
        width: Video width
        height: Video height
        
    Returns:
        VideoWriter instance
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return writer

def cleanup_resources(cap: cv2.VideoCapture = None, writer: cv2.VideoWriter = None):
    """
    Clean up video resources
    
    Args:
        cap: VideoCapture instance
        writer: VideoWriter instance
    """
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

def print_detection_summary(detections: List[Dict]):
    """
    Print detection summary to console
    
    Args:
        detections: List of detection results
    """
    if not detections:
        print("No objects detected")
        return
    
    print(f"\nDetection Summary ({len(detections)} objects):")
    print("-" * 50)
    
    # Group by category
    categories = {}
    for det in detections:
        cat = det.get('category', 'default')
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(det)
    
    # Print by category
    for cat, dets in categories.items():
        color = get_category_color(cat)
        print(f"\n{cat.upper()} ({len(dets)} objects):")
        for det in dets:
            print(f"  - {det['class']}: {det['confidence']:.2f}")
    
    print("-" * 50)

# Export commonly used functions
__all__ = [
    "setup_logging",
    "get_object_category",
    "get_category_color", 
    "draw_bounding_box",
    "draw_info_panel",
    "save_screenshot",
    "resize_frame",
    "enhance_frame",
    "calculate_fps",
    "validate_video_source",
    "get_video_properties",
    "create_video_writer",
    "cleanup_resources",
    "print_detection_summary"
]
