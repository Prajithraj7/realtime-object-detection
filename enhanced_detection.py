import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse
import time
import os
import threading
from queue import Queue

class EnhancedRealTimeDetector:
    def __init__(self, confidence_threshold=0.4, device='auto', model_size='medium'):
        """
        Initialize the enhanced real-time object detector
        
        Args:
            confidence_threshold (float): Minimum confidence for detections
            device (str): Device to run on ('cpu', 'cuda', or 'auto')
            model_size (str): Model size ('nano', 'small', 'medium', 'large')
        """
        self.confidence_threshold = confidence_threshold
        self.model_size = model_size
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load enhanced model
        self.model = self.load_enhanced_model()
        
        # Enhanced COCO class names with more detailed categories
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Enhanced colors for better visibility
        self.colors = {
            'person': (0, 255, 0),      # Bright Green
            'traffic': (0, 0, 255),      # Bright Red
            'vehicle': (255, 0, 255),    # Bright Magenta
            'food': (0, 255, 255),       # Bright Cyan
            'animal': (255, 255, 0),     # Bright Yellow
            'object': (255, 165, 0),     # Orange
            'electronic': (128, 0, 128), # Purple
            'furniture': (0, 128, 255),  # Light Blue
            'default': (255, 192, 203)   # Pink
        }
        
        # Performance optimization settings
        self.frame_queue = Queue(maxsize=2)
        self.detection_queue = Queue(maxsize=2)
        self.processing_thread = None
        self.running = False
        
        # FPS tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
    def load_enhanced_model(self):
        """Load enhanced YOLO model with better performance"""
        try:
            print("Loading enhanced YOLO model...")
            
            # Try YOLOv8 first (better performance and accuracy)
            from ultralytics import YOLO
            
            # Model size mapping
            model_sizes = {
                'nano': 'yolov8n.pt',
                'small': 'yolov8s.pt', 
                'medium': 'yolov8m.pt',
                'large': 'yolov8l.pt'
            }
            
            model_name = model_sizes.get(self.model_size, 'yolov8m.pt')
            print(f"Loading {model_name}...")
            
            model = YOLO(model_name)
            
            # Optimize model for inference
            if self.device.type == 'cuda':
                model.to(self.device)
            
            print(f"✓ Enhanced {model_name} model loaded successfully")
            print(f"Model confidence threshold: {self.confidence_threshold}")
            
            return model
            
        except Exception as e:
            print(f"Error loading enhanced model: {e}")
            print("Falling back to YOLOv5...")
            
            try:
                # Fallback to YOLOv5
                model = torch.hub.load('ultralytics/yolov5', 'yolov5m', pretrained=True, trust_repo=True)
                model.to(self.device)
                model.eval()
                model.conf = self.confidence_threshold
                model.iou = 0.45
                print("✓ YOLOv5 fallback model loaded")
                return model
            except Exception as e2:
                print(f"All model loading failed: {e2}")
                return None
    
    def get_object_category(self, class_name):
        """Enhanced object categorization"""
        category_map = {
            # Person
            'person': 'person',
            
            # Traffic signs and signals
            'stop sign': 'traffic',
            'traffic light': 'traffic',
            'parking meter': 'traffic',
            
            # Vehicles
            'car': 'vehicle',
            'truck': 'vehicle',
            'bus': 'vehicle',
            'motorcycle': 'vehicle',
            'bicycle': 'vehicle',
            'airplane': 'vehicle',
            'train': 'vehicle',
            'boat': 'vehicle',
            
            # Food items
            'apple': 'food',
            'banana': 'food',
            'orange': 'food',
            'broccoli': 'food',
            'carrot': 'food',
            'hot dog': 'food',
            'pizza': 'food',
            'donut': 'food',
            'cake': 'food',
            'sandwich': 'food',
            
            # Animals
            'dog': 'animal',
            'cat': 'animal',
            'bird': 'animal',
            'horse': 'animal',
            'sheep': 'animal',
            'cow': 'animal',
            'elephant': 'animal',
            'bear': 'animal',
            'zebra': 'animal',
            'giraffe': 'animal',
            
            # Electronics
            'laptop': 'electronic',
            'cell phone': 'electronic',
            'keyboard': 'electronic',
            'mouse': 'electronic',
            'remote': 'electronic',
            'tv': 'electronic',
            'microwave': 'electronic',
            'oven': 'electronic',
            'toaster': 'electronic',
            'refrigerator': 'electronic',
            'hair drier': 'electronic',
            
            # Furniture
            'chair': 'furniture',
            'couch': 'furniture',
            'bed': 'furniture',
            'dining table': 'furniture',
            
            # General objects
            'book': 'object',
            'bottle': 'object',
            'wine glass': 'object',
            'cup': 'object',
            'fork': 'object',
            'knife': 'object',
            'spoon': 'object',
            'bowl': 'object',
            'potted plant': 'object',
            'toilet': 'object',
            'sink': 'object',
            'clock': 'object',
            'vase': 'object',
            'scissors': 'object',
            'teddy bear': 'object',
            'toothbrush': 'object',
            'backpack': 'object',
            'umbrella': 'object',
            'handbag': 'object',
            'tie': 'object',
            'suitcase': 'object',
            'frisbee': 'object',
            'skis': 'object',
            'snowboard': 'object',
            'sports ball': 'object',
            'kite': 'object',
            'baseball bat': 'object',
            'baseball glove': 'object',
            'skateboard': 'object',
            'surfboard': 'object',
            'tennis racket': 'object',
            'fire hydrant': 'object',
            'bench': 'object'
        }
        
        return category_map.get(class_name, 'default')
    
    def detect_objects_enhanced(self, frame):
        """Enhanced object detection with better performance"""
        if self.model is None:
            return frame, []
        
        detections = []
        annotated_frame = frame.copy()
        
        try:
            # Check if it's a YOLOv8 model (ultralytics)
            if hasattr(self.model, 'predict'):
                # YOLOv8 model with optimized settings
                results = self.model.predict(
                    frame, 
                    conf=self.confidence_threshold,
                    iou=0.45,
                    max_det=100,
                    verbose=False,
                    half=True if self.device.type == 'cuda' else False  # Use half precision on GPU
                )
                
                if results and len(results) > 0:
                    result = results[0]
                    if result.boxes is not None and len(result.boxes) > 0:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy().astype(int)
                        
                        for box, conf, class_id in zip(boxes, confidences, class_ids):
                            if conf >= self.confidence_threshold:
                                x1, y1, x2, y2 = map(int, box)
                                class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                                
                                # Get category for color coding
                                category = self.get_object_category(class_name)
                                color = self.colors.get(category, self.colors['default'])
                                
                                # Draw enhanced bounding box
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                                
                                # Draw enhanced label
                                label = f"{class_name}: {conf:.2f}"
                                font_scale = 0.6
                                thickness = 2
                                
                                (text_width, text_height), baseline = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                                )
                                
                                # Draw label background with padding
                                label_y = y1 - 10
                                if label_y - text_height < 0:
                                    label_y = y2 + text_height + 10
                                
                                cv2.rectangle(
                                    annotated_frame,
                                    (x1, label_y - text_height - 5),
                                    (x1 + text_width + 10, label_y + 5),
                                    color,
                                    -1
                                )
                                
                                # Draw label text
                                cv2.putText(
                                    annotated_frame,
                                    label,
                                    (x1 + 5, label_y - 2),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    font_scale,
                                    (255, 255, 255),
                                    thickness
                                )
                                
                                detections.append({
                                    'class': class_name,
                                    'confidence': float(conf),
                                    'bbox': [x1, y1, x2, y2],
                                    'category': category
                                })
            
            else:
                # YOLOv5 model fallback
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.model(rgb_frame)
                
                if len(results.xyxy[0]) > 0:
                    for *box, conf, cls in results.xyxy[0]:
                        if conf >= self.confidence_threshold:
                            x1, y1, x2, y2 = map(int, box)
                            class_id = int(cls)
                            class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                            
                            category = self.get_object_category(class_name)
                            color = self.colors.get(category, self.colors['default'])
                            
                            # Draw enhanced bounding box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                            
                            # Draw enhanced label
                            label = f"{class_name}: {conf:.2f}"
                            font_scale = 0.6
                            thickness = 2
                            
                            (text_width, text_height), baseline = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                            )
                            
                            label_y = y1 - 10
                            if label_y - text_height < 0:
                                label_y = y2 + text_height + 10
                            
                            cv2.rectangle(
                                annotated_frame,
                                (x1, label_y - text_height - 5),
                                (x1 + text_width + 10, label_y + 5),
                                color,
                                -1
                            )
                            
                            cv2.putText(
                                annotated_frame,
                                label,
                                (x1 + 5, label_y - 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale,
                                (255, 255, 255),
                                thickness
                            )
                            
                            detections.append({
                                'class': class_name,
                                'confidence': float(conf),
                                'bbox': [x1, y1, x2, y2],
                                'category': category
                            })
        
        except Exception as e:
            print(f"Detection error: {e}")
            return frame, []
        
        return annotated_frame, detections
    
    def add_enhanced_info_overlay(self, frame, detections, fps):
        """Enhanced information overlay"""
        height, width = frame.shape[:2]
        
        # Create enhanced overlay
        overlay = frame.copy()
        panel_height = 150
        
        # Draw gradient background
        cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Add enhanced text information
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        text_color = (255, 255, 255)
        
        y_offset = 30
        line_height = 25
        
        # FPS with color coding
        fps_color = (0, 255, 0) if fps > 20 else (0, 255, 255) if fps > 10 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_offset), font, font_scale, fps_color, thickness)
        y_offset += line_height
        
        # Detection count
        cv2.putText(frame, f"Objects Detected: {len(detections)}", (20, y_offset), font, font_scale, text_color, thickness)
        y_offset += line_height
        
        # Enhanced category display
        if detections:
            categories = {}
            for det in detections:
                cat = det.get('category', 'default')
                categories[cat] = categories.get(cat, 0) + 1
            
            # Show top categories
            sorted_categories = sorted(categories.items(), key=lambda x: x[1], reverse=True)[:4]
            
            for cat, count in sorted_categories:
                color = self.colors.get(cat, self.colors['default'])
                cv2.putText(frame, f"{cat.title()}: {count}", (20, y_offset), font, font_scale * 0.7, color, thickness)
                y_offset += line_height - 5
        
        # Performance indicator
        if fps < 10:
            cv2.putText(frame, "LOW FPS - Consider reducing resolution", (width - 400, 30), font, 0.6, (0, 0, 255), 2)
        
        return frame
    
    def run_enhanced_detection(self, source=0, save_video=False, output_path='enhanced_output.mp4'):
        """Run enhanced real-time object detection with optimized performance"""
        # Initialize video capture
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Optimize video properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Reduce resolution for better FPS
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Enhanced Detection - Video: {width}x{height} @ {fps} FPS")
        print(f"Model: {self.model_size} | Confidence: {self.confidence_threshold}")
        
        # Initialize video writer if saving
        writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Performance tracking
        prev_time = time.time()
        fps_counter = 0
        
        print("Starting enhanced real-time detection...")
        print("Controls: 'q'=quit, 's'=screenshot, 'c'=console output, '+/-'=adjust confidence")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect objects with enhanced method
                annotated_frame, detections = self.detect_objects_enhanced(frame)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                if current_time - prev_time >= 1.0:
                    self.current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                
                # Add enhanced info overlay
                annotated_frame = self.add_enhanced_info_overlay(annotated_frame, detections, self.current_fps)
                
                # Save frame if recording
                if writer is not None:
                    writer.write(annotated_frame)
                
                # Display frame
                cv2.imshow('Enhanced Real-Time Object Detection', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = f"enhanced_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    # Print current detections to console
                    print(f"\nCurrent detections ({len(detections)} objects):")
                    for det in detections:
                        print(f"  - {det['class']}: {det['confidence']:.2f} ({det['category']})")
                elif key == ord('+') or key == ord('='):
                    # Increase confidence
                    self.confidence_threshold = min(0.9, self.confidence_threshold + 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
                elif key == ord('-'):
                    # Decrease confidence
                    self.confidence_threshold = max(0.1, self.confidence_threshold - 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
        
        except KeyboardInterrupt:
            print("\nDetection stopped by user")
        
        finally:
            # Cleanup
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            print("Enhanced detection session ended")

def main():
    parser = argparse.ArgumentParser(description='Enhanced Real-Time Object Detection')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--confidence', type=float, default=0.4,
                       help='Confidence threshold for detections (0.0-1.0)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device to run on')
    parser.add_argument('--model', type=str, default='medium',
                       choices=['nano', 'small', 'medium', 'large'],
                       help='Model size (nano=fastest, large=most accurate)')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='enhanced_output.mp4',
                       help='Output video path')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number (webcam)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize enhanced detector
    detector = EnhancedRealTimeDetector(
        confidence_threshold=args.confidence,
        device=args.device,
        model_size=args.model
    )
    
    # Run enhanced detection
    detector.run_enhanced_detection(
        source=source,
        save_video=args.save,
        output_path=args.output
    )

if __name__ == "__main__":
    main()

