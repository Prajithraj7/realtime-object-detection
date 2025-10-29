import cv2
import numpy as np
import torch
import time
import threading
from queue import Queue

class UltraFastDetector:
    def __init__(self, confidence_threshold=0.25, device='auto'):
        """
        Ultra-fast object detector optimized for maximum FPS
        
        Args:
            confidence_threshold (float): Minimum confidence for detections
            device (str): Device to run on ('cpu', 'cuda', or 'auto')
        """
        self.confidence_threshold = confidence_threshold
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Ultra-Fast Detector - Device: {self.device}")
        
        # Load ultra-fast model
        self.model = self.load_ultra_fast_model()
        
        # COCO class names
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
        
        # Ultra-bright colors for better visibility at low resolution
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
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.frame_count = 0
        
    def load_ultra_fast_model(self):
        """Load ultra-fast YOLO model optimized for speed"""
        try:
            print("Loading ultra-fast YOLO model...")
            
            # Use YOLOv8 nano for maximum speed
            from ultralytics import YOLO
            model = YOLO('yolov8n.pt')  # Nano model for maximum speed
            
            # Optimize model for ultra-fast inference
            if self.device.type == 'cuda':
                model.to(self.device)
                # Use TensorRT optimization if available
                try:
                    model.export(format='engine')  # TensorRT optimization
                    print("✓ TensorRT optimization applied")
                except:
                    pass
            
            print(f"✓ Ultra-fast YOLOv8n model loaded")
            print(f"Confidence threshold: {self.confidence_threshold}")
            
            return model
            
        except Exception as e:
            print(f"Error loading ultra-fast model: {e}")
            return None
    
    def get_object_category(self, class_name):
        """Fast object categorization"""
        if class_name == 'person':
            return 'person'
        elif class_name in ['stop sign', 'traffic light', 'parking meter']:
            return 'traffic'
        elif class_name in ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'airplane', 'train', 'boat']:
            return 'vehicle'
        elif class_name in ['apple', 'banana', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'sandwich']:
            return 'food'
        elif class_name in ['dog', 'cat', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']:
            return 'animal'
        elif class_name in ['laptop', 'cell phone', 'keyboard', 'mouse', 'remote', 'tv', 'microwave', 'oven', 'toaster', 'refrigerator']:
            return 'electronic'
        elif class_name in ['chair', 'couch', 'bed', 'dining table']:
            return 'furniture'
        else:
            return 'object'
    
    def detect_objects_ultra_fast(self, frame):
        """Ultra-fast object detection optimized for maximum speed"""
        if self.model is None:
            return frame, []
        
        detections = []
        annotated_frame = frame.copy()
        
        try:
            # Ultra-fast detection with minimal processing
            results = self.model.predict(
                frame, 
                conf=self.confidence_threshold,
                iou=0.5,  # Higher IoU for faster NMS
                max_det=50,  # Limit detections for speed
                verbose=False,
                half=True if self.device.type == 'cuda' else False,
                imgsz=320  # Smaller input size for speed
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
                            
                            # Get category and color
                            category = self.get_object_category(class_name)
                            color = self.colors.get(category, self.colors['default'])
                            
                            # Ultra-fast drawing - minimal processing
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            
                            # Simple label (no background for speed)
                            label = f"{class_name}: {conf:.1f}"
                            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                            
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
    
    def add_minimal_overlay(self, frame, detections, fps):
        """Minimal overlay for maximum performance"""
        height, width = frame.shape[:2]
        
        # Minimal overlay - just essential info
        overlay_height = 60
        
        # Simple black bar
        cv2.rectangle(frame, (0, 0), (width, overlay_height), (0, 0, 0), -1)
        
        # Essential info only
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        
        # FPS with color coding
        fps_color = (0, 255, 0) if fps > 30 else (0, 255, 255) if fps > 20 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 25), font, font_scale, fps_color, thickness)
        
        # Detection count
        cv2.putText(frame, f"Objects: {len(detections)}", (10, 45), font, font_scale, (255, 255, 255), thickness)
        
        # Performance indicator
        if fps < 15:
            cv2.putText(frame, "LOW FPS", (width - 100, 25), font, font_scale, (0, 0, 255), thickness)
        elif fps > 40:
            cv2.putText(frame, "HIGH FPS", (width - 120, 25), font, font_scale, (0, 255, 0), thickness)
        
        return frame
    
    def run_ultra_fast_detection(self, source=0):
        """Run ultra-fast detection with maximum FPS optimization"""
        # Initialize video capture with ultra-fast settings
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Ultra-fast video settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)   # Ultra-low resolution
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)  # Ultra-low resolution
        cap.set(cv2.CAP_PROP_FPS, 60)            # High FPS
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # Minimal buffer
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # Fast codec
        
        # Get actual properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        
        print(f"Ultra-Fast Detection - Resolution: {width}x{height} @ {fps} FPS")
        print(f"Model: YOLOv8n | Confidence: {self.confidence_threshold}")
        
        # Performance tracking
        prev_time = time.time()
        fps_counter = 0
        
        print("Starting ultra-fast detection...")
        print("Controls: 'q'=quit, 's'=screenshot, 'c'=console, '+/-'=confidence")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Ultra-fast detection
                annotated_frame, detections = self.detect_objects_ultra_fast(frame)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                self.frame_count += 1
                
                if current_time - prev_time >= 1.0:
                    self.current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                
                # Add minimal overlay
                annotated_frame = self.add_minimal_overlay(annotated_frame, detections, self.current_fps)
                
                # Display frame
                cv2.imshow('Ultra-Fast Object Detection', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"ultra_fast_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    print(f"\nFrame {self.frame_count} - FPS: {self.current_fps:.1f}")
                    print(f"Detections ({len(detections)}):")
                    for det in detections:
                        print(f"  - {det['class']}: {det['confidence']:.2f}")
                elif key == ord('+') or key == ord('='):
                    self.confidence_threshold = min(0.9, self.confidence_threshold + 0.05)
                    print(f"Confidence: {self.confidence_threshold:.2f}")
                elif key == ord('-'):
                    self.confidence_threshold = max(0.1, self.confidence_threshold - 0.05)
                    print(f"Confidence: {self.confidence_threshold:.2f}")
        
        except KeyboardInterrupt:
            print("\nUltra-fast detection stopped")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"Ultra-fast detection ended - Total frames: {self.frame_count}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Ultra-Fast Object Detection')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam)')
    parser.add_argument('--confidence', type=float, default=0.25,
                       help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device to run on')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize ultra-fast detector
    detector = UltraFastDetector(
        confidence_threshold=args.confidence,
        device=args.device
    )
    
    # Run ultra-fast detection
    detector.run_ultra_fast_detection(source=source)

if __name__ == "__main__":
    main()

