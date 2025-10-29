import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse
import time
import os

class RealTimeDetector:
    def __init__(self, confidence_threshold=0.5, device='auto'):
        """
        Initialize the real-time object detector
        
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
        
        print(f"Using device: {self.device}")
        
        # Load YOLOv5 model for general object detection
        self.model = self.load_yolo_model()
        
        # COCO class names (80 classes including person, book, apple, bottle, etc.)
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
        
        # Traffic sign specific classes (additional detection)
        self.traffic_signs = [
            'stop sign', 'traffic light', 'parking meter'
        ]
        
        # Colors for different object types
        self.colors = {
            'person': (0, 255, 0),      # Green
            'traffic': (0, 0, 255),      # Red
            'object': (255, 0, 0),       # Blue
            'food': (255, 255, 0),       # Cyan
            'default': (255, 0, 255)     # Magenta
        }
    
    def load_yolo_model(self):
        """Load YOLOv5 model"""
        try:
            # Try to load YOLOv5 from torch hub with trust_repo=True
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True, trust_repo=True)
            model.to(self.device)
            model.eval()
            
            # Set model confidence and IoU thresholds
            model.conf = self.confidence_threshold
            model.iou = 0.45
            
            print("YOLOv5 model loaded successfully")
            print(f"Model confidence threshold: {self.confidence_threshold}")
            return model
        except Exception as e:
            print(f"Error loading YOLOv5 model: {e}")
            print("Trying alternative model loading...")
            try:
                # Alternative: Use ultralytics YOLO
                from ultralytics import YOLO
                model = YOLO('yolov8n.pt')  # Use YOLOv8 nano for better compatibility
                print("YOLOv8 model loaded successfully")
                return model
            except Exception as e2:
                print(f"Alternative model loading also failed: {e2}")
                print("Please ensure you have internet connection for first-time model download")
                return None
    
    def get_object_category(self, class_name):
        """Categorize objects for color coding"""
        if class_name == 'person':
            return 'person'
        elif class_name in self.traffic_signs:
            return 'traffic'
        elif class_name in ['apple', 'banana', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'sandwich']:
            return 'food'
        else:
            return 'object'
    
    def detect_objects(self, frame):
        """
        Detect objects in the frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            frame: Annotated frame with bounding boxes and labels
            detections: List of detection results
        """
        if self.model is None:
            return frame, []
        
        detections = []
        annotated_frame = frame.copy()
        
        try:
            # Check if it's a YOLOv8 model (ultralytics)
            if hasattr(self.model, 'predict'):
                # YOLOv8 model
                results = self.model.predict(frame, conf=self.confidence_threshold, verbose=False)
                
                if results and len(results) > 0:
                    result = results[0]
                    if result.boxes is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy().astype(int)
                        
                        for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                            if conf >= self.confidence_threshold:
                                x1, y1, x2, y2 = map(int, box)
                                class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                                
                                # Get category for color coding
                                category = self.get_object_category(class_name)
                                color = self.colors.get(category, self.colors['default'])
                                
                                # Draw bounding box
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                                
                                # Draw label with confidence
                                label = f"{class_name}: {conf:.2f}"
                                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                                
                                # Draw label background
                                cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                                            (x1 + label_size[0], y1), color, -1)
                                
                                # Draw label text
                                cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                                
                                detections.append({
                                    'class': class_name,
                                    'confidence': float(conf),
                                    'bbox': [x1, y1, x2, y2],
                                    'category': category
                                })
            
            else:
                # YOLOv5 model (torch hub)
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Run inference
                results = self.model(rgb_frame)
                
                # Parse results
                if len(results.xyxy[0]) > 0:
                    for *box, conf, cls in results.xyxy[0]:
                        if conf >= self.confidence_threshold:
                            x1, y1, x2, y2 = map(int, box)
                            class_id = int(cls)
                            class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                            
                            # Get category for color coding
                            category = self.get_object_category(class_name)
                            color = self.colors.get(category, self.colors['default'])
                            
                            # Draw bounding box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            
                            # Draw label with confidence
                            label = f"{class_name}: {conf:.2f}"
                            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                            
                            # Draw label background
                            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                                        (x1 + label_size[0], y1), color, -1)
                            
                            # Draw label text
                            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                            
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
    
    def add_info_overlay(self, frame, detections, fps):
        """Add information overlay to the frame"""
        height, width = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        
        # Draw info panel
        panel_height = 120
        cv2.rectangle(overlay, (10, 10), (width - 10, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Add text information
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Objects Detected: {len(detections)}", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show detection categories
        categories = {}
        for det in detections:
            cat = det['category']
            categories[cat] = categories.get(cat, 0) + 1
        
        y_offset = 85
        for cat, count in categories.items():
            color = self.colors.get(cat, self.colors['default'])
            cv2.putText(frame, f"{cat.title()}: {count}", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_offset += 20
        
        return frame
    
    def run_detection(self, source=0, save_video=False, output_path='output.mp4'):
        """
        Run real-time object detection
        
        Args:
            source: Video source (0 for webcam, or path to video file)
            save_video: Whether to save the output video
            output_path: Path to save the output video
        """
        # Initialize video capture
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height} @ {fps} FPS")
        
        # Initialize video writer if saving
        writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # FPS calculation
        prev_time = time.time()
        fps_counter = 0
        
        print("Starting real-time detection. Press 'q' to quit, 's' to save screenshot")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect objects
                annotated_frame, detections = self.detect_objects(frame)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                if current_time - prev_time >= 1.0:
                    current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                else:
                    current_fps = fps_counter / (current_time - prev_time) if fps_counter > 0 else 0
                
                # Add info overlay
                annotated_frame = self.add_info_overlay(annotated_frame, detections, current_fps)
                
                # Save frame if recording
                if writer is not None:
                    writer.write(annotated_frame)
                
                # Display frame
                cv2.imshow('Real-Time Object Detection', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    # Print current detections to console
                    print(f"\nCurrent detections ({len(detections)} objects):")
                    for det in detections:
                        print(f"  - {det['class']}: {det['confidence']:.2f} ({det['category']})")
        
        except KeyboardInterrupt:
            print("\nDetection stopped by user")
        
        finally:
            # Cleanup
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            print("Detection session ended")

def main():
    parser = argparse.ArgumentParser(description='Real-Time Object Detection')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detections (0.0-1.0)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device to run on')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output.mp4',
                       help='Output video path')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number (webcam)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize detector
    detector = RealTimeDetector(
        confidence_threshold=args.confidence,
        device=args.device
    )
    
    # Run detection
    detector.run_detection(
        source=source,
        save_video=args.save,
        output_path=args.output
    )

if __name__ == "__main__":
    main()
