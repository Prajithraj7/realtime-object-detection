import cv2
import numpy as np
import torch
import time

class MaximumFPSDetector:
    def __init__(self, confidence_threshold=0.1):
        """
        Maximum FPS detector with frame skipping and extreme optimizations
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Maximum FPS Detector - Device: {self.device}")
        
        # Load model
        self.model = self.load_model()
        
        # Minimal class names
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
        
        # Pre-computed colors
        self.colors = [
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red  
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 255, 0),  # Yellow
            (255, 165, 0),  # Orange
        ]
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.frame_count = 0
        self.detection_count = 0
        
        # Frame skipping
        self.skip_frames = 2  # Process every 3rd frame
        self.frame_skip_counter = 0
        
    def load_model(self):
        """Load optimized model"""
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8n.pt')
            
            if self.device.type == 'cuda':
                model.to(self.device)
                try:
                    model.model.half()
                    print("✓ Half precision enabled")
                except:
                    pass
            
            print("✓ Model loaded")
            return model
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return None
    
    def get_color_index(self, class_name):
        """Ultra-fast color mapping"""
        if class_name == 'person':
            return 0
        elif class_name in ['stop sign', 'traffic light', 'parking meter']:
            return 1
        elif class_name in ['car', 'truck', 'bus', 'motorcycle', 'bicycle']:
            return 2
        elif class_name in ['apple', 'banana', 'orange', 'pizza', 'cake']:
            return 3
        elif class_name in ['dog', 'cat', 'bird', 'horse']:
            return 4
        else:
            return 5
    
    def detect_objects_fast(self, frame):
        """Ultra-fast detection with minimal processing"""
        if self.model is None:
            return []
        
        try:
            # Extreme speed optimizations
            results = self.model.predict(
                frame, 
                conf=self.confidence_threshold,
                iou=0.7,  # Very high IoU for speed
                max_det=10,  # Very few detections
                verbose=False,
                half=True if self.device.type == 'cuda' else False,
                imgsz=160,  # Very small input
                save=False,
                show=False
            )
            
            detections = []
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
                            
                            detections.append({
                                'bbox': [x1, y1, x2, y2],
                                'class': class_name,
                                'confidence': float(conf),
                                'color_idx': self.get_color_index(class_name)
                            })
            
            return detections
            
        except Exception as e:
            return []
    
    def draw_detections_fast(self, frame, detections):
        """Ultra-fast drawing"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = self.colors[det['color_idx']]
            
            # Minimal drawing
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            
            # Only draw label for high confidence
            if det['confidence'] > 0.7:
                cv2.putText(frame, det['class'][:3], (x1, y1 - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        
        return frame
    
    def add_fps_overlay(self, frame, fps, detections):
        """Minimal FPS overlay"""
        # FPS in top-left
        fps_color = (0, 255, 0) if fps > 50 else (0, 255, 255) if fps > 30 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {fps:.0f}", (5, 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, fps_color, 1)
        
        # Detection count
        cv2.putText(frame, f"Det: {len(detections)}", (5, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Performance status
        if fps > 60:
            cv2.putText(frame, "MAX", (frame.shape[1] - 40, 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        elif fps < 20:
            cv2.putText(frame, "LOW", (frame.shape[1] - 40, 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        return frame
    
    def run_maximum_fps_detection(self, source=0):
        """Run maximum FPS detection with frame skipping"""
        # Initialize camera
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Maximum speed camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        
        # Get actual properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Maximum FPS Detection - Resolution: {width}x{height}")
        print(f"Model: YOLOv8n | Confidence: {self.confidence_threshold}")
        print(f"Frame skipping: Every {self.skip_frames + 1} frames")
        
        # Performance tracking
        prev_time = time.time()
        fps_counter = 0
        detections = []
        
        print("Starting maximum FPS detection...")
        print("Controls: 'q'=quit, 's'=screenshot, 'c'=console, 'f'=toggle frame skip")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Scale up for display
                display_frame = cv2.resize(frame, (640, 480))
                
                # Frame skipping for detection
                self.frame_skip_counter += 1
                if self.frame_skip_counter > self.skip_frames:
                    # Process this frame
                    detections = self.detect_objects_fast(frame)
                    self.detection_count += 1
                    self.frame_skip_counter = 0
                
                # Scale detections to display size
                if detections:
                    scale_x = 640 / width
                    scale_y = 480 / height
                    
                    scaled_detections = []
                    for det in detections:
                        x1, y1, x2, y2 = det['bbox']
                        scaled_detections.append({
                            'bbox': [int(x1 * scale_x), int(y1 * scale_y), 
                                   int(x2 * scale_x), int(y2 * scale_y)],
                            'class': det['class'],
                            'confidence': det['confidence'],
                            'color_idx': det['color_idx']
                        })
                    
                    display_frame = self.draw_detections_fast(display_frame, scaled_detections)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                self.frame_count += 1
                
                if current_time - prev_time >= 1.0:
                    self.current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                
                # Add overlay
                display_frame = self.add_fps_overlay(display_frame, self.current_fps, detections)
                
                # Display frame
                cv2.imshow('Maximum FPS Detection', display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"max_fps_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, display_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    print(f"\nFrame {self.frame_count} - FPS: {self.current_fps:.1f}")
                    print(f"Detection frames: {self.detection_count}")
                    print(f"Detections: {len(detections)}")
                    for det in detections[:3]:
                        print(f"  - {det['class']}: {det['confidence']:.2f}")
                elif key == ord('f'):
                    # Toggle frame skipping
                    self.skip_frames = 0 if self.skip_frames > 0 else 2
                    print(f"Frame skipping: Every {self.skip_frames + 1} frames")
        
        except KeyboardInterrupt:
            print("\nMaximum FPS detection stopped")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"Maximum FPS detection ended")
            print(f"Total frames: {self.frame_count}")
            print(f"Detection frames: {self.detection_count}")
            print(f"Average FPS: {self.current_fps:.1f}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Maximum FPS Detection')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--confidence', type=float, default=0.1, help='Confidence threshold')
    
    args = parser.parse_args()
    
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize maximum FPS detector
    detector = MaximumFPSDetector(confidence_threshold=args.confidence)
    
    # Run maximum FPS detection
    detector.run_maximum_fps_detection(source=source)

if __name__ == "__main__":
    main()

