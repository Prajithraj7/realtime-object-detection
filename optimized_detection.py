import cv2
import numpy as np
import torch
import time
import threading
from queue import Queue, Empty

class OptimizedDetector:
    def __init__(self, confidence_threshold=0.3, device='auto'):
        """
        Optimized detector with same quality but better FPS
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Optimized Detector - Device: {self.device}")
        
        # Load optimized model
        self.model = self.load_optimized_model()
        
        # Complete COCO class names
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
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.frame_count = 0
        
        # Threading for better performance
        self.frame_queue = Queue(maxsize=2)
        self.result_queue = Queue(maxsize=2)
        self.processing_thread = None
        self.running = False
        
        # Frame skipping for better FPS
        self.skip_frames = 2  # Process every 3rd frame
        self.frame_skip_counter = 0
        
    def load_optimized_model(self):
        """Load optimized model for better FPS while maintaining quality"""
        try:
            print("Loading optimized model...")
            
            from ultralytics import YOLO
            
            # Use YOLOv8 Medium for good balance of speed and accuracy
            model = YOLO('yolov8m.pt')
            
            # Optimize for inference
            if self.device.type == 'cuda':
                model.to(self.device)
                try:
                    model.model.half()  # Half precision for speed
                    print("✓ Half precision enabled")
                except:
                    pass
            
            print("✓ Optimized YOLOv8m model loaded")
            return model
            
        except Exception as e:
            print(f"Model loading error: {e}")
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
    
    def detection_worker(self):
        """Background detection worker thread"""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
                if frame is None:
                    break
                
                # Optimized detection settings
                results = self.model.predict(
                    frame, 
                    conf=self.confidence_threshold,
                    iou=0.45,  # Standard IoU for good accuracy
                    max_det=100,  # Allow many detections
                    verbose=False,
                    half=True if self.device.type == 'cuda' else False,
                    imgsz=512,  # Balanced input size for speed and accuracy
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
                                
                                # Get category
                                category = self.get_object_category(class_name)
                                
                                detections.append({
                                    'bbox': [x1, y1, x2, y2],
                                    'class': class_name,
                                    'confidence': float(conf),
                                    'category': category
                                })
                
                # Put result in queue
                try:
                    self.result_queue.put_nowait(detections)
                except:
                    pass  # Skip if queue is full
                    
            except Empty:
                continue
            except Exception as e:
                print(f"Detection worker error: {e}")
                break
    
    def draw_enhanced_detections(self, frame, detections):
        """Enhanced drawing with better visibility"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            category = det['category']
            color = self.colors.get(category, self.colors['default'])
            
            # Enhanced bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Enhanced label with background
            label = f"{det['class']}: {det['confidence']:.2f}"
            font_scale = 0.5
            thickness = 1
            
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            
            # Draw label background
            label_y = y1 - 5
            if label_y - text_height < 0:
                label_y = y2 + text_height + 5
            
            cv2.rectangle(
                frame,
                (x1, label_y - text_height - 2),
                (x1 + text_width + 4, label_y + 2),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                frame,
                label,
                (x1 + 2, label_y - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness
            )
        
        return frame
    
    def add_comprehensive_overlay(self, frame, detections, fps):
        """Comprehensive information overlay"""
        height, width = frame.shape[:2]
        
        # Create overlay background
        overlay_height = 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, overlay_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Add information
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        text_color = (255, 255, 255)
        
        y_offset = 25
        line_height = 20
        
        # FPS with color coding
        fps_color = (0, 255, 0) if fps > 20 else (0, 255, 255) if fps > 10 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_offset), font, font_scale, fps_color, thickness)
        y_offset += line_height
        
        # Detection count
        cv2.putText(frame, f"Objects: {len(detections)}", (10, y_offset), font, font_scale, text_color, thickness)
        y_offset += line_height
        
        # Category breakdown
        if detections:
            categories = {}
            for det in detections:
                cat = det['category']
                categories[cat] = categories.get(cat, 0) + 1
            
            # Show top categories
            sorted_categories = sorted(categories.items(), key=lambda x: x[1], reverse=True)[:4]
            
            for cat, count in sorted_categories:
                color = self.colors.get(cat, self.colors['default'])
                cv2.putText(frame, f"{cat.title()}: {count}", (10, y_offset), font, font_scale * 0.8, color, thickness)
                y_offset += line_height - 5
        
        # Performance indicator
        if fps > 25:
            cv2.putText(frame, "HIGH PERFORMANCE", (width - 200, 25), font, 0.5, (0, 255, 0), 1)
        elif fps < 10:
            cv2.putText(frame, "LOW PERFORMANCE", (width - 200, 25), font, 0.5, (0, 0, 255), 1)
        
        return frame
    
    def run_optimized_detection(self, source=0):
        """Run optimized detection with threading for better FPS"""
        # Initialize camera with optimized settings
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Optimized camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Get actual properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Optimized Detection - Resolution: {width}x{height}")
        print(f"Model: YOLOv8m | Confidence: {self.confidence_threshold}")
        print(f"Frame skipping: Every {self.skip_frames + 1} frames")
        
        # Start detection worker thread
        self.running = True
        self.processing_thread = threading.Thread(target=self.detection_worker)
        self.processing_thread.start()
        
        # Performance tracking
        prev_time = time.time()
        fps_counter = 0
        detections = []
        
        print("Starting optimized detection...")
        print("Controls: 'q'=quit, 's'=screenshot, 'c'=console, 'f'=toggle frame skip, '+/-'=confidence")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Frame skipping for detection
                self.frame_skip_counter += 1
                if self.frame_skip_counter > self.skip_frames:
                    # Put frame in queue for detection (non-blocking)
                    try:
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass  # Skip frame if queue is full
                    self.frame_skip_counter = 0
                
                # Try to get latest detections
                try:
                    detections = self.result_queue.get_nowait()
                except:
                    pass  # Use previous detections
                
                # Draw detections
                if detections:
                    frame = self.draw_enhanced_detections(frame, detections)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                self.frame_count += 1
                
                if current_time - prev_time >= 1.0:
                    self.current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                
                # Add overlay
                frame = self.add_comprehensive_overlay(frame, detections, self.current_fps)
                
                # Display frame
                cv2.imshow('Optimized Object Detection', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"optimized_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    print(f"\nFrame {self.frame_count} - FPS: {self.current_fps:.1f}")
                    print(f"Detections: {len(detections)}")
                    for det in detections[:5]:
                        print(f"  - {det['class']}: {det['confidence']:.2f} ({det['category']})")
                elif key == ord('f'):
                    # Toggle frame skipping
                    self.skip_frames = 0 if self.skip_frames > 0 else 2
                    print(f"Frame skipping: Every {self.skip_frames + 1} frames")
                elif key == ord('+') or key == ord('='):
                    # Increase confidence
                    self.confidence_threshold = min(0.9, self.confidence_threshold + 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
                elif key == ord('-'):
                    # Decrease confidence
                    self.confidence_threshold = max(0.1, self.confidence_threshold - 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
        
        except KeyboardInterrupt:
            print("\nOptimized detection stopped")
        
        finally:
            # Cleanup
            self.running = False
            if self.processing_thread:
                self.processing_thread.join()
            cap.release()
            cv2.destroyAllWindows()
            print(f"Optimized detection ended")
            print(f"Total frames: {self.frame_count}")
            print(f"Average FPS: {self.current_fps:.1f}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Optimized Object Detection')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--confidence', type=float, default=0.3, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    
    args = parser.parse_args()
    
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize optimized detector
    detector = OptimizedDetector(confidence_threshold=args.confidence, device=args.device)
    
    # Run optimized detection
    detector.run_optimized_detection(source=source)

if __name__ == "__main__":
    main()

