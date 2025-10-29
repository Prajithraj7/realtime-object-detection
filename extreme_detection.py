import cv2
import numpy as np
import torch
import time
import threading
from queue import Queue, Empty

class ExtremePerformanceDetector:
    def __init__(self, confidence_threshold=0.15):
        """
        Extreme performance detector with maximum FPS optimization
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Extreme Performance Detector - Device: {self.device}")
        
        # Load ultra-optimized model
        self.model = self.load_extreme_model()
        
        # Minimal class names for speed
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
        
        # Pre-computed colors for speed
        self.colors = [
            (0, 255, 0),    # Green - person
            (0, 0, 255),    # Red - traffic
            (255, 0, 255),  # Magenta - vehicle
            (0, 255, 255),  # Cyan - food
            (255, 255, 0),  # Yellow - animal
            (255, 165, 0),  # Orange - object
        ]
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.frame_count = 0
        
        # Threading for maximum performance
        self.frame_queue = Queue(maxsize=1)
        self.result_queue = Queue(maxsize=1)
        self.processing_thread = None
        self.running = False
        
    def load_extreme_model(self):
        """Load extreme performance model"""
        try:
            print("Loading extreme performance model...")
            
            # Use the smallest possible model
            from ultralytics import YOLO
            model = YOLO('yolov8n.pt')
            
            # Extreme optimizations
            if self.device.type == 'cuda':
                model.to(self.device)
                # Try to optimize further
                try:
                    model.model.half()  # Half precision
                    print("✓ Half precision enabled")
                except:
                    pass
            
            print(f"✓ Extreme model loaded")
            return model
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return None
    
    def get_category_index(self, class_name):
        """Ultra-fast category mapping"""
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
    
    def detection_worker(self):
        """Background detection worker thread"""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
                if frame is None:
                    break
                
                # Ultra-fast detection
                results = self.model.predict(
                    frame, 
                    conf=self.confidence_threshold,
                    iou=0.6,  # Higher IoU for speed
                    max_det=20,  # Very few detections
                    verbose=False,
                    half=True if self.device.type == 'cuda' else False,
                    imgsz=224  # Very small input size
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
                                    'color_idx': self.get_category_index(class_name)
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
    
    def draw_minimal_detections(self, frame, detections):
        """Minimal drawing for maximum speed"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = self.colors[det['color_idx']]
            
            # Ultra-fast rectangle drawing
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            
            # Minimal label (only for high confidence)
            if det['confidence'] > 0.5:
                label = f"{det['class'][:3]}: {det['confidence']:.1f}"
                cv2.putText(frame, label, (x1, y1 - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        
        return frame
    
    def add_minimal_fps_overlay(self, frame, fps):
        """Ultra-minimal FPS overlay"""
        # Just FPS in corner
        fps_color = (0, 255, 0) if fps > 30 else (0, 255, 255) if fps > 15 else (0, 0, 255)
        cv2.putText(frame, f"{fps:.0f}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)
        
        # Performance indicator
        if fps > 50:
            cv2.putText(frame, "MAX", (frame.shape[1] - 50, 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        return frame
    
    def run_extreme_detection(self, source=0):
        """Run extreme performance detection"""
        # Initialize camera with extreme settings
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Extreme camera optimizations
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)   # Ultra-low resolution
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120) # Ultra-low resolution
        cap.set(cv2.CAP_PROP_FPS, 120)          # Very high FPS cap
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # Minimal buffer
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        
        # Get actual properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Extreme Detection - Resolution: {width}x{height}")
        print(f"Model: YOLOv8n | Confidence: {self.confidence_threshold}")
        
        # Start detection worker thread
        self.running = True
        self.processing_thread = threading.Thread(target=self.detection_worker)
        self.processing_thread.start()
        
        # Performance tracking
        prev_time = time.time()
        fps_counter = 0
        detections = []
        
        print("Starting extreme performance detection...")
        print("Controls: 'q'=quit, 's'=screenshot, 'c'=console")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Scale up frame for display (but keep detection small)
                display_frame = cv2.resize(frame, (640, 480))
                
                # Try to get latest detections
                try:
                    detections = self.result_queue.get_nowait()
                except:
                    pass  # Use previous detections
                
                # Draw detections on display frame (scaled up)
                if detections:
                    # Scale detections to display size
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
                    
                    display_frame = self.draw_minimal_detections(display_frame, scaled_detections)
                
                # Calculate FPS
                current_time = time.time()
                fps_counter += 1
                self.frame_count += 1
                
                if current_time - prev_time >= 1.0:
                    self.current_fps = fps_counter / (current_time - prev_time)
                    prev_time = current_time
                    fps_counter = 0
                
                # Add minimal overlay
                display_frame = self.add_minimal_fps_overlay(display_frame, self.current_fps)
                
                # Display frame
                cv2.imshow('Extreme Performance Detection', display_frame)
                
                # Put frame in queue for detection (non-blocking)
                try:
                    self.frame_queue.put_nowait(frame)
                except:
                    pass  # Skip frame if queue is full
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"extreme_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, display_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                elif key == ord('c'):
                    print(f"\nFrame {self.frame_count} - FPS: {self.current_fps:.1f}")
                    print(f"Detections: {len(detections)}")
                    for det in detections[:5]:  # Show first 5
                        print(f"  - {det['class']}: {det['confidence']:.2f}")
        
        except KeyboardInterrupt:
            print("\nExtreme detection stopped")
        
        finally:
            # Cleanup
            self.running = False
            if self.processing_thread:
                self.processing_thread.join()
            cap.release()
            cv2.destroyAllWindows()
            print(f"Extreme detection ended - Total frames: {self.frame_count}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Extreme Performance Detection')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--confidence', type=float, default=0.15, help='Confidence threshold')
    
    args = parser.parse_args()
    
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize extreme detector
    detector = ExtremePerformanceDetector(confidence_threshold=args.confidence)
    
    # Run extreme detection
    detector.run_extreme_detection(source=source)

if __name__ == "__main__":
    main()

