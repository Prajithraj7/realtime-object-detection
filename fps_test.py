import cv2
import time
import numpy as np

def test_camera_fps():
    """Test raw camera FPS without any processing"""
    print("Testing raw camera performance...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Test different resolutions
    resolutions = [
        (160, 120),
        (320, 240), 
        (640, 480),
        (1280, 720)
    ]
    
    for width, height in resolutions:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\nTesting {actual_width}x{actual_height}:")
        
        # Test raw capture FPS
        start_time = time.time()
        frame_count = 0
        
        for i in range(100):  # Test 100 frames
            ret, frame = cap.read()
            if ret:
                frame_count += 1
            else:
                break
        
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        print(f"  Raw capture FPS: {fps:.1f}")
        
        # Test with display
        start_time = time.time()
        frame_count = 0
        
        for i in range(100):
            ret, frame = cap.read()
            if ret:
                cv2.imshow('FPS Test', frame)
                cv2.waitKey(1)
                frame_count += 1
            else:
                break
        
        elapsed = time.time() - start_time
        fps_with_display = frame_count / elapsed if elapsed > 0 else 0
        
        print(f"  With display FPS: {fps_with_display:.1f}")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def test_opencv_performance():
    """Test OpenCV drawing performance"""
    print("\nTesting OpenCV drawing performance...")
    
    # Create test image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test rectangle drawing
    start_time = time.time()
    for i in range(1000):
        cv2.rectangle(img, (10, 10), (100, 100), (0, 255, 0), 2)
    elapsed = time.time() - start_time
    print(f"Rectangle drawing: {1000/elapsed:.0f} ops/sec")
    
    # Test text drawing
    start_time = time.time()
    for i in range(1000):
        cv2.putText(img, "Test", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    elapsed = time.time() - start_time
    print(f"Text drawing: {1000/elapsed:.0f} ops/sec")

if __name__ == "__main__":
    print("Performance Diagnostic Tool")
    print("=" * 40)
    
    test_camera_fps()
    test_opencv_performance()
    
    print("\nPerformance test completed!")
    print("Press 'q' during camera test to quit early.")

