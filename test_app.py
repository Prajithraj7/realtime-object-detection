#!/usr/bin/env python3
"""
Test script for Real-Time Object Detection Application
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import cv2
        print("✓ OpenCV imported successfully")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import torch
        print("✓ PyTorch imported successfully")
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import torchvision
        print("✓ TorchVision imported successfully")
    except ImportError as e:
        print(f"✗ TorchVision import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        from PIL import Image
        print("✓ Pillow imported successfully")
    except ImportError as e:
        print(f"✗ Pillow import failed: {e}")
        return False
    
    try:
        import ultralytics
        print("✓ Ultralytics imported successfully")
    except ImportError as e:
        print(f"✗ Ultralytics import failed: {e}")
        return False
    
    return True

def test_model_loading():
    """Test if YOLOv5 model can be loaded"""
    print("\nTesting model loading...")
    
    try:
        import torch
        model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        print("✓ YOLOv5 model loaded successfully")
        
        # Test a simple inference
        import numpy as np
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(test_image)
        print("✓ Model inference test passed")
        
        return True
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def test_camera_access():
    """Test camera access"""
    print("\nTesting camera access...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Camera access successful")
                print(f"  Frame shape: {frame.shape}")
            else:
                print("✗ Camera read failed")
                cap.release()
                return False
            cap.release()
        else:
            print("✗ Camera not accessible")
            return False
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False
    
    return True

def test_config_files():
    """Test if configuration files can be imported"""
    print("\nTesting configuration files...")
    
    try:
        from config import DETECTION_CONFIG, OBJECT_CATEGORIES, CLASS_TO_CATEGORY
        print("✓ Configuration files imported successfully")
        print(f"  Detection classes: {len(CLASS_TO_CATEGORY)}")
        print(f"  Object categories: {len(OBJECT_CATEGORIES)}")
    except Exception as e:
        print(f"✗ Configuration import failed: {e}")
        return False
    
    return True

def test_utility_functions():
    """Test utility functions"""
    print("\nTesting utility functions...")
    
    try:
        from utils import get_object_category, get_category_color, draw_bounding_box
        import numpy as np
        
        # Test category mapping
        category = get_object_category("person")
        assert category == "person", f"Expected 'person', got '{category}'"
        
        # Test color retrieval
        color = get_category_color("person")
        assert len(color) == 3, f"Expected 3 color values, got {len(color)}"
        
        # Test bounding box drawing
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        annotated_frame = draw_bounding_box(frame, [10, 10, 50, 50], "test", 0.9, "person")
        assert annotated_frame.shape == frame.shape, "Frame shape changed after annotation"
        
        print("✓ Utility functions working correctly")
    except Exception as e:
        print(f"✗ Utility functions test failed: {e}")
        return False
    
    return True

def main():
    """Run all tests"""
    print("Real-Time Object Detection - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Model Loading Test", test_model_loading),
        ("Camera Access Test", test_camera_access),
        ("Configuration Test", test_config_files),
        ("Utility Functions Test", test_utility_functions)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} PASSED")
            else:
                print(f"✗ {test_name} FAILED")
        except Exception as e:
            print(f"✗ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The application is ready to use.")
        print("\nTo run the application:")
        print("  python realtime_detection.py")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
        print("You may still be able to run the application, but some features might not work.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
