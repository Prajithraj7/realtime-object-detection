#!/usr/bin/env python3
"""
Installation script for Real-Time Object Detection Application
"""

import subprocess
import sys
import os
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"Python version: {sys.version.split()[0]} ✓")
    return True

def install_requirements():
    """Install required packages"""
    print("\nInstalling required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ All packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing packages: {e}")
        return False

def test_imports():
    """Test if all required modules can be imported"""
    print("\nTesting imports...")
    required_modules = [
        "cv2",
        "torch", 
        "torchvision",
        "numpy",
        "PIL",
        "ultralytics"
    ]
    
    failed_imports = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError:
            print(f"✗ {module}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\nFailed to import: {', '.join(failed_imports)}")
        return False
    
    print("✓ All imports successful")
    return True

def test_camera():
    """Test if camera is accessible"""
    print("\nTesting camera access...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera is accessible")
            cap.release()
            return True
        else:
            print("✗ Camera not accessible")
            return False
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("\nCreating directories...")
    directories = [
        "outputs",
        "outputs/screenshots", 
        "outputs/videos",
        "models"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")

def main():
    """Main installation process"""
    print("Real-Time Object Detection - Installation Script")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("\nInstallation failed. Please check the error messages above.")
        return False
    
    # Test imports
    if not test_imports():
        print("\nSome modules failed to import. Please check your installation.")
        return False
    
    # Test camera (optional)
    camera_ok = test_camera()
    if not camera_ok:
        print("\nWarning: Camera test failed. You may need to:")
        print("- Check if your camera is connected")
        print("- Grant camera permissions to your application")
        print("- Close other applications using the camera")
    
    print("\n" + "=" * 50)
    print("Installation completed!")
    print("\nTo run the application:")
    print("  python realtime_detection.py")
    print("\nFor help:")
    print("  python realtime_detection.py --help")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
