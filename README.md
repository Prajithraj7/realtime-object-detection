# Real-Time Object Detection Application

A comprehensive real-time object detection system that can detect people, everyday objects, and traffic signs using YOLOv5. This application provides real-time detection with customizable confidence thresholds and supports both webcam and video file inputs.

## Features

- **Real-time Detection**: Live object detection from webcam or video files
- **Comprehensive Object Classes**: Detects 80+ COCO classes including:
  - **People**: Person detection
  - **Everyday Objects**: Books, apples, bottles, cups, phones, laptops, etc.
  - **Traffic Signs**: Stop signs, traffic lights, parking meters
  - **Vehicles**: Cars, trucks, buses, motorcycles, bicycles
  - **Animals**: Dogs, cats, birds, horses, etc.
  - **Food Items**: Apples, bananas, pizza, sandwiches, etc.
- **Color-coded Detection**: Different colors for different object categories
- **Performance Monitoring**: Real-time FPS display
- **Screenshot Capture**: Save detection screenshots
- **Video Recording**: Record detection sessions
- **GPU Acceleration**: Automatic CUDA support when available

## Installation

### Prerequisites

- Python 3.7 or higher
- Webcam (for real-time detection)
- Internet connection (for first-time model download)

### Setup

1. **Clone or download this project**
   ```bash
   git clone <repository-url>
   cd realtime_detection
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python realtime_detection.py --help
   ```

## Usage

### Basic Usage

**Start real-time detection with webcam:**
```bash
python realtime_detection.py
```

**Use a video file:**
```bash
python realtime_detection.py --source path/to/video.mp4
```

### Advanced Usage

**Custom confidence threshold:**
```bash
python realtime_detection.py --confidence 0.7
```

**Force CPU usage:**
```bash
python realtime_detection.py --device cpu
```

**Save detection video:**
```bash
python realtime_detection.py --save --output my_detection.mp4
```

**Complete example:**
```bash
python realtime_detection.py --source 0 --confidence 0.6 --device auto --save --output detection_output.mp4
```

### Command Line Arguments

- `--source`: Video source (0 for webcam, or path to video file)
- `--confidence`: Confidence threshold for detections (0.0-1.0, default: 0.5)
- `--device`: Device to run on ('auto', 'cpu', 'cuda')
- `--save`: Save output video
- `--output`: Output video path (default: output.mp4)

### Controls During Detection

- **'q'**: Quit the application
- **'s'**: Save a screenshot
- **'c'**: Print current detections to console

## Detected Object Categories

### People
- Person

### Traffic Signs & Signals
- Stop sign
- Traffic light
- Parking meter

### Everyday Objects
- Book, laptop, phone, keyboard, mouse
- Bottle, cup, wine glass, bowl
- Chair, couch, bed, dining table
- Clock, vase, scissors, teddy bear

### Food Items
- Apple, banana, orange
- Pizza, sandwich, hot dog
- Cake, donut
- Broccoli, carrot

### Vehicles
- Car, truck, bus, motorcycle, bicycle
- Airplane, train, boat

### Animals
- Dog, cat, bird, horse, sheep, cow
- Elephant, bear, zebra, giraffe

## Performance Tips

1. **GPU Acceleration**: The application automatically uses CUDA if available for faster processing
2. **Confidence Threshold**: Lower values detect more objects but may include false positives
3. **Resolution**: Lower camera resolution improves FPS
4. **Lighting**: Good lighting conditions improve detection accuracy

## Troubleshooting

### Common Issues

**"Could not open video source"**
- Ensure your webcam is connected and not used by another application
- Check if the video file path is correct

**"Error loading YOLOv5 model"**
- Ensure you have internet connection for first-time model download
- Check if PyTorch is properly installed

**Low FPS performance**
- Try using `--device cpu` if GPU is causing issues
- Reduce camera resolution
- Increase confidence threshold

**CUDA out of memory**
- Use `--device cpu` to force CPU usage
- Close other GPU-intensive applications

### System Requirements

**Minimum:**
- 4GB RAM
- CPU with SSE4.2 support
- Webcam or video file

**Recommended:**
- 8GB+ RAM
- NVIDIA GPU with CUDA support
- High-resolution webcam

## File Structure

```
realtime_detection/
├── realtime_detection.py    # Main application
├── requirements.txt         # Dependencies
├── README.md               # This file
├── config.py               # Configuration settings
├── utils.py                # Utility functions
└── output.mp4              # Output video (if saved)
```

## Technical Details

- **Model**: YOLOv5s (small version for real-time performance)
- **Framework**: PyTorch
- **Computer Vision**: OpenCV
- **Detection Classes**: 80 COCO classes
- **Input Resolution**: Automatically resized by YOLOv5
- **Output Format**: Bounding boxes with labels and confidence scores

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this application.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- YOLOv5 by Ultralytics
- COCO dataset for object classes
- OpenCV community
- PyTorch team
