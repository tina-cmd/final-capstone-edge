#!/bin/bash
# Quick setup and validation script for edge detection system
# Run this before first deployment

echo "================================================"
echo "Edge Detection System - Setup & Validation"
echo "================================================"
echo ""

# Check Python version
echo "[1/6] Checking Python version..."
python3 --version
if [ $? -ne 0 ]; then
    echo "❌ Python3 not found. Install with: sudo apt-get install python3"
    exit 1
fi
echo "✅ Python3 found"
echo ""

# Check required files
echo "[2/6] Checking required files..."
required_files=("device_config.ini" "live_with_api.py" "detection_queue.py" "model_quant_f16_nov10_2.0.tflite")
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✅ $file"
    else
        echo "  ❌ $file - MISSING!"
        exit 1
    fi
done
echo ""

# Check Python dependencies
echo "[3/6] Checking Python dependencies..."
python3 << EOF
import sys
required = {
    'tflite_runtime': 'tflite-runtime',
    'numpy': 'numpy',
    'sounddevice': 'sounddevice',
    'psutil': 'psutil',
    'requests': 'requests',
    'configparser': 'configparser',
}

missing = []
for module, package in required.items():
    try:
        __import__(module)
        print(f"  ✅ {package}")
    except ImportError:
        print(f"  ❌ {package} - MISSING!")
        missing.append(package)

if missing:
    print(f"\nInstall missing packages with:")
    print(f"  pip3 install {' '.join(missing)}")
    sys.exit(1)
EOF
if [ $? -ne 0 ]; then
    echo ""
    exit 1
fi
echo ""

# Validate configuration
echo "[4/6] Validating device_config.ini..."
python3 << EOF
from live_with_api import ConfigLoader
try:
    cfg = ConfigLoader("device_config.ini")
    print(f"  ✅ Device ID: {cfg.device_id}")
    print(f"  ✅ API Base URL: {cfg.api_base_url}")
    print(f"  ✅ Audio Device: {cfg.input_device_name}")
    print(f"  ✅ Model: {cfg.model_path}")
    print(f"  ✅ Detection Threshold: {cfg.detection_threshold}")
except Exception as e:
    print(f"  ❌ Configuration error: {e}")
    exit(1)
EOF
if [ $? -ne 0 ]; then
    exit 1
fi
echo ""

# Check audio devices
echo "[5/6] Checking audio devices..."
audio_device=$(grep "INPUT_DEVICE_NAME" device_config.ini | cut -d'=' -f2 | xargs)
echo "  Looking for device: $audio_device"
arecord -l 2>/dev/null | grep -q "$audio_device"
if [ $? -eq 0 ]; then
    echo "  ✅ Audio device found"
else
    echo "  ⚠️  Audio device '$audio_device' not found in arecord -l"
    echo "     Run 'arecord -l' to find your device name"
fi
echo ""

# Summary
echo "[6/6] Setup Summary"
echo "================================================"
echo "✅ All checks passed! Ready for deployment"
echo ""
echo "To start detection system:"
echo "  python3 live_with_api.py"
echo ""
echo "To run in background:"
echo "  nohup python3 live_with_api.py > detection.log 2>&1 &"
echo ""
echo "To monitor in real-time:"
echo "  tail -f detection.log"
echo ""
echo "Configuration file: device_config.ini"
echo "Documentation: CONFIGURATION_GUIDE.md"
echo "================================================"
