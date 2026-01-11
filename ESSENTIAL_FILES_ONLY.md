# 🎯 EDGE DEVICE - THE SHORT ANSWER

## Files You REALLY Need (4 Files Only)

### 1. **live_with_api.py** 
```
YOUR MAIN SYSTEM - RUN THIS FILE
Command: python3 live_with_api.py
```

### 2. **device_config.ini**
```
YOUR CONFIGURATION - EDIT THIS FILE BEFORE RUNNING
Edit: DEVICE_ID, DEVICE_TOKEN, API_BASE_URL, INPUT_DEVICE_NAME
```

### 3. **detection_queue.py**
```
OFFLINE STORAGE - KEEP THIS FILE
System imports it automatically
```

### 4. **model_quant_f16_nov10_2.0.tflite**
```
THE AI MODEL - KEEP THIS FILE
The file that detects chainsaw sounds
```

---

## That's It! 🚀

**Everything else in edge-device/ folder is optional or can be deleted.**

---

## Quick Deployment

```bash
# 1. Copy these 4 files to Raspberry Pi

# 2. Edit device_config.ini
nano device_config.ini

# 3. Install
pip3 install tflite-runtime sounddevice psutil requests numpy

# 4. Run
python3 live_with_api.py

# 5. Done! Check dashboard for detections
```

---

## Optional Files

- **README.md** → Read if you need help
- **inference_latency_test.py** → Test performance (optional)
- **setup.sh** → Auto-install script (optional)

---

## Delete These (Old/Reference)

- **live.py** → Old version, not needed
- **setup raspberry pi for tflite-runtime** → Just reference notes

---

**Total essential size: ~2.13 MB** (mostly the model file)

**Status: Ready to deploy! ✅**
