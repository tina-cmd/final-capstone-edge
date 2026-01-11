# 🎯 EDGE DEVICE - WHAT YOU ACTUALLY NEED

## Essential Files (MUST HAVE) ⭐

### 1. **live_with_api.py** (20.7 KB) - **RUN THIS** ⭐⭐⭐
- **What it does:** Main detection system with API integration
- **Must have:** YES - This is your system
- **Action:** Run this file: `python3 live_with_api.py`
- **Contents:**
  - Audio input streaming
  - Model inference
  - 2-second confirmation (4 consecutive)
  - Threaded API posting
  - Heartbeat monitoring
  - Offline queue support

### 2. **device_config.ini** (1.4 KB) - **EDIT THIS** ⭐⭐⭐
- **What it does:** Configuration file
- **Must have:** YES - System won't work without it
- **Action:** Edit these 4 values:
  ```ini
  DEVICE_ID = your_device_id
  DEVICE_TOKEN = your_token
  API_BASE_URL = http://backend.ip:8000/api/v1
  INPUT_DEVICE_NAME = mic_boosted
  ```
- **Contents:** All system settings in 7 sections

### 3. **detection_queue.py** (6.5 KB) - AUTO-USED ⭐
- **What it does:** Offline storage for failed detections
- **Must have:** YES - System imports this automatically
- **Action:** Just keep it in same folder
- **Used by:** live_with_api.py automatically

### 4. **model_quant_f16_nov10_2.0.tflite** (2090 KB) - ML MODEL ⭐
- **What it does:** The actual chainsaw detection model
- **Must have:** YES - This is what does the detection
- **Action:** Just keep it in same folder
- **Used by:** live_with_api.py automatically

---

## Optional Files (NICE TO HAVE) 📚

### 5. **README.md** (4.9 KB)
- **What it does:** Quick start documentation
- **Must have:** NO (but helpful)
- **Use:** Read if you need setup help
- **Contains:** Quick start, performance metrics, API examples

### 6. **inference_latency_test.py** (9.4 KB)
- **What it does:** Test script to measure latency
- **Must have:** NO (optional testing)
- **Use:** Run if you want to measure performance
- **Command:** `python3 inference_latency_test.py`

### 7. **setup.sh** (3.1 KB)
- **What it does:** Installation script
- **Must have:** NO (manual install is fine)
- **Use:** Run if you want automated setup
- **Command:** `bash setup.sh`

---

## Reference Files (CAN DELETE) 🗑️

### 8. **live.py** (18.8 KB)
- **What it does:** Old version (reference only)
- **Must have:** NO - Can delete
- **Use:** Only if you want to compare old code
- **Status:** Superseded by live_with_api.py

### 9. **setup raspberry pi for tflite-runtime** (1.9 KB)
- **What it does:** Setup notes/guide
- **Must have:** NO - Can delete
- **Use:** Only if you need Raspberry Pi setup help
- **Status:** Reference documentation

---

## 📋 THE BARE MINIMUM

To run your system on Raspberry Pi, you need ONLY these 4 files:

```
MUST HAVE:
├── live_with_api.py ..................... (main system)
├── device_config.ini .................... (configuration)
├── detection_queue.py ................... (offline queue)
└── model_quant_f16_nov10_2.0.tflite .... (ML model)

OPTIONAL:
├── README.md ............................ (documentation)
└── inference_latency_test.py ............ (testing)
```

**Total essential size: ~2.13 MB** (mostly model file)

---

## 🚀 QUICK START

### Copy to Raspberry Pi
```bash
scp -r ~/edge-device/* pi@raspberrypi.local:~/chainsaw-detector/
```

### On Raspberry Pi
```bash
cd ~/chainsaw-detector

# Edit config
nano device_config.ini
# Update: DEVICE_ID, DEVICE_TOKEN, API_BASE_URL, INPUT_DEVICE_NAME

# Install dependencies
pip3 install tflite-runtime sounddevice psutil requests numpy

# Run system
python3 live_with_api.py
```

That's it! You'll see real-time output.

---

## 📊 File Reference Table

| File | Size | Essential | Action | Use Case |
|------|------|-----------|--------|----------|
| **live_with_api.py** | 20.7 KB | ⭐⭐⭐ MUST | Run | Main system |
| **device_config.ini** | 1.4 KB | ⭐⭐⭐ MUST | Edit | Settings |
| **detection_queue.py** | 6.5 KB | ⭐⭐⭐ MUST | Keep | Offline queue |
| **model_*.tflite** | 2090 KB | ⭐⭐⭐ MUST | Keep | Detection model |
| README.md | 4.9 KB | ⭐ Optional | Read | Documentation |
| inference_latency_test.py | 9.4 KB | ⭐ Optional | Run | Testing |
| setup.sh | 3.1 KB | ⭐ Optional | Run | Installation |
| live.py | 18.8 KB | Delete | - | Old version |
| setup notes | 1.9 KB | Delete | - | Reference |

---

## ✅ Deployment Checklist

```
BEFORE RUNNING:
☐ Copy 4 essential files to Raspberry Pi
☐ Edit device_config.ini (4 values)
☐ Install Python packages (pip3 install ...)
☐ Verify microphone is connected

AFTER STARTING:
☐ Run: python3 live_with_api.py
☐ See real-time console output
☐ Monitor for detection streaks
☐ Verify API messages appear
☐ Check dashboard for alerts
```

---

## 🎯 In One Sentence

**You need: live_with_api.py (system) + device_config.ini (settings) + detection_queue.py (queue) + model file (AI). Run it.**

---

## 💡 Pro Tips

1. **Config file is critical** - Without it, system won't even start
2. **Model file is large** - 2.09 MB but necessary (don't lose it)
3. **Inference happens automatically** - You just edit config and run
4. **Errors are clear** - If something's wrong, console tells you what
5. **Threading is silent** - You see detection output but API runs in background

---

## ❌ What You Can Delete

- `live.py` - Old version (keep live_with_api.py instead)
- `setup raspberry pi for tflite-runtime` - Just reference notes
- All `.md` documentation files in edge-device (if you have START_HERE.md elsewhere)

**Recommended minimum edge-device folder:**
```
edge-device/
├── live_with_api.py           ← KEEP
├── device_config.ini          ← KEEP
├── detection_queue.py         ← KEEP
├── model_quant_f16_nov10_2.0.tflite ← KEEP
├── README.md                  ← OPTIONAL (keep for reference)
└── inference_latency_test.py  ← OPTIONAL (for testing)
```

---

**Status: ✅ 4 Essential Files, Rest Are Optional**
