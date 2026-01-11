# Edge Device - Chainsaw Detection System

Raspberry Pi-based edge device for real-time chainsaw sound detection using TensorFlow Lite.

## Quick Start (2 Minutes)

### 1. Edit Configuration (Only 3 Values!)
```bash
nano device_config.ini
```

Update **only these 3 values** (everything else is hardcoded in the code):
```ini
[Device]
DEVICE_ID = device_001                           # Your device name
DEVICE_TOKEN = your_token_here                   # From backend admin
API_BASE_URL = http://10.38.72.172:8000/api/v1  # Your backend URL
```

**That's it!** All other settings (audio, model, detection threshold, etc.) are configured in the code with sensible defaults.

### 2. Install Dependencies
```bash
pip3 install tflite-runtime sounddevice psutil requests numpy
```

### 3. Run Detection
```bash
python3 live_with_api.py
```

---

## Configuration Details

### What's in device_config.ini (3 values only)
- `DEVICE_ID`: Unique identifier for this device
- `DEVICE_TOKEN`: Authentication token from backend
- `API_BASE_URL`: Backend server URL

### What's hardcoded in the code
- **Audio**: 16kHz sample rate, 1.0s chunks, 0.5s hop, mic_boosted input
- **Model**: model_quant_f16_nov10_2.0.tflite, 0.65 threshold
- **Detection**: 2-second confirmation (4 consecutive detections)
- **API**: /detections/edge endpoint, 5s timeout
- **Heartbeat**: 10s during boot (first 60s), then 30s intervals
- **Queue**: detection_queue.db, 10s processing interval

If you need to change these defaults, edit the `Config` class in `live_with_api.py`.

---

## Real-Time Output Example

```
[INFERENCE]    Quiet    | Conf: 0.1234 | Streak: 0/4
[INFERENCE]    Quiet    | Conf: 0.0987 | Streak: 0/4
[INFERENCE] 🚨 CHAINSAW | Conf: 0.8234 | Streak: 1/4
[INFERENCE] 🚨 CHAINSAW | Conf: 0.7956 | Streak: 2/4
[INFERENCE] 🚨 CHAINSAW | Conf: 0.8145 | Streak: 3/4
[INFERENCE] 🚨 CHAINSAW | Conf: 0.7823 | Streak: 4/4

[DETECTION] ✅ CONFIRMED! Average confidence: 0.8039

[API] ✅ Detection sent | Confidence: 0.8039
[HEARTBEAT] ✅ Sent (Battery: 85%)
```

---

## How It Works

**Detection Pipeline:**
1. **Audio Stream** - Capture 16kHz audio from INMP441 microphone
2. **Inference** - Run FP16 model on 1-second chunks (~70ms per run)
3. **Threshold Check** - Is confidence > 0.65?
4. **Confirmation** - 4 consecutive detections = 2 seconds
5. **API POST** - Send to backend with timestamp & battery
6. **Offline Queue** - Store & retry if network fails

---

## Files

| File | Purpose |
|------|---------|
| `live_with_api.py` | Main detection engine |
| `device_config.ini` | Configuration (EDIT THIS!) |
| `detection_queue.py` | Offline storage & retry |
| `model_quant_f16_nov10_2.0.tflite` | ML model (2.04 MB) |
| `live.py` | Legacy (reference only) |
| `inference_latency_test.py` | Test script |

---

## Performance

| Metric | Value |
|--------|-------|
| Inference Latency | 50-80ms |
| Confirmation Time | 2.0 seconds |
| Total Detection Time | ~2.5 seconds |
| False Positive Reduction | ~80% |
| CPU Usage | 45-50% |
| RAM Usage | 600-650 MB |
| Model Size | 2.04 MB |

---

## Configuration Reference

### Detection Settings (in device_config.ini)

```ini
[Detection]
# 2 seconds = 4 consecutive 0.5s hops
ALERT_WINDOW_S = 2.0
ALERT_CONFIRMATION_THRESHOLD = 4

[Model]
# Confidence threshold (0.0 - 1.0)
DETECTION_THRESHOLD = 0.65

[API]
# Backend server
API_BASE_URL = http://10.38.72.172:8000/api/v1
API_ENDPOINT_DETECTIONS = /detections/edge
API_ENDPOINT_HEARTBEAT = /devices/{device_id}/heartbeat
REQUEST_TIMEOUT_S = 5
```

---

## Troubleshooting

### Audio device not found
```bash
# List available audio devices
arecord -l

# Update INPUT_DEVICE_NAME in device_config.ini
```

### Model file not found
```bash
# Make sure model file is in same directory as live_with_api.py
ls -la model_quant_f16_nov10_2.0.tflite
```

### Cannot connect to backend
```bash
# Check backend is running
curl http://backend.ip:8000/api/v1/health

# Detections will be queued offline and sent when connection returns
```

### High CPU usage
- Reduce model input size (if possible)
- Increase HOP_DURATION_S (reduce inference frequency)

---

## API Integration

### Detection POST Request

```json
POST /api/v1/detections/edge
Authorization: Bearer {DEVICE_TOKEN}
Content-Type: application/json

{
  "device_id": "device_001",
  "detection_type": "chainsaw",
  "confidence": 0.8039,
  "detected_at": "2025-11-24T15:30:45.123456Z",
  "detection_latitude": 0.0,
  "detection_longitude": 0.0,
  "device_latitude": 0.0,
  "device_longitude": 0.0,
  "device_battery_level": 85
}
```

### Heartbeat POST Request

```json
POST /api/v1/devices/{device_id}/heartbeat
Authorization: Bearer {DEVICE_TOKEN}
Content-Type: application/json

{
  "status": "online",
  "battery_level": 85,
  "latitude": 0.0,
  "longitude": 0.0
}
```

---

## System Architecture

```
[Microphone] 
    ↓ 16kHz audio
[Audio Buffer] (1.0s, 0.5s hop)
    ↓ 
[TFLite Model] (70ms inference)
    ↓
[Confidence Check] (threshold: 0.65)
    ↓
[Detection History] (4 consecutive?)
    ├─ NO → Continue monitoring
    └─ YES → Calculate average confidence
           ↓
        [API Thread] (send detection)
           ├─ SUCCESS → Mark sent
           └─ FAIL → Store in queue
                      ↓
                   [Retry Thread] (periodic retry)
```

---

## Notes

- All times are in UTC (ISO 8601 format)
- Detections are automatically confirmed after 2 seconds
- Failed detections are queued locally and retried when connection returns
- Battery level is sampled at each heartbeat
- GPS coordinates default to (0.0, 0.0) - update if GPS available
