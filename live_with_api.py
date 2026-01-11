#!/usr/bin/env python3
"""
Edge AI Chainsaw Detection with API Integration
- Real-time audio inference
- Confidence accumulation detection (replaces consecutive counting)
- Handles gaps and variability in chainsaw sounds
- Threaded API posting
- Offline detection queue
- Device heartbeat

SETUP:
  1. Edit device_config.ini with your device credentials
  2. pip3 install tflite-runtime numpy sounddevice psutil requests
  3. python3 live_with_api.py
"""

import os
import sys
import threading
import queue
import time
import configparser
import json
from datetime import datetime
from typing import Optional, Tuple
import numpy as np
import psutil

# Set ALSA environment for device names like 'mic_boosted'
os.environ['PA_ALSA_PLUGHW'] = '1'

# Audio
try:
    import sounddevice as sd
except ImportError:
    print("[ERROR] sounddevice not installed. Run: pip3 install sounddevice")
    sys.exit(1)

# GPS
try:
    import serial
    import pynmea2
except ImportError:
    print("[WARNING] GPS libraries not installed. GPS will be disabled.")
    print("          Run: pip3 install pyserial pynmea2")
    serial = None
    pynmea2 = None

# TFLite
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    print("[ERROR] tflite-runtime not installed. Run: pip3 install tflite-runtime")
    sys.exit(1)

# API
try:
    import requests
except ImportError:
    print("[ERROR] requests not installed. Run: pip3 install requests")
    sys.exit(1)

# Detection Queue (optional - if not available, will operate without offline persistence)
try:
    from detection_queue import get_queue
    HAS_DETECTION_QUEUE = True
except ImportError:
    print("[WARNING] detection_queue.py not found. Offline queue disabled.")
    HAS_DETECTION_QUEUE = False
    def get_queue():
        return None

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Configuration with hardcoded defaults, only reads device_id, token, and API URL from INI"""
    
    def __init__(self, config_file="device_config.ini"):
        self.config_file = config_file
        self.config = configparser.ConfigParser()
        
        if not os.path.exists(config_file):
            print(f"[ERROR] Config file not found: {config_file}")
            sys.exit(1)
        
        self.config.read(config_file)
        self._validate()
        print(f"[CONFIG] Loaded from {config_file}")
    
    def _validate(self):
        """Validate required section"""
        if 'Device' not in self.config:
            print(f"[ERROR] Missing section: [Device]")
            sys.exit(1)
        
        required_keys = ['DEVICE_ID', 'DEVICE_TOKEN', 'API_BASE_URL']
        for key in required_keys:
            if not self.config.has_option('Device', key):
                print(f"[ERROR] Missing key in [Device]: {key}")
                sys.exit(1)
    
    # =========================================================================
    # FROM CONFIG FILE (device_config.ini)
    # =========================================================================
    
    @property
    def device_id(self) -> str:
        return self.config.get('Device', 'DEVICE_ID')
    
    @property
    def device_token(self) -> str:
        return self.config.get('Device', 'DEVICE_TOKEN')
    
    @property
    def api_base_url(self) -> str:
        return self.config.get('Device', 'API_BASE_URL')
    
    # =========================================================================
    # HARDCODED DEFAULTS (everything else is in code)
    # =========================================================================
    
    # API Endpoints
    @property
    def api_detections_endpoint(self) -> str:
        return "/api/v1/detections/edge"
    
    @property
    def api_heartbeat_endpoint(self) -> str:
        return "/api/v1/devices/{device_id}/heartbeat"
    
    @property
    def api_timeout_s(self) -> int:
        return 5
    
    # Audio Configuration
    @property
    def sample_rate(self) -> int:
        return 16000
    
    @property
    def chunk_duration_s(self) -> float:
        return 1.0
    
    @property
    def hop_duration_s(self) -> float:
        return 0.5
    
    @property
    def input_device_name(self) -> str:
        return "mic_boosted"
    
    # Model Configuration
    @property
    def model_path(self) -> str:
        return "model_quant_f16_nov10_2.0.tflite"
    
    @property
    def detection_threshold(self) -> float:
        return 0.65
    
    # Detection Confirmation (2 seconds = 4 consecutive 0.5s detections)
    @property
    def alert_window_s(self) -> float:
        return 2.0
    
    @property
    def alert_confirmation_threshold(self) -> int:
        return 4
    
    # Queue Configuration
    @property
    def queue_db_name(self) -> str:
        return "detection_queue.db"
    
    @property
    def queue_process_interval_s(self) -> int:
        return 10
    
    @property
    def queue_batch_limit(self) -> int:
        return 3
    
    # Heartbeat Configuration
    @property
    def heartbeat_interval_boot_s(self) -> int:
        return 10  # During first 60 seconds
    
    @property
    def heartbeat_interval_boot_duration_s(self) -> int:
        return 60
    
    @property
    def heartbeat_interval_normal_s(self) -> int:
        return 30  # After boot period
    
    # Confidence Accumulation Configuration (replaces consecutive detection)
    @property
    def confidence_accumulation_window_s(self) -> float:
        return 2.0  # Time window for accumulation
    
    @property
    def confidence_accumulation_threshold(self) -> float:
        return 1.0  # Energy threshold for confirmation (lowered from 2.5 to match real patterns)
    
    # GPS Configuration
    @property
    def gps_port(self) -> str:
        return '/dev/serial0'
    
    @property
    def gps_baudrate(self) -> int:
        return 9600
    
    def print_summary(self):
        """Print configuration summary"""
        print("\n" + "="*70)
        print("CONFIGURATION SUMMARY")
        print("="*70)
        print(f"Device ID:              {self.device_id}")
        print(f"API Base URL:           {self.api_base_url}")
        print(f"Audio Device:           {self.input_device_name}")
        print(f"Model:                  {self.model_path}")
        print(f"Detection Threshold:    {self.detection_threshold}")
        print(f"Confirmation:           {self.alert_confirmation_threshold} detections ({self.alert_window_s}s)")
        print("="*70 + "\n")

# =============================================================================
# GPS HANDLER (Threaded)
# =============================================================================

class GPSHandler:
    """Reads GPS data in a separate thread to avoid blocking audio processing."""
    
    def __init__(self, port: str, baudrate: int):
        self.port = port
        self.baudrate = baudrate
        self.latitude = 0.0
        self.longitude = 0.0
        self.num_sats = 0
        self.has_fix = False
        self.running = True
        self._messages_received = 0
        self._valid_fixes = 0
        
        # Check if GPS libraries are available
        if serial is None or pynmea2 is None:
            print("[GPS] ⚠️  Libraries not available. GPS disabled.")
            print("[GPS] Install with: pip3 install pyserial pynmea2")
            self.running = False
            return
        
        # Check if port exists
        if not os.path.exists(self.port):
            print(f"[GPS] ⚠️  Port {self.port} not found. GPS disabled.")
            print(f"[GPS] Check raspi-config: Interface Options > Serial Port")
            self.running = False
            return
        
        # Start GPS reading thread
        self.thread = threading.Thread(target=self._read_gps_loop, daemon=True)
        self.thread.start()
        print(f"[GPS] ✅ Started on {self.port} @ {self.baudrate} baud")
        print(f"[GPS] Waiting for fix (this may take 1-5 minutes outdoors)...")
    
    def _read_gps_loop(self):
        """Background thread that continuously reads GPS data"""
        try:
            with serial.Serial(self.port, baudrate=self.baudrate, timeout=0.5) as ser:
                # Clear buffers to discard old data
                ser.flushInput()
                ser.flushOutput()
                time.sleep(0.5)
                
                last_status_print = time.time()
                
                while self.running:
                    try:
                        line = ser.readline().decode('utf-8', errors='ignore').strip()
                        if not line:
                            continue
                        
                        # Parse NMEA sentences (GGA or RMC)
                        if line.startswith('$GP') or line.startswith('$GN'):
                            self._messages_received += 1
                            
                            try:
                                msg = pynmea2.parse(line)
                                
                                # Only process GGA or RMC messages
                                if msg.sentence_type not in ['GGA', 'RMC']:
                                    continue
                                
                                # Check for valid fix with proper validation
                                # GGA: Check latitude != 0 AND gps_qual > 0 (0=No fix, 1=GPS fix, 2=DGPS fix)
                                is_valid_gga = (
                                    msg.sentence_type == 'GGA' and 
                                    getattr(msg, 'latitude', 0.0) != 0.0 and 
                                    getattr(msg, 'gps_qual', 0) > 0
                                )
                                
                                # RMC: Check latitude != 0 AND status == 'A' (A=Active/Valid, V=Void/Invalid)
                                is_valid_rmc = (
                                    msg.sentence_type == 'RMC' and 
                                    getattr(msg, 'latitude', 0.0) != 0.0 and 
                                    getattr(msg, 'status', 'V') == 'A'
                                )
                                
                                if is_valid_gga or is_valid_rmc:
                                    lat = float(msg.latitude)
                                    lon = float(msg.longitude)
                                    
                                    # Update coordinates
                                    self.latitude = lat
                                    self.longitude = lon
                                    self.num_sats = getattr(msg, 'num_satellites', 0)
                                    self._valid_fixes += 1
                                    
                                    # Mark as having fix only on first acquisition
                                    if not self.has_fix:
                                        print(f"\n[GPS] ✅ FIX ACQUIRED! Lat: {lat:.6f}, Lon: {lon:.6f}, Sats: {self.num_sats}")
                                    
                                    self.has_fix = True
                                else:
                                    # Print searching status every 10 seconds if no fix
                                    if not self.has_fix and (time.time() - last_status_print) > 10:
                                        print(f"[GPS] Searching for fix... ({self._messages_received} messages received)")
                                        last_status_print = time.time()
                            
                            except pynmea2.ParseError:
                                # Skip lines with incomplete/empty fields
                                pass
                        
                        # Small sleep to prevent 100% CPU usage
                        time.sleep(0.001)
                    
                    except serial.SerialException:
                        time.sleep(5)  # Wait before retry
        
        except Exception as e:
            print(f"[GPS] Thread stopped: {e}")
    
    def get_coords(self) -> Tuple[float, float, bool]:
        """Get current GPS coordinates and fix status"""
        return self.latitude, self.longitude, self.has_fix
    
    def stop(self):
        """Stop GPS reading thread"""
        self.running = False

# =============================================================================
# MODEL INFERENCE
# =============================================================================

def load_model(model_path: str) -> Tuple:
    """Load TFLite model and get I/O details"""
    print(f"[MODEL] Loading: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)
    
    try:
        interpreter = tflite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"[MODEL] ✅ Loaded | Input shape: {input_details[0]['shape']}")
        return interpreter, input_details, output_details
    
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(1)

def run_inference(interpreter, input_details, output_details, audio_chunk: np.ndarray) -> float:
    """Run inference on audio chunk"""
    input_tensor = np.expand_dims(audio_chunk, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    confidence = interpreter.get_tensor(output_details[0]['index'])[0][0]
    return float(confidence)

# =============================================================================
# API COMMUNICATION (Threaded)
# =============================================================================

class APIWorker:
    """Background worker for API requests"""
    
    def __init__(self, cfg: Config, gps: GPSHandler):
        self.cfg = cfg
        self.gps = gps
        self.queue = get_queue() if HAS_DETECTION_QUEUE else None
        
        # Check if queue initialized properly
        if self.queue is None and HAS_DETECTION_QUEUE:
            print("[WARNING] Offline queue failed to initialize - detections will not be queued for retry")
        elif not HAS_DETECTION_QUEUE:
            print("[INFO] Offline queue module not available - detections sent directly only")
        
        self.detection_queue = queue.Queue()  # Local queue for thread
        self.api_url = f"{cfg.api_base_url}{cfg.api_detections_endpoint}"
        self.heartbeat_url = f"{cfg.api_base_url}{cfg.api_heartbeat_endpoint.format(device_id=cfg.device_id)}"
        self.headers = {
            "Authorization": f"Bearer {cfg.device_token}",
            "Content-Type": "application/json"
        }
        self.running = False
        self.thread = None
        self.start_time = time.time()
        self.last_heartbeat = time.time()
        self.last_gps_coords = (0.0, 0.0, False)  # Fallback: (lat, lon, has_fix)
    
    def start(self):
        """Start API worker thread"""
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()
        print("[API] Worker thread started")
    
    def stop(self):
        """Stop API worker thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        print("[API] Worker thread stopped")
    
    def add_detection(self, confidence: float, latitude: float, longitude: float):
        """Queue detection for sending"""
        self.detection_queue.put({
            'confidence': confidence,
            'latitude': latitude,
            'longitude': longitude,
            'timestamp': datetime.utcnow().isoformat() + 'Z'
        })
    
    def force_heartbeat(self):
        """Force an immediate heartbeat (called after detection)"""
        # Send heartbeat in a separate thread to avoid blocking
        threading.Thread(target=self._send_heartbeat, daemon=True).start()
    
    def _worker_loop(self):
        """Background worker loop"""
        while self.running:
            try:
                # Process queued detections (non-blocking)
                try:
                    detection = self.detection_queue.get(timeout=0.5)
                    self._send_detection(detection)
                except queue.Empty:
                    pass
                
                # Send heartbeat periodically
                now = time.time()
                boot_duration = self.cfg.heartbeat_interval_boot_duration_s
                
                # Use boot interval for first N seconds, then normal interval
                if now - self.start_time < boot_duration:
                    heartbeat_interval = self.cfg.heartbeat_interval_boot_s
                else:
                    heartbeat_interval = self.cfg.heartbeat_interval_normal_s
                
                if now - self.last_heartbeat > heartbeat_interval:
                    self._send_heartbeat()
                    self.last_heartbeat = now
                
                # Process offline queue periodically (only if queue is available)
                if self.queue is not None and int(now) % self.cfg.queue_process_interval_s == 0:
                    self._process_offline_queue()
            
            except Exception as e:
                print(f"[API] Worker error: {e}")
                time.sleep(0.1)
    
    def _send_detection(self, detection: dict) -> bool:
        """Send detection to backend"""
        payload = {
            "device_id": self.cfg.device_id,
            "ml_confidence": detection['confidence'],
            "detection_latitude": detection['latitude'],
            "detection_longitude": detection['longitude'],
            "device_latitude": detection['latitude'],
            "device_longitude": detection['longitude'],
            "device_battery_level": self._get_battery_level()
        }
        
        print(f"\n[API] Attempting to send detection to {self.api_url}")
        print(f"[API] Payload: {json.dumps(payload, indent=2)}")
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=self.cfg.api_timeout_s
            )
            
            print(f"[API] Response status: {response.status_code}")
            
            if response.status_code in [200, 201]:
                print(f"[API] ✅ Detection sent | Confidence: {detection['confidence']:.4f}")
                return True
            else:
                print(f"[API] ⚠️ Error {response.status_code}: {response.text}")
                print(f"[API] Queueing for retry")
                if self.queue:
                    self.queue.enqueue(payload)
                return False
        
        except Exception as e:
            print(f"[API] ⚠️ Connection error: {type(e).__name__}: {e}")
            print(f"[API] Queueing for retry")
            if self.queue:
                self.queue.enqueue(payload)
            return False
    
    def _send_heartbeat(self) -> bool:
        """Send device heartbeat"""
        # Get current GPS coordinates
        lat, lon, has_fix = self.gps.get_coords()
        
        # Fallback: Use last known coordinates if current ones are invalid (0, 0)
        if lat == 0.0 and lon == 0.0 and not has_fix:
            if self.last_gps_coords[0] != 0.0 or self.last_gps_coords[1] != 0.0:
                lat, lon = self.last_gps_coords[0], self.last_gps_coords[1]
                print(f"[HEARTBEAT] Using last known GPS coords: {lat:.6f}, {lon:.6f}")
            else:
                print(f"[HEARTBEAT] ⚠️ No GPS fix available - sending heartbeat without location")
        else:
            # Update last known coordinates
            if lat != 0.0 or lon != 0.0:
                self.last_gps_coords = (lat, lon, has_fix)
        
        payload = {
            "status": "online",
            "battery_level": self._get_battery_level(),
            "latitude": lat,
            "longitude": lon
        }
        
        try:
            response = requests.post(
                self.heartbeat_url,
                headers=self.headers,
                json=payload,
                timeout=self.cfg.api_timeout_s
            )
            
            if response.status_code in [200, 201]:
                gps_status = f"GPS: {lat:.6f}, {lon:.6f} {'(FIX)' if has_fix else '(NO FIX)'}"
                print(f"[HEARTBEAT] ✅ Sent | Battery: {payload['battery_level']}% | {gps_status}")
                return True
            else:
                print(f"[HEARTBEAT] ⚠️ Error {response.status_code}")
                return False
        
        except Exception as e:
            print(f"[HEARTBEAT] ⚠️ Failed: {e}")
            return False
    
    def _process_offline_queue(self):
        """Process offline queue - retry failed detections"""
        # Skip if queue not available
        if not self.queue:
            return
        
        try:
            pending = self.queue.get_pending_detections(limit=self.cfg.queue_batch_limit)
        except Exception as e:
            print(f"[QUEUE] Error retrieving pending detections: {e}")
            return
        
        if not pending:
            return
        
        print(f"\n[QUEUE] Processing {len(pending)} pending detection(s)...")
        
        for item in pending:
            payload = {
                "device_id": item['device_id'],
                "detection_type": item['detection_type'],
                "confidence": item['confidence'],
                "detected_at": item['detected_at'],
                "detection_latitude": item['latitude'],
                "detection_longitude": item['longitude'],
                "device_latitude": item['device_latitude'],
                "device_longitude": item['device_longitude'],
                "device_battery_level": item['battery_level']
            }
            
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.cfg.api_timeout_s
                )
                
                if response.status_code in [200, 201]:
                    self.queue.mark_sent(item['id'])
                    print(f"[QUEUE] ✅ ID {item['id']} resent successfully")
                else:
                    self.queue.mark_failed(item['id'], f"Error {response.status_code}")
                    print(f"[QUEUE] ❌ ID {item['id']} failed (keeping for retry)")
            
            except Exception as e:
                self.queue.mark_failed(item['id'], str(e))
                print(f"[QUEUE] ❌ ID {item['id']} failed: {str(e)[:50]}")
    
    @staticmethod
    def _get_battery_level() -> Optional[int]:
        """Get device battery percentage"""
        try:
            battery = psutil.sensors_battery()
            return int(battery.percent) if battery else None
        except:
            return None

# =============================================================================
# AUDIO INPUT
# =============================================================================

# =============================================================================
# CONFIDENCE ACCUMULATOR (Replaces consecutive detection logic)
# =============================================================================

class ConfidenceAccumulator:
    """
    Accumulates detection confidence over a time window instead of counting
    consecutive detections. This handles gaps and variability in chainsaw sounds.
    
    Formula: E(t) = sum(max(0, confidence_i - 0.5)) for all frames in window
    Confirmed: E(t) >= threshold
    """
    
    def __init__(self, window_s=2.0, confidence_threshold=2.5):
        """
        Args:
            window_s: Time window to accumulate over (seconds)
            confidence_threshold: Energy needed to confirm detection
        """
        self.window_s = window_s
        self.confidence_threshold = confidence_threshold
        self.history = []
        
        # Latency tracking
        self.t1_audio_capture = None
        self.t2_inference_start = None
        self.t3_inference_end = None
        self.t4_accumulation_start = None
        self.t5_confirmation_time = None
    
    def add(self, confidence, timestamp, detection_threshold=0.65):
        """
        Add a detection result.
        
        Args:
            confidence: Model output [0.0, 1.0]
            timestamp: Time of detection (e.g., time.time())
            detection_threshold: Threshold for considering a detection (default 0.65)
        """
        # Track when accumulation started: when energy first becomes non-zero
        # This is when chainsaw audio actually starts (confidence > 0.5 baseline)
        if self.t4_accumulation_start is None and confidence > 0.5:
            self.t4_accumulation_start = timestamp
        
        self.history.append({
            'confidence': confidence,
            'time': timestamp
        })
    
    def get_accumulated_energy(self):
        """
        Calculate total accumulated energy.
        Only counts confidence values above 0.5 (baseline).
        
        Returns:
            energy: Sum of (confidence - 0.5) for all recent frames
            frame_count: Number of frames in window
        """
        now = time.time()
        
        # Remove entries outside the time window
        self.history = [
            h for h in self.history 
            if now - h['time'] <= self.window_s
        ]
        
        # If history is empty after cleanup, reset accumulation start time
        if not self.history:
            self.t4_accumulation_start = None
            return 0.0, 0
        
        # Sum energy from each detection (confidence - 0.5 baseline)
        energy = sum(
            max(0, h['confidence'] - 0.5) 
            for h in self.history
        )
        
        # Reset accumulation start time if energy drops to 0.0
        # This means chainsaw sound faded away before confirmation
        if energy == 0.0:
            self.t4_accumulation_start = None
        
        return energy, len(self.history)
    
    def get_max_confidence(self):
        """
        Get peak confidence in window.
        
        Returns:
            float: Maximum confidence value
        """
        if not self.history:
            return 0.0
        return max(h['confidence'] for h in self.history)
    
    def get_avg_confidence(self):
        """
        Get average confidence in window.
        
        Returns:
            float: Average confidence
        """
        if not self.history:
            return 0.0
        return sum(h['confidence'] for h in self.history) / len(self.history)
    
    def is_confirmed(self):
        """
        Check if accumulated energy exceeds threshold.
        
        Returns:
            bool: True if detection confirmed, False otherwise
        """
        energy, _ = self.get_accumulated_energy()
        return energy >= self.confidence_threshold
    
    def get_confirmation_ratio(self):
        """
        Return how close to confirmation (0.0 to 1.0+).
        Useful for visualization and debugging.
        
        Returns:
            float: Accumulated energy / threshold
        """
        energy, _ = self.get_accumulated_energy()
        return energy / self.confidence_threshold if self.confidence_threshold > 0 else 0.0
    
    def get_stats(self):
        """
        Get detailed statistics for monitoring.
        
        Returns:
            dict: Statistics including energy, frame count, confidences, and status
        """
        now = time.time()
        self.history = [h for h in self.history if now - h['time'] <= self.window_s]
        
        if not self.history:
            return {
                'energy': 0.0,
                'frame_count': 0,
                'avg_confidence': 0.0,
                'max_confidence': 0.0,
                'min_confidence': 0.0,
                'is_confirmed': False,
                'confirmation_ratio': 0.0
            }
        
        confidences = [h['confidence'] for h in self.history]
        energy, frame_count = self.get_accumulated_energy()
        
        return {
            'energy': energy,
            'frame_count': frame_count,
            'avg_confidence': sum(confidences) / len(confidences),
            'max_confidence': max(confidences),
            'min_confidence': min(confidences),
            'is_confirmed': self.is_confirmed(),
            'confirmation_ratio': self.get_confirmation_ratio()
        }
    
    def reset(self):
        """Clear all accumulated history"""
        self.history = []
        # Reset latency tracking
        self.t1_audio_capture = None
        self.t2_inference_start = None
        self.t3_inference_end = None
        self.t4_accumulation_start = None
        self.t5_confirmation_time = None
    
    def get_latency_breakdown(self):
        """Return latency timestamps and calculations"""
        return {
            'T1_audio_capture': self.t1_audio_capture,
            'T2_inference_start': self.t2_inference_start,
            'T3_inference_end': self.t3_inference_end,
            'T4_accumulation_start': self.t4_accumulation_start,
            'T5_confirmation_time': self.t5_confirmation_time,
        }

# =============================================================================
# AUDIO INPUT
# =============================================================================

def get_audio_device_index(device_name: str) -> int:
    """Find audio device by name"""
    devices = sd.query_devices()
    
    for i, device in enumerate(devices):
        if device_name.lower() in device['name'].lower():
            print(f"[AUDIO] Found device: {device['name']} (index: {i})")
            return i
    
    print(f"[WARNING] Device '{device_name}' not found. Available devices:")
    for i, device in enumerate(devices):
        print(f"  [{i}] {device['name']}")
    
    print(f"[AUDIO] Using default device")
    return None

# =============================================================================
# MAIN DETECTION LOOP
# =============================================================================

def run_detection_loop(
    cfg: Config,
    interpreter,
    input_details,
    output_details,
    api_worker: APIWorker,
    gps: GPSHandler
):
    """Main real-time detection loop"""
    
    print(f"\n{'='*70}")
    print("LIVE DETECTION STARTED")
    print(f"{'='*70}")
    print(f"Confirmation Method: Confidence Accumulation")
    print(f"Accumulation Window: {cfg.confidence_accumulation_window_s}s | Threshold: {cfg.confidence_accumulation_threshold}")
    print(f"Detection Threshold: {cfg.detection_threshold} | Hop: {cfg.hop_duration_s}s")
    print(f"{'='*70}\n")
    
    # Derived parameters
    chunk_samples = int(cfg.sample_rate * cfg.chunk_duration_s)
    hop_samples = int(cfg.sample_rate * cfg.hop_duration_s)
    
    # Rolling audio buffer
    audio_buffer = np.zeros(chunk_samples, dtype=np.float32)
    audio_queue = queue.Queue(maxsize=10)
    
    # Initialize confidence accumulator (replaces detection_history)
    accumulator = ConfidenceAccumulator(
        window_s=cfg.confidence_accumulation_window_s,
        confidence_threshold=cfg.confidence_accumulation_threshold
    )
    
    # Audio stream callback
    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[AUDIO] Status: {status}")
        audio_queue.put(np.copy(indata[:, 0]))
    
    # Get device index
    device_index = get_audio_device_index(cfg.input_device_name)
    
    try:
        # Start audio stream
        stream = sd.InputStream(
            device=device_index,
            samplerate=cfg.sample_rate,
            channels=1,
            blocksize=hop_samples,
            callback=audio_callback
        )
        
        print(f"[AUDIO] Stream started")
        stream.start()
        
        # Main loop
        while True:
            try:
                # T1: Audio capture timestamp
                t1_audio_capture = time.time()
                audio_chunk = audio_queue.get(timeout=2.0)
                
                # Update rolling buffer
                audio_buffer = np.roll(audio_buffer, -len(audio_chunk))
                audio_buffer[-len(audio_chunk):] = audio_chunk
                
                # T2: Inference start
                t2_inference_start = time.time()
                confidence = run_inference(
                    interpreter,
                    input_details,
                    output_details,
                    audio_buffer
                )
                # T3: Inference end
                t3_inference_end = time.time()
                
                # Set timestamps in accumulator (capture first audio time or update)
                if accumulator.t1_audio_capture is None:
                    accumulator.t1_audio_capture = t1_audio_capture
                accumulator.t2_inference_start = t2_inference_start
                accumulator.t3_inference_end = t3_inference_end
                
                # Add confidence to accumulator (pass threshold to track first real detection)
                accumulator.add(confidence, time.time(), cfg.detection_threshold)
                
                # Get accumulator statistics
                energy, frame_count = accumulator.get_accumulated_energy()
                confirmation_ratio = accumulator.get_confirmation_ratio()
                
                # Display monitoring
                status = "🚨 CHAINSAW" if confidence > cfg.detection_threshold else "   Quiet   "
                bar_length = 25
                filled = int(bar_length * min(confirmation_ratio, 1.0))
                progress_bar = '█' * filled + '░' * (bar_length - filled)
                print(f"[INFERENCE] {status} | Conf: {confidence:.4f} | Progress: [{progress_bar}] {energy:.2f}/{accumulator.confidence_threshold:.1f}")
                
                # Check if confirmation threshold reached
                if accumulator.is_confirmed():
                    # Mark confirmation time
                    t5_confirmation = time.time()
                    
                    # Calculate accumulation duration from when accumulation started
                    # (first detection added) to confirmation
                    if accumulator.t4_accumulation_start is not None:
                        accumulation_ms = (t5_confirmation - accumulator.t4_accumulation_start) * 1000
                    else:
                        accumulation_ms = 0.0
                    
                    # Get statistics for confirmed detection
                    stats = accumulator.get_stats()
                    
                    # Get GPS coordinates
                    lat, lon, has_fix = gps.get_coords()
                    
                    # Calculate edge device latencies (use durations, not absolute timestamps)
                    inference_ms = (accumulator.t3_inference_end - accumulator.t2_inference_start) * 1000
                    
                    # Edge total = accumulation time (which already includes inference)
                    # The accumulation window contains multiple inferences, so edge_total_ms ≈ accumulation_ms
                    edge_total_ms = accumulation_ms
                    
                    # Print DURATIONS for latency analysis (not absolute timestamps - clocks not synced!)
                    print(f"\n[LATENCY_DATA - EDGE DEVICE]")
                    print(f"INFERENCE_MS={inference_ms:.2f}")
                    print(f"ACCUMULATION_MS={accumulation_ms:.2f}")
                    print(f"EDGE_TOTAL_MS={edge_total_ms:.2f}")
                    
                    print(f"\n{'='*70}")
                    print(f"[DETECTION] ✅ CHAINSAW CONFIRMED - SENDING TO API")
                    print(f"{'='*70}")
                    print(f"  Accumulated Energy: {stats['energy']:.2f}/{accumulator.confidence_threshold}")
                    print(f"  Frames in Window: {stats['frame_count']}")
                    print(f"  Avg Confidence: {stats['avg_confidence']:.4f} (Max: {stats['max_confidence']:.4f}, Min: {stats['min_confidence']:.4f})")
                    print(f"  Location: {lat:.6f}, {lon:.6f} {'(GPS FIX)' if has_fix else '(NO GPS FIX)'}")
                    print(f"  Status: Sending detection to backend API...")
                    print(f"{'='*70}\n")
                    
                    # First: Send heartbeat to update device location
                    api_worker.force_heartbeat()
                    
                    # Small delay to ensure heartbeat is sent first
                    time.sleep(0.1)
                    
                    # Second: Send detection via API worker (threaded)
                    # This is triggered by the successful chainsaw confirmation above
                    api_worker.add_detection(
                        stats['max_confidence'],
                        latitude=lat,
                        longitude=lon
                    )
                    
                    # Reset accumulator for next detection
                    accumulator.reset()
                
            except queue.Empty:
                print("[WARNING] Audio queue timeout - checking stream status...")
                if not stream.active:
                    print("[ERROR] Audio stream stopped!")
                    break
            
            except KeyboardInterrupt:
                print("\n[INFO] Stopping...")
                break
            
            except Exception as e:
                print(f"[ERROR] Loop error: {e}")
                time.sleep(0.1)
        
        stream.stop()
        stream.close()
    
    except Exception as e:
        print(f"[ERROR] Audio setup failed: {e}")
        sys.exit(1)

# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point"""
    
    # Load configuration
    cfg = Config('device_config.ini')
    cfg.print_summary()
    
    # Load model
    interpreter, input_details, output_details = load_model(cfg.model_path)
    
    # Initialize GPS
    gps = GPSHandler(cfg.gps_port, cfg.gps_baudrate)
    
    # Start API worker (pass GPS handler)
    api_worker = APIWorker(cfg, gps)
    api_worker.start()
    
    try:
        # Run detection loop
        run_detection_loop(cfg, interpreter, input_details, output_details, api_worker, gps)
    
    finally:
        gps.stop()
        api_worker.stop()
        print("[INFO] ✅ Shutdown complete")

if __name__ == "__main__":
    main()
