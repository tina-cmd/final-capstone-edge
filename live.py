#!/usr/bin/env python3

"""
Edge AI Audio Detection Script (Raspberry Pi / TFLite Runtime Version)
With Dynamic GPS & Adaptive Heartbeat

PREREQUISITES:
1. Install tflite-runtime: pip3 install tflite-runtime
2. Install dependencies: pip3 install numpy sounddevice psutil requests pyserial pynmea2
3. Ensure 'libportaudio2' is installed via apt.

pip3 install tflite-runtime numpy sounddevice psutil requests pyserial pynmea2
"""
import os
# Setting PA_ALSA_PLUGHW='1' allows using ALSA device names like 'mic_boosted'
os.environ['PA_ALSA_PLUGHW'] = '1'

import tflite_runtime.interpreter as tflite
import numpy as np
import sounddevice as sd
import time
import math
import psutil
import sys
import requests
import configparser
import threading
import serial
import pynmea2
from typing import Optional, Tuple

# Import the local queue manager
try:
    from detection_queue import get_queue
except ImportError:
    print("[FATAL] detection_queue.py not found. Please ensure it is in the same folder.")
    sys.exit(1)

# ======================================================
# --- 1. CONFIGURATION & SETUP ---
# ======================================================

# --- Script & Model Parameters ---
SR = 16000
CHUNK_DURATION_S = 1.0
NUM_SAMPLES = int(SR * CHUNK_DURATION_S)
HOP_S = 0.5
HOP_SAMPLES = int(SR * HOP_S)

# --- ⚠️ UPDATE THESE VALUES ---
MODEL_PATH = "model_quant_f16_nov10_2.0.tflite"
DETECTION_THRESHOLD = 0.65
ENERGY_THRESHOLD = 0.0004

# --- Alert Window Configuration ---
ALERT_WINDOW_S = 3.0
ALERT_CONFIRMATION_THRESHOLD = 4
INFERENCES_PER_WINDOW = math.ceil(ALERT_WINDOW_S / HOP_S)

# --- Heartbeat & Queue Configuration ---
# (Intervals are now dynamic, defined in the loop)
QUEUE_PROCESS_INTERVAL_S = 10

# --- GPS Configuration ---
GPS_PORT = '/dev/serial0'
GPS_BAUDRATE = 9600

# --- File & API Paths ---
CONFIG_FILE = "device_config.ini"
API_BASE_URL = "http://10.38.72.172:8000/api/v1"
API_ENDPOINT_DETECTIONS = "/detections/edge"
API_ENDPOINT_HEARTBEAT = "/devices/{device_id}/heartbeat"

# --- 🎤 INMP441 Microphone Configuration (CRITICAL) ---
# This MUST match the name defined in your ~/.asoundrc file.
INPUT_DEVICE_NAME = 'mic_boosted'
# --- -------------------------------------------------- ---

PROCESS = psutil.Process(os.getpid())
audio_buffer = np.zeros(NUM_SAMPLES, dtype=np.float32)

# ======================================================
# --- 2. GPS HANDLER (Threaded) ---
# ======================================================

class GPSHandler:
    """
    Reads GPS data in a separate thread to avoid blocking audio processing.
    """
    def __init__(self, port=GPS_PORT, baud=GPS_BAUDRATE):
        self.port = port
        self.baud = baud
        self.latitude = 0.0
        self.longitude = 0.0
        self.num_sats = 0
        self.has_fix = False
        self.running = True

        # Check port existence
        if not os.path.exists(self.port):
            print(f"[GPS ERROR] Port {self.port} not found. GPS will be disabled.")
            self.running = False
            return

        self.thread = threading.Thread(target=self._read_gps_loop, daemon=True)
        self.thread.start()
        print("[GPS] Background thread started.")

    def _read_gps_loop(self):
        try:
            with serial.Serial(self.port, baudrate=self.baud, timeout=1.0) as ser:
                print(f"[GPS] Serial open on {self.port}")
                ser.flushInput()

                while self.running:
                    try:
                        line = ser.readline().decode('utf-8', errors='ignore').strip()
                        if not line:
                            continue

                        if line.startswith('$GP') or line.startswith('$GN'):
                            try:
                                msg = pynmea2.parse(line)

                                # Check for valid fix in GGA or RMC
                                is_valid_gga = (msg.sentence_type == 'GGA' and getattr(msg, 'gps_qual', 0) > 0)
                                is_valid_rmc = (msg.sentence_type == 'RMC' and getattr(msg, 'status', 'V') == 'A')

                                if is_valid_gga or is_valid_rmc:
                                    lat = float(msg.latitude)
                                    lon = float(msg.longitude)

                                    # Avoid updating if 0.0 (unless actually at null island)
                                    if lat != 0.0:
                                        self.latitude = lat
                                        self.longitude = lon
                                        self.num_sats = getattr(msg, 'num_satellites', 0)
                                        self.has_fix = True

                            except pynmea2.ParseError:
                                continue

                    except serial.SerialException:
                        print("[GPS] Serial error, retrying in 5s...")
                        time.sleep(5)

        except Exception as e:
            print(f"[GPS FATAL] Thread stopped: {e}")

    def get_coords(self):
        """Returns tuple (lat, lon, has_fix)"""
        return self.latitude, self.longitude, self.has_fix

    def stop(self):
        self.running = False

# ======================================================
# --- 3. CORE FUNCTIONS ---
# ======================================================

def load_config(config_path: str) -> Tuple[str, str]:
    """
    Loads device credentials.
    Note: Lat/Lon removed from config as they are now dynamic.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    print(f"[INFO] Loading configuration from {config_path}...")
    config = configparser.ConfigParser()
    config.read(config_path)

    try:
        device_id = config['Device']['DEVICE_ID']
        token = config['Device']['DEVICE_TOKEN']
        return device_id, token
    except Exception as e:
        print(f"[FATAL ERROR] Config invalid: {e}")
        sys.exit(1)

def load_model(model_path: str):
    """Loads TFLite model using runtime."""
    print("[INFO] Loading TFLite model...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        interpreter = tflite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        return interpreter, input_details, output_details
    except Exception as e:
        print(f"[FATAL] Model load failed: {e}")
        sys.exit(1)

def audio_callback(indata, frames, time, status):
    """Updates global audio buffer."""
    global audio_buffer
    if status:
        pass # Suppress audio warnings to keep console clean for GPS
    new_data = indata.squeeze()
    shift_amount = len(new_data)
    if shift_amount < NUM_SAMPLES:
        audio_buffer[:-shift_amount] = audio_buffer[shift_amount:]
        audio_buffer[-shift_amount:] = new_data
    else:
        audio_buffer = new_data[-NUM_SAMPLES:]

def run_inference(interpreter, input_details, output_details, audio_chunk) -> float:
    input_tensor = np.expand_dims(audio_chunk, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    prob = interpreter.get_tensor(output_details[0]['index'])[0][0]
    return float(prob)

def get_battery_level() -> Optional[int]:
    try:
        battery = psutil.sensors_battery()
        return int(battery.percent) if battery else None
    except:
        return None

def get_ram_usage() -> str:
    usage_bytes = PROCESS.memory_info().rss
    return f"{usage_bytes / (1024 * 1024):.1f} MB"

# ======================================================
# --- 4. API & QUEUE HANDLING ---
# ======================================================

class EdgeDevice:
    def __init__(self, device_id: str, token: str, api_base_url: str):
        self.device_id = device_id
        self.token = token
        self.api_base_url = api_base_url

        # Coordinates are now dynamic
        self.latitude = 0.0
        self.longitude = 0.0

        self.alert_url = f"{api_base_url}{API_ENDPOINT_DETECTIONS}"
        self.heartbeat_url = f"{api_base_url}{API_ENDPOINT_HEARTBEAT.format(device_id=device_id)}"

        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json"
        }

        # Initialize SQLite Queue
        self.queue = get_queue()

    def update_location(self, lat, lon):
        """Updates the internal location state for the next payload"""
        self.latitude = lat
        self.longitude = lon

    def send_api_alert(self, confidence_proxy: float, battery_level: Optional[int]):
        """
        Attempts to send alert. If it fails, saves to local queue.
        """
        # Payload automatically uses the latest self.latitude/longitude
        payload = {
            "device_id": self.device_id,
            "detection_latitude": self.latitude,
            "detection_longitude": self.longitude,
            "ml_confidence": confidence_proxy,
            "device_battery_level": battery_level,
            "device_latitude": self.latitude,
            "device_longitude": self.longitude,
            "detection_type": "chainsaw",
            "detected_at": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        }

        try:
            print("[API] Attempting to POST alert...")
            response = requests.post(self.alert_url, headers=self.headers,
                                     json=payload, timeout=5)

            if 500 <= response.status_code < 600:
                raise requests.exceptions.RequestException(f"Server Error {response.status_code}")

            if response.status_code in [200, 201]:
                print(f"[API] Alert sent successfully. (Status: {response.status_code})")
            else:
                print(f"[API ERROR] Client Error {response.status_code}. Not queuing.")

        except requests.exceptions.RequestException as e:
            print(f"[API FAIL] Connection error: {e}")
            print("[QUEUE] Saving to local storage for retry...")
            try:
                q_id = self.queue.enqueue(payload)
                print(f"[QUEUE] Saved with ID: {q_id}")
            except Exception as qe:
                print(f"[QUEUE ERROR] Could not save to DB: {qe}")

    def process_offline_queue(self):
        pending = self.queue.get_pending_detections(limit=3)
        if not pending:
            return

        print(f"[QUEUE] Processing {len(pending)} offline alerts...")
        for item in pending:
            # Reconstruct payload
            payload = {
                "device_id": item['device_id'],
                "detection_latitude": item['latitude'],
                "detection_longitude": item['longitude'],
                "ml_confidence": item['confidence'],
                "device_battery_level": item['battery_level'],
                "device_latitude": item['device_latitude'],
                "device_longitude": item['device_longitude'],
                "detection_type": item['detection_type'],
                "detected_at": item['detected_at']
            }
            try:
                response = requests.post(self.alert_url, headers=self.headers,
                                         json=payload, timeout=5)
                if response.status_code in [200, 201]:
                    self.queue.mark_sent(item['id'])
                    print(f"[QUEUE] Resent ID {item['id']} successfully.")
                elif 400 <= response.status_code < 500:
                    self.queue.mark_failed(item['id'], f"Client Error {response.status_code}")
                else:
                    self.queue.mark_failed(item['id'], f"Server Error {response.status_code}")
            except Exception as e:
                self.queue.mark_failed(item['id'], str(e))

    def send_heartbeat(self, battery_level: Optional[int]):
        payload = {
            "status": "online",
            "battery_level": battery_level,
            "latitude": self.latitude,
            "longitude": self.longitude
        }
        try:
            requests.post(self.heartbeat_url, headers=self.headers, json=payload, timeout=10)
            print(f"[HEARTBEAT] Sent at Lat: {self.latitude:.5f}, Lon: {self.longitude:.5f}")
            # Reset last_heartbeat_time in the loop to prevent immediate resend if this was manual
            return True # Indicate success
        except Exception as e:
            print(f"[HEARTBEAT FAIL] {e}")
            return False # Indicate failure

# ======================================================
# --- 5. MAIN LOOP & UI ---
# ======================================================

def print_header():
    print("\n" + "="*85)
    print(f"{'IDX':<5} {'TIME':<9} {'RMS':<9} {'PROB':<8} {'DECISION':<12} "
          f"{'LAT':<10} {'LON':<10} {'TALLY'}")
    print("="*85)

def print_inference_row(idx, rms, prob, decision, lat, lon, tally_str):
    if decision == "SILENCE":
        decision_str = f"\033[94m{decision:<12}\033[0m"
    elif decision == "CHAINSAW":
        decision_str = f"\033[1;91m{decision:<12}\033[0m"
    else:
        decision_str = f"\033[97m{decision:<12}\033[0m"

    # Show simple 0.00 if no fix yet
    lat_str = f"{lat:.4f}" if lat != 0 else "No Fix"
    lon_str = f"{lon:.4f}" if lon != 0 else "No Fix"

    print(f"{idx:<5} {time.strftime('%H:%M:%S', time.localtime()):<9} "
          f"{rms:<9.4f} {prob:.4f}    {decision_str} "
          f"{lat_str:<10} {lon_str:<10} {tally_str}")

def run_detection_loop(interpreter, input_details, output_details, device: EdgeDevice, gps: GPSHandler):
    print("\n[INFO] Starting live detection (Dynamic GPS + Queue)...")

    window_positive_count = 0
    window_inference_count = 0
    total_inference_index = 0

    boot_time = time.time()
    last_heartbeat_time = time.time()
    last_queue_process_time = time.time()

    # --- 💥 CRITICAL CHANGE HERE 💥 ---
    # The 'device' parameter is set to the ALSA device name 'mic_boosted'
    stream = sd.InputStream(device=INPUT_DEVICE_NAME,
                            callback=audio_callback,
                            samplerate=SR,
                            channels=1,
                            blocksize=HOP_SAMPLES,
                            dtype='float32')
    # --- ----------------------------- ---
    with stream:
        print(f"[INFO] Audio stream opened successfully on device: {INPUT_DEVICE_NAME}")
        print_header()
        while True:
            start_time = time.perf_counter()

            # 1. Update Location from GPS Thread
            lat, lon, has_fix = gps.get_coords()
            device.update_location(lat, lon)

            # 2. Process Audio
            current_chunk = np.copy(audio_buffer)
            rms = np.sqrt(np.mean(current_chunk**2))
            prob = 0.0
            decision = "SILENCE"

            if rms >= ENERGY_THRESHOLD:
                prob = run_inference(interpreter, input_details, output_details, current_chunk)
                if prob >= DETECTION_THRESHOLD:
                    window_positive_count += 1
                    decision = "CHAINSAW"
                else:
                    decision = "LOUD NOISE"

            # 3. Print Stats (Now including Lat/Lon)
            total_inference_index += 1
            window_inference_count += 1
            tally_str = f"({window_positive_count}/{window_inference_count})"

            # Calculate processing speed for sleep adjustment (not printing speed to save space)
            end_time = time.perf_counter()
            process_duration = end_time - start_time

            print_inference_row(total_inference_index, rms, prob, decision,
                                 lat, lon, tally_str)

            # 4. Maintenance Tasks
            current_time = time.time()

            # --- DYNAMIC HEARTBEAT LOGIC ---
            # First 10 mins (600s): Send every 1 min (60s)
            # After 10 mins: Send every 30 mins (1800s)
            time_since_boot = current_time - boot_time

            if time_since_boot < 600:
                heartbeat_interval = 60
            else:
                heartbeat_interval = 1800

            if (current_time - last_heartbeat_time) > heartbeat_interval:
                device.send_heartbeat(get_battery_level())
                last_heartbeat_time = current_time

            # --- QUEUE PROCESSING ---
            if (current_time - last_queue_process_time) > QUEUE_PROCESS_INTERVAL_S:
                if window_positive_count == 0:
                    device.process_offline_queue()
                last_queue_process_time = current_time

            # 5. Alert Logic
            if window_inference_count >= INFERENCES_PER_WINDOW:
                if window_positive_count >= ALERT_CONFIRMATION_THRESHOLD:
                    print(f"\n{'*'*22} \033[1;91mCHAINSAW ALERT\033[0m {'*'*22}")

                    # 5a. Send API Alert
                    device.send_api_alert(
                        round(window_positive_count / INFERENCES_PER_WINDOW, 2),
                        get_battery_level()
                    )

                    # 5b. 💥 NEW: Send immediate Heartbeat Post on detection 💥
                    if device.send_heartbeat(get_battery_level()):
                        # Reset heartbeat timer only if the immediate post was successful,
                        # preventing the scheduled heartbeat from running right after.
                        last_heartbeat_time = current_time

                else:
                    print(f"\n{'—'*30} \033[92mCLEAR\033[0m {'—'*30}")

                print("—"*85)
                window_positive_count = 0
                window_inference_count = 0

            # 6. Sleep
            time.sleep(max(0, HOP_S - process_duration))

def main():
    gps = None
    try:
        # Load Config (Lat/Lon removed)
        device_id, token = load_config(CONFIG_FILE)

        # Load Model
        interpreter, i_details, o_details = load_model(MODEL_PATH)

        # Start GPS Thread
        gps = GPSHandler()

        # Initialize Device
        device = EdgeDevice(device_id, token, API_BASE_URL)

        # Start Loop
        run_detection_loop(interpreter, i_details, o_details, device, gps)

    except KeyboardInterrupt:
        print("\n[INFO] Stopping...")
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        if gps:
            gps.stop()
        sys.exit(0)

if __name__ == "__main__":
    main()