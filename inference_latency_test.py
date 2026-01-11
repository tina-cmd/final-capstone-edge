"""
Inference Latency Test for Live Audio Stream
===========================================
Collects inference latency statistics (mean, std, min, max, 95th percentile)
while processing real-time audio from microphone.

Based on Testing-Guide methodology but adapted for live stream audio.
"""

import os
import sys
import time
import numpy as np
import queue
import psutil
import math

# --- LIBRARIES ---
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    print("[INFO] tflite_runtime not found, falling back to full tensorflow...")
    import tensorflow.lite as tflite

try:
    import sounddevice as sd
except ImportError:
    print("[ERROR] sounddevice not installed. Run: pip install sounddevice")
    sys.exit(1)

# ==========================================================================
# CONFIGURATION
# ==========================================================================
class LatencyTestConfig:
    # Model configuration
    MODEL_PATH = "model_quant_f16_nov10_2.0.tflite"
    
    # Audio Parameters (Must match training)
    SR = 16000                  # Sample Rate (16kHz)
    CHUNK_DURATION = 1.0        # Model expects 1.0s of audio
    HOP_DURATION = 0.5          # How often we run inference (0.5s overlap)
    
    # Derived parameters
    CHUNK_SAMPLES = int(SR * CHUNK_DURATION)  # 16000
    HOP_SAMPLES = int(SR * HOP_DURATION)      # 8000
    
    # Hardware Config
    INPUT_DEVICE_NAME = 'mic_boosted'
    
    # Confidence Threshold
    CONFIDENCE_THRESHOLD = 0.75
    
    # Statistics Collection
    LATENCY_WINDOW = 500  # Collect stats every 500 inferences
    WARMUP_RUNS = 20      # Discard first 20 runs for warm-up

cfg = LatencyTestConfig()

# ==========================================================================
# GLOBAL VARIABLES
# ==========================================================================
audio_queue = queue.Queue()
PROCESS = psutil.Process(os.getpid())

# Inference latency tracking
latencies = []
inference_count = 0

# ==========================================================================
# SETUP TFLITE MODEL
# ==========================================================================
def load_model(model_path):
    print(f"[INFO] Loading TFLite model: {model_path}")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found!")
        sys.exit(1)

    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = input_details[0]['shape']
    print(f"[INFO] Model Input Shape: {input_shape}")

    return interpreter, input_details, output_details

# ==========================================================================
# AUDIO CALLBACK
# ==========================================================================
def audio_callback(indata, frames, time_info, status):
    """Called by sounddevice when new audio arrives."""
    if status:
        pass  # Suppress warnings
    audio_queue.put(indata.copy())

# ==========================================================================
# HELPER: LIST DEVICES
# ==========================================================================
def print_audio_devices():
    """Prints available audio devices."""
    print("\n" + "="*60)
    print("AVAILABLE AUDIO DEVICES")
    print("="*60)
    print(sd.query_devices())
    print("="*60)
    print(f"[ERROR] Could not find device named '{cfg.INPUT_DEVICE_NAME}'")
    print("TIP: Copy the exact 'name' string from the list above.")
    print("="*60 + "\n")

# ==========================================================================
# STATISTICS PRINTER
# ==========================================================================
def print_latency_statistics(latencies_list):
    """Print inference latency statistics."""
    if not latencies_list:
        return
    
    latencies_array = np.array(latencies_list)
    
    print("\n" + "="*70)
    print("INFERENCE LATENCY STATISTICS (Live Audio Stream)")
    print("="*70)
    print(f"Samples Collected:    {len(latencies_list)}")
    print(f"Mean Latency:         {np.mean(latencies_array):.2f} ms")
    print(f"Std Deviation:        {np.std(latencies_array):.2f} ms")
    print(f"Min Latency:          {np.min(latencies_array):.2f} ms")
    print(f"Max Latency:          {np.max(latencies_array):.2f} ms")
    print(f"95th Percentile:      {np.percentile(latencies_array, 95):.2f} ms")
    print(f"99th Percentile:      {np.percentile(latencies_array, 99):.2f} ms")
    print("="*70 + "\n")

# ==========================================================================
# MAIN LOOP
# ==========================================================================
def main():
    global latencies, inference_count
    
    # 1. Load Model
    interpreter, input_details, output_details = load_model(cfg.MODEL_PATH)
    input_index = input_details[0]['index']
    output_index = output_details[0]['index']

    # 2. Initialize Buffer (Rolling Window)
    rolling_buffer = np.zeros(cfg.CHUNK_SAMPLES, dtype=np.float32)

    # 3. Start Audio Stream
    print(f"[INFO] Connecting to microphone: '{cfg.INPUT_DEVICE_NAME}'")

    try:
        # Verify device exists
        try:
            sd.query_devices(cfg.INPUT_DEVICE_NAME, kind='input')
        except ValueError:
            print_audio_devices()
            sys.exit(1)

        print(f"[INFO] Listening for {cfg.LATENCY_WINDOW} inferences...")
        print(f"[INFO] Warmup: First {cfg.WARMUP_RUNS} runs will be discarded")
        print("-" * 120)
        print(f"{'#':<6} {'LATENCY':<10} {'CPU%':<8} {'RAM(MB)':<10} {'CHAINSAW?':<12} {'CONFIDENCE':<12} {'STATUS'}")
        print("-" * 120)

        # Prime CPU counter
        psutil.cpu_percent()

        with sd.InputStream(
            callback=audio_callback,
            dtype='float32',
            channels=1,
            samplerate=cfg.SR,
            blocksize=cfg.HOP_SAMPLES,
            device=cfg.INPUT_DEVICE_NAME
        ):
            while True:
                # Wait for data
                new_data = audio_queue.get()
                new_data = new_data.squeeze()

                # --- SLIDING WINDOW STRATEGY ---
                rolling_buffer = np.roll(rolling_buffer, -cfg.HOP_SAMPLES)
                rolling_buffer[-cfg.HOP_SAMPLES:] = new_data

                # --- PREPARE INPUT ---
                input_tensor = np.expand_dims(rolling_buffer, axis=0)

                # --- INFERENCE WITH TIMING ---
                t_start = time.perf_counter()
                
                interpreter.set_tensor(input_index, input_tensor)
                interpreter.invoke()
                
                t_end = time.perf_counter()

                # --- OUTPUT ---
                output_data = interpreter.get_tensor(output_index)
                prediction = output_data[0][0]

                # --- METRICS ---
                inf_ms = (t_end - t_start) * 1000
                cpu_usage = psutil.cpu_percent()
                ram_usage = PROCESS.memory_info().rss / (1024 * 1024)
                is_chainsaw = prediction > cfg.CONFIDENCE_THRESHOLD

                # Increment counter
                inference_count += 1

                # --- COLLECT STATISTICS ---
                # Skip warmup runs
                if inference_count > cfg.WARMUP_RUNS:
                    latencies.append(inf_ms)

                # Print real-time output
                chainsaw_str = "🚨 YES" if is_chainsaw else "  NO"
                status_str = ""
                
                # Print statistics every LATENCY_WINDOW inferences
                if len(latencies) > 0 and len(latencies) % cfg.LATENCY_WINDOW == 0:
                    status_str = f"[STATS COLLECTED: {len(latencies)} samples]"
                    print_latency_statistics(latencies)
                    print("-" * 120)

                print(f"{inference_count:<6} {inf_ms:>8.2f}ms {cpu_usage:>6.1f}% {ram_usage:>8.1f}  {chainsaw_str:<12} {prediction:>6.4f}       {status_str}")

                # Stop after collecting target number of samples
                if len(latencies) >= cfg.LATENCY_WINDOW:
                    print("\n[INFO] Target sample count reached!")
                    break

        # Final statistics
        print("\n" + "="*70)
        print("FINAL INFERENCE LATENCY STATISTICS")
        print("="*70)
        print_latency_statistics(latencies)
        
        # Additional analysis
        print("ANALYSIS:")
        print(f"Total inferences:     {inference_count}")
        print(f"Measurements used:    {len(latencies)} (excluding {cfg.WARMUP_RUNS} warmup runs)")
        print(f"Test duration:        ~{(inference_count * cfg.HOP_DURATION):.1f} seconds")
        print("\nFor Chapter 4 Results:")
        print(f"Mean inference latency: {np.mean(np.array(latencies)):.1f}ms")
        print(f"95th percentile latency: {np.percentile(np.array(latencies), 95):.1f}ms")
        print("="*70)

    except KeyboardInterrupt:
        print("\n[INFO] Test interrupted by user")
        if latencies:
            print_latency_statistics(latencies)
    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")
        print_audio_devices()

if __name__ == "__main__":
    main()
