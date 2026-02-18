
import requests
import time
import json
import random
from simulation.sensor_generator import SensorGenerator

# Configuration
API_URL = "http://localhost:8000/api/v1/sensors/ingest"  # Hypothetical endpoint
DEVICE_ID = "iot_dev_001"
Field_ID = "field_alpha_1"

def simulate_device():
    # Initialize sensor generator
    gen = SensorGenerator(crop_type="corn", condition="normal")
    
    print(f"IoT Device {DEVICE_ID} booting up...")
    print(f"Target API: {API_URL}")
    print("Press Ctrl+C to stop.")
    
    try:
        for packet in gen.stream(interval=5.0):
            # Wrapper for API payload
            payload = {
                "device_id": DEVICE_ID,
                "field_id": Field_ID,
                "timestamp": packet["timestamp"],
                "data": packet["readings"]
            }
            
            print(f"Sending data packet: {json.dumps(payload)[:100]}...")
            
            # Simulate network request (commented out until API exists)
            # response = requests.post(API_URL, json=payload)
            # if response.status_code == 200:
            #     print("  -> Success")
            # else:
            #     print(f"  -> Failed: {response.status_code}")
            
            # For now, just log to console
            time.sleep(1) # Simulated network latency
            
    except KeyboardInterrupt:
        print("Device shutting down.")

if __name__ == "__main__":
    simulate_device()
