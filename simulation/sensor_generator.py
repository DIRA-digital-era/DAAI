
import random
import time
import json
from datetime import datetime
from typing import Dict, Any, Generator

# Configuration for sensor ranges
# Format: (min, max, unit)
SENSOR_CONFIG = {
    "temperature": (15.0, 35.0, "C"),
    "humidity": (30.0, 90.0, "%"),
    "soil_moisture": (20.0, 80.0, "%"),
    "soil_ph": (5.5, 7.5, "pH"),
    "light_intensity": (1000, 10000, "lux"),
    "co2_level": (300, 600, "ppm"),
}

class SensorGenerator:
    def __init__(self, crop_type: str = "tomato", condition: str = "normal"):
        self.crop_type = crop_type
        self.condition = condition  # normal, disease_risk, dry, flood
        self.sensor_ids = {k: f"sens_{k[:3]}_{random.randint(1000,9999)}" for k in SENSOR_CONFIG.keys()}

    def _apply_condition_bias(self, reading: float, sensor_type: str) -> float:
        """Adjusts readings based on simulated environmental condition."""
        if self.condition == "disease_risk":
            # High humidity and moderate temp often trigger fungal diseases
            if sensor_type == "humidity":
                return min(100.0, reading * 1.3)
            if sensor_type == "soil_moisture":
                return min(100.0, reading * 1.2)
        elif self.condition == "dry":
            if sensor_type in ["humidity", "soil_moisture"]:
                return reading * 0.5
        return reading

    def _generate_value(self, sensor_type: str) -> float:
        min_val, max_val, _ = SENSOR_CONFIG[sensor_type]
        base_val = random.uniform(min_val, max_val)
        
        # Add some random noise
        noise = random.uniform(-0.05, 0.05) * base_val
        val = base_val + noise
        
        # Apply condition bias
        val = self._apply_condition_bias(val, sensor_type)
        
        # Clamp to realistic limits
        if sensor_type == "humidity" or sensor_type == "soil_moisture":
            val = max(0.0, min(100.0, val))
            
        return round(val, 2)

    def generate_reading(self) -> Dict[str, Any]:
        """Generates a single aggregate reading packet."""
        timestamp = datetime.now().isoformat()
        readings = {}
        
        for sensor_type, config in SENSOR_CONFIG.items():
            val = self._generate_value(sensor_type)
            readings[sensor_type] = {
                "sensor_id": self.sensor_ids[sensor_type],
                "value": val,
                "unit": config[2],
                "status": "ok"
            }
            
            # Simulate occasional sensor fault
            if random.random() < 0.01:  # 1% chance of fault
                readings[sensor_type]["value"] = -999.0
                readings[sensor_type]["status"] = "error_sensor_disconnect"

        return {
            "timestamp": timestamp,
            "crop_type": self.crop_type,
            "condition_profile": self.condition,
            "readings": readings
        }

    def stream(self, interval: float = 1.0) -> Generator[Dict[str, Any], None, None]:
        """Yields readings indefinitely."""
        while True:
            yield self.generate_reading()
            time.sleep(interval)

if __name__ == "__main__":
    # Example usage: Simulate a tomato field with disease risk
    print("Starting Sensor Simulation (Crop: Tomato, Condition: Disease Risk)...")
    sim = SensorGenerator(crop_type="tomato", condition="disease_risk")
    
    try:
        for packet in sim.stream(interval=2.0):
            print(json.dumps(packet, indent=2))
    except KeyboardInterrupt:
        print("\nSimulation stopped.")
