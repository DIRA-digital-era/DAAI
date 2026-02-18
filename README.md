# Agrichain AI System 🌾🤖

**Advanced Crop Inspection & Sensor Fusion Platform**

![Agrichain AI Banner](https://via.placeholder.com/1200x300?text=Agrichain+AI+System)

Agrichain AI is a production-grade Agricultural Intelligence system designed to help farmers detect crop diseases early through **Computer Vision**, **IoT Sensor Fusion**, and **Generative AI** reasoning.

## 🚀 Key Features

*   **Multimodal AI**: Combines image analysis (`EfficientNet-B1`) with environmental sensor data (Temp, Humidity, Soil pH).
*   **RAG Pipeline**: Retrieves similar historical disease cases from a vector database of 57k+ images (PlantVillage).
*   **Real-time Reasoning**: Uses `Flan-T5-Small` to generate explainable diagnoses and actionable advice.
*   **IoT Simulation**: Includes a full sensor data generator for realistic testing.
*   **Edge Optimized**: Designed to run on CPU with models < 400MB.
*   **Progressive Streaming**: WebSocket API provides real-time feedback on the analysis process.

## 🏗️ System Architecture

The system follows a microservices-ready architecture:

1.  **Mobile App**: Captures images & views alerts.
2.  **API Gateway**: FastAPI backend handling Uploads, Auth, and WebSockets.
3.  **AI Engine**:
    *   **Embedder**: EfficientNet-B1 (1280 dim).
    *   **Vector DB**: FAISS (for fast similarity search).
    *   **LLM**: Google Flan-T5-Small (Instruction tuned).
4.  **Data Layer**: PostgreSQL (Metadata), Redis (Cache), TimescaleDB (Sensor Logs).

See [System Architecture Docs](docs/system_architecture.md) for details.

## 🛠️ Installation & Setup

### Prerequisites
*   Python 3.10+
*   PostgreSQL (Optional for MVP, defaults to SQLite)
*   Redis (Optional)

### 1. Clone the Repository
```bash
git clone https://github.com/DIRA-digital-era/DAAI.git
cd DAAI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize Database & Vector Index
To ingest the PlantVillage dataset and build the FAISS index:
```bash
python scripts/ingest_data.py
```

### 4. Run the API Server
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## 🎮 Simulation Tools

### Sensor Generator
Generate realistic sensor streams (Temperature, Humidity, Soil Moisture) with configurable conditions (Normal, Disease Risk, Sensor Faults).
```bash
python simulation/sensor_generator.py
```

### IoT Device Simulator
Simulate a field device sending data to the backend.
```bash
python simulation/iot_device.py
```

## 📚 Documentation
*   [API Blueprint](docs/api_blueprint.md) - REST & WebSocket endpoints.
*   [AI Pipeline](docs/ai_pipeline.md) - Deep dive into the RAG model.
*   [Database Schema](docs/database_schema.sql) - MySQL/PostgreSQL structure.
*   [Optimization Strategy](docs/optimization.md) - Deployment notes for Edge/CPU.

## 🧪 Testing

Run the included verification script to ensure the API is healthy:
```bash
python verify_api.py
```

___
*Developed by the Agrichain Engineering Team*
