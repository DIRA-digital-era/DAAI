# Agrichain AI System Architecture

This document outlines the high-level architecture of the Agrichain AI system, detailing how IoT sensors, mobile applications, and the AI backend interact to provide disease detection and crop management insights.

## System Overview

The Agrichain AI system is designed as a distributed IoT-AI ecosystem. It collects data from field sensors and mobile devices, processes it in the cloud using advanced ML models, and delivers actionable insights back to farmers.

### High-Level Architecture Diagram

```mermaid
graph TD
    subgraph Field_Level ["Field Level (Edge)"]
        IoT[IoT Sensors] -->|MQTT/CoAP| EdgeGW[Edge Gateway]
        MobileWithCam[Mobile App (Camera)] -->|HTTP/REST| CloudAPI
        Human[Farmer Input] -->|App Interface| MobileWithCam
    end

    subgraph Cloud_Backend ["Cloud Backend (Processing)"]
        EdgeGW -->|Stream| Ingestion[Data Ingestion Service]
        Ingestion -->|Writes| TSDB[(Time-Series DB)]
        
        CloudAPI[API Gateway (FastAPI)] -->|Auth & Routing| Services
        
        subgraph Services ["Core Services"]
            Auth[Auth Service]
            Upload[Image Upload]
            Inspect[Inspection Engine]
            Streamserv[Stream Processor]
        end
        
        Inspect -->|Queries| VectorDB[(Vector DB / RAG)]
        Inspect -->|Queries| TSDB
        Inspect -->|Inference| AI_Models[AI Models]
    end

    subgraph AI_Core ["AI Intelligence"]
        AI_Models -->|Image Feats| EffNet[EfficientNet-B1]
        AI_Models -->|Reasoning| FlanT5[Flan-T5 (LLM)]
        AI_Models -->|Ranking| Reranker[Cross-Encoder]
    end

    subgraph Mobile_App ["Mobile Application"]
        MobileWithCam -->|View Results| CloudAPI
        MobileWithCam -->|Receive Alerts| PushNotif[Push Notifications]
    end
```

## Data Flow

1.  **Data Collection**:
    *   **IoT Sensors**: Continuously monitor environmental conditions (Temperature, Humidity, Soil Moisture, pH, Light, Gas).
    *   **Mobile App**: Captures crop images and collects farmer observations (symptoms, crop type).

2.  **Data Ingestion**:
    *   Sensor data is streamed to the backend and stored in a time-series database.
    *   Images are uploaded via REST API, processed, and stored in object storage (or local file system for MVP), with metadata in a relational DB.

3.  **Processing & Inference**:
    *   **Image Analysis**: The uploaded image is passed through `EfficientNet-B1` to generate a vector embedding.
    *   **RAG Lookup**: This embedding queries the Vector DB to find similar past disease cases.
    *   **Context Retrieval**: The system fetches recent sensor readings for the specific crop/location from the Time-Series DB.
    *   **Reasoning**: A Large Language Model (`Flan-T5`) receives a prompt containing:
        *   The new observation (metadata).
        *   Retrieved similar cases (for few-shot learning/context).
        *   **Recent Sensor Data** (Contextual clues like "High Humidity").
    *   **Output**: The LLM generates a JSON response with health status, diagnosis, and recommended actions.

4.  **Insight Delivery**:
    *   The analyzed result is sent back to the mobile app.
    *   If critical thresholds (e.g., high probability of blight + high humidity) are met, alerts are pushed to the user.

## Component Breakdown

### 1. IoT Sensors (Simulation)
*   **Role**: Provide environmental context.
*   **Data Points**:
    *   `soil_moisture` (percentage)
    *   `temperature` (Celsius)
    *   `humidity` (relative percentage)
    *   `light_intensity` (lux)
    *   `soil_ph` (0-14 scale)
    *   `gas_levels` (CO2, NH3 in ppm)

### 2. Mobile Application
*   **Role**: User interface for farmers.
*   **Features**:
    *   Photo capture and upload.
    *   Real-time inspection results.
    *   Manual entry of symptoms.
    *   Dashboard for sensor monitoring.

### 3. API Gateway (`app.py`)
*   **Technology**: FastAPI.
*   **Endpoints**:
    *   `/upload`: Handle image uploads.
    *   `/inspections`: Retrieve past records.
    *   `/stream`: WebSocket for real-time inference feedback.

### 4. Inspection Engine (`services/inspection_output.py`)
*   **Role**: Orchestrates the AI analysis.
*   **Logic**:
    *   `Embed` -> `Retrieve` -> `Rerank` -> `Fusion (Sensor Data)` -> `Generate`.

### 5. AI Models
*   **Embedding Model**: `EfficientNet-B1` (ImageNet weights).
*   **LLM**: `Flan-T5-Base` (Instruction tuned).
*   **Reranker**: Cross-Encoder (for refining retrieved candidates).
