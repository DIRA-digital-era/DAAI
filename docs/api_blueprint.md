# Agrichain AI API Blueprint

## Base URL
`https://api.agrichain.com/v1`

## Authentication (`/auth`)
*   **POST** `/auth/register`
    *   Input: `{ "email": "...", "password": "...", "role": "farmer" }`
    *   Output: `{ "token": "jwt...", "user_id": "uuid" }`
*   **POST** `/auth/login`
    *   Input: `{ "email": "...", "password": "..." }`
    *   Output: `{ "token": "jwt..." }`

## Inspections (`/inspections`)
*   **POST** `/inspections/upload`
    *   **Multipart/Form-Data**: `file` (Image), `metadata` (JSON String)
    *   Output: `{ "image_id": "uuid", "upload_url": "s3://..." }`
*   **GET** `/inspections`
    *   Query: `page=1`, `limit=20`
    *   Output: List of past inspections.
*   **GET** `/inspections/{id}`
    *   Output: Full details of a specific inspection (including sensor logs at that time).

## Sensor Data (`/sensors`)
*   **POST** `/sensors/ingest`
    *   Input: `{ "device_id": "...", "readings": { "temp": 25.5, ... } }`
    *   Output: `{ "status": "ok" }`
*   **GET** `/sensors/stream?device_id=...`
    *   **SSE (Server-Sent Events)** endpoint for live graph updates on the mobile dashboard.

## Real-time Inference (`/stream`)
### WebSocket `/stream/ws/inspect`

**Protocol Flow:**

1.  **Client Connects**: `ws://api.agrichain.com/v1/stream/ws/inspect?token=jwt...`
2.  **Client Sends**:
    ```json
    {
      "action": "inspect",
      "image_id": "uuid-of-uploaded-image" 
      // OR
      "image_base64": "raw-bytes..." 
    }
    ```
3.  **Server Streams Events**:
    *   `{"status": "processing", "step": "preprocessing", "message": "Resizing and normalizing image..."}`
    *   `{"status": "processing", "step": "embedding", "message": "Generating vector embedding..."}`
    *   `{"status": "processing", "step": "retrieving", "message": "Searching 57k database for matches..."}`
    *   `{"status": "processing", "step": "analyzing", "message": "Fusing sensor data and reasoning..."}`
    *   `{"status": "streaming", "chunk": "The plant appears to be suffering from..."}` (Token-by-token LLM output)
    *   `{"status": "complete", "result": { ... final json ... }}`

## Mobile Implementation Guide
*   **Language**: Flutter / React Native
*   **State Management**: Use a state machine (Idle -> Uploading -> Connecting WS -> Receiving Stream -> Done).
*   **Offline Mode**: Queue sensor data locally (SQLite) and sync when online using `/sensors/ingest/batch`.
