# DOTA-INTEL Project Architecture & ML Pipeline Report

## Executive Summary
The **dota_train** project is an end-to-end intelligence and surveillance web application (labeled internally as *DOTA-INTEL v2.0*). It provides a full-stack platform for uploading images, videos, and real-time streams to detect and track various targets with a focus on aerial views and military ground vehicles. The system is split into a React-based frontend UI and a FastAPI backend that orchestrates a sophisticated multi-stage Machine Learning pipeline using YOLOv8 models, view classification, and object tracking with Re-identification (ReID).

---

## 1. Overall System Architecture
The application follows a standard Client-Server architecture:
*   **Frontend (UI)**: Built with React and Vite, using `framer-motion` for animations. It features a dashboard with uploading capabilities, stream viewing, parameter tuning (confidence thresholds), and rich result visualization (bounding boxes, oriented bounding boxes, and charts).
*   **Backend (API)**: A Python FastAPI server ([api/main.py](file:///c:/Users/sanjay/matr/dota_train/api/main.py)) that handles HTTP requests and WebSockets for real-time video streaming. It exposes REST endpoints for single image inference (`/predict`), batched images (`/predict/batch`), and video processing (`/predict/video`).

---

## 2. Machine Learning Pipeline
The core of the application is a dynamic, multi-stage ML pipeline that adjusts its behavior based on the perspective (view) of the input media.

### Stage A: View Classification ([view_classifier.py](file:///c:/Users/sanjay/matr/dota_train/view_classifier.py))
Before running heavy object detection models, the system determines the perspective of the image, classifying it as either **[aerial](file:///c:/Users/sanjay/matr/dota_train/model_registry.py#115-142)** (top-down view) or **[ground](file:///c:/Users/sanjay/matr/dota_train/model_registry.py#105-107)** (horizontal view).
1.  **Primary Method (CNN)**: Uses a trained EfficientNet-B0 model ([view_classifier_cnn.pt](file:///c:/Users/sanjay/matr/dota_train/view_classifier_cnn.pt)), applying a softmax to determine groundedness probability.
2.  **Fallback Method (Heuristics)**: If the CNN model is unavailable, the pipeline gracefully falls back to a clever heuristic algorithm analyzing three visual signals using OpenCV:
    *   **Sky Detection**: Uses HSV masking in the top 20% of the image to find blue skies or white overcast clouds.
    *   **Horizon Detection**: Uses Canny edge detection and Hough line transforms in the middle band of the image to find coherent horizontal lines.
    *   **Texture Isotropy**: Compares the Laplacian variance between the top half (usually smooth sky) and the bottom half (textured ground).
    
    A combined score > 0.5 designates the image as `"ground"`, otherwise `"aerial"`. Users can also hard-override this classification from the UI.

### Stage B: Object Detection ([model_registry.py](file:///c:/Users/sanjay/matr/dota_train/model_registry.py))
Based on the view classification, the [predict](file:///c:/Users/sanjay/matr/dota_train/model_registry.py#208-247) function lazy-loads and routes the image to specific YOLO models.

*   **Aerial View Pipeline**:
    *   **Model**: YOLOv8m-OBB ([yolov8m-obb.pt](file:///c:/Users/sanjay/matr/dota_train/yolov8m-obb.pt))
    *   **Task**: Oriented Bounding Box (OBB) detection. Finding angled bounding boxes is critical for dense top-down imagery.
    *   **Targets**: 16 predefined DOTA classes (e.g., planes, ships, storage tanks, harbors, helicopters).
*   **Ground View Pipeline**: Uses a dual-model approach:
    1.  **Primary Model**: ORION 12L ([orion12l.pt](file:///c:/Users/sanjay/matr/dota_train/orion12l.pt)) targeting 4 specific military vehicle classes (AFV, APC, MEV, LAV).
    2.  **Supplemental Model**: YOLO26L-COCO ([yolo26lcoco.pt](file:///c:/Users/sanjay/matr/dota_train/yolo26lcoco.pt)), which acts as a general-purpose detector. Its output is strictly filtered to keep only 7 contextually relevant classes (person, car, truck, bus, motorcycle, bicycle, boat).
    *   **Deduplication**: Since two models run simultaneously on ground images, overlapping bounding boxes are merged and deduplicated using non-maximum suppression utilities (`deduplicate_ground` in [result_utils.py](file:///c:/Users/sanjay/matr/dota_train/result_utils.py)).

### Stage C: Video Tracking & ReID ([api/main.py](file:///c:/Users/sanjay/matr/dota_train/api/main.py) & [reid_utils.py](file:///c:/Users/sanjay/matr/dota_train/reid_utils.py))
For video endpoints (`/predict/video` and WebSocket streaming), the system implements multi-object tracking.
*   **Tracker**: Uses standard Ultralytics trackers (e.g., `bytetrack` or `botsort`). As objects move between frames, they are assigned unique Track IDs.
*   **Re-Identification (ReID)**: If enabled, the system uses deep metric learning to maintain tracking consistency even if an object is temporarily occluded.
    *   Target crops are extracted and embedded into feature vectors using an OSNet model.
    *   A `FeatureGallery` keeps a history of embeddings for each track ID.
    *   At the end of processing (or continuously in streams), a merge map is computed using cosine similarity thresholds (`reid_sim_thresh`) to merge fragmented IDs that look identical (e.g., ID 5 and ID 12 are merged if they are the same vehicle).

### Stage D: Annotation and Post-Processing ([result_utils.py](file:///c:/Users/sanjay/matr/dota_train/result_utils.py))
The pipeline normalizes the outputs (standard `xyxy` bounding boxes vs [obb](file:///c:/Users/sanjay/matr/dota_train/api/main.py#232-258) boxes), counts the number of entities per class, and renders the bounding boxes onto the image using OpenCV before sending base64 payloads back to the client.

---

## 3. Directory Structure
*   **`api/`**: Contains the FastAPI server ([main.py](file:///c:/Users/sanjay/matr/dota_train/api/main.py)) routing requests to the ML backend.
*   **`ui/`**: Contains the React/Vite source code. The main entry point is [App.jsx](file:///c:/Users/sanjay/matr/dota_train/ui/src/App.jsx), providing the interactive dashboard.
*   **[models/](file:///c:/Users/sanjay/matr/dota_train/api/main.py#520-523) & Root [.pt](file:///c:/Users/sanjay/matr/dota_train/orion12l.pt) files**: The trained YOLO weights ([yolov8m-obb.pt](file:///c:/Users/sanjay/matr/dota_train/yolov8m-obb.pt), [yolo26lcoco.pt](file:///c:/Users/sanjay/matr/dota_train/yolo26lcoco.pt), [orion12l.pt](file:///c:/Users/sanjay/matr/dota_train/orion12l.pt), [view_classifier_cnn.pt](file:///c:/Users/sanjay/matr/dota_train/view_classifier_cnn.pt)).
*   **`scripts/`**: Utility Python scripts for building datasets, converting label formats, and training the view classifier.
*   **`config/`**: Contains YAML tracking configurations (`bytetrack.yaml`, `botsort.yaml`).
*   **`video_results/`**: The output sink directory for annotated, tracked mp4 videos generated by the system.

## Conclusion
The **dota_train** codebase represents a robust, highly modular intelligence pipeline. By separating concerns—contextual view classification, specialized multi-model inference based on perspective, and advanced tracking with metric learning re-identification—it achieves a flexible and powerful computer vision system wrapped in a modern web UI.
