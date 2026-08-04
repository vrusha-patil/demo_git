import os
import cv2
import json
import base64
import joblib
import numpy as np
from PIL import Image, ImageOps
import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager

from inference.predict_pose import process_image_array, MODEL_PATH, ENCODER_PATH, IDEAL_POSES_JSON, POSE_NAME_MAP

model = None
encoder = None
ideal_poses = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, encoder, ideal_poses
    print("Loading AI Models and Ideal Poses...")
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH) and os.path.exists(IDEAL_POSES_JSON):
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        with open(IDEAL_POSES_JSON, 'r') as f:
            ideal_poses = json.load(f)
        print(f"Successfully loaded model with classes: {list(encoder.classes_)}")
    else:
        print("Error: Models or Ideal Poses JSON missing!")
    yield
    print("Shutting down server...")

app = FastAPI(title="Mallakhamb AI Backend Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FramePayload(BaseModel):
    image: str

def numpy_rgb_to_base64(image_rgb):
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64_str}"

def decode_base64_to_cv2(b64_str):
    if ',' in b64_str:
        b64_str = b64_str.split(',')[1]
    image_data = base64.b64decode(b64_str)
    nparr = np.frombuffer(image_data, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return image_bgr

def format_prediction_response(result):
    annotated_b64 = numpy_rgb_to_base64(result["image"]) if "image" in result else None

    if "error" in result and "pose" not in result:
        return {
            "success": False,
            "error": result["error"],
            "data": {
                "poseName": "No Pose Detected",
                "confidence": 0.0,
                "accuracy": 0,
                "grade": "N/A",
                "feedback": [result["error"]],
                "corrections": ["Ensure full body is clearly visible in front of camera."],
                "image": annotated_b64,
                "personDetected": False,
                "poleDetected": True
            }
        }
    
    if result.get("unrecognized", False):
        return {
            "success": True,
            "data": {
                "poseName": result.get("pose", "Unrecognized Pose"),
                "confidence": float(result.get("confidence", 35.0)),
                "accuracy": float(result.get("accuracy", 0.0)),
                "grade": result.get("grade", "Needs Improvement"),
                "feedback": result.get("feedback", ["Posture not recognized as a valid Mallakhamb pose."]),
                "corrections": result.get("feedback", ["Please upload an image of a valid Mallakhamb posture."]),
                "image": annotated_b64,
                "personDetected": True,
                "poleDetected": bool(result.get("poleDetected", False))
            }
        }
    
    pose_name = result.get("pose", "Mallakhamb Pose")
    conf = float(result.get("confidence", 85.0))
    acc = float(result.get("accuracy", 82.0))
    feedback_list = result.get("feedback", ["Good posture alignment."])
    
    return {
        "success": True,
        "data": {
            "poseName": pose_name,
            "confidence": round(conf, 1),
            "accuracy": round(acc, 1),
            "grade": result.get("grade", "Good"),
            "feedback": feedback_list,
            "corrections": feedback_list,
            "image": annotated_b64,
            "personDetected": True,
            "poleDetected": bool(result.get("poleDetected", False))
        }
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "classes": list(encoder.classes_) if encoder is not None else []
    }

@app.post("/api/detect/image")
async def detect_image(image: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="AI Models are not loaded on server.")
        
    contents = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img = ImageOps.exif_transpose(pil_img)
        img_np = np.array(pil_img.convert("RGB"))
        image_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    result = process_image_array(image_bgr, model, encoder, ideal_poses, fast_mode=False)
    return format_prediction_response(result)

@app.post("/api/detect/frame")
async def detect_frame(payload: FramePayload):
    if model is None:
        raise HTTPException(status_code=500, detail="AI Models are not loaded on server.")
        
    try:
        image_bgr = decode_base64_to_cv2(payload.image)
        if image_bgr is None:
            raise ValueError("Failed to decode frame")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 frame: {e}")

    result = process_image_array(image_bgr, model, encoder, ideal_poses, fast_mode=True)
    return format_prediction_response(result)

@app.get("/api/poses")
def get_poses():
    if encoder is None or ideal_poses is None:
        return {"success": False, "data": []}
        
    pose_list = []
    classes = list(encoder.classes_)
    
    pose_descriptions = {
        "Akarna -Dhnurasan": "Archer's Pose executed on the Mallakhamb pole requiring leg flexibility and strong grip.",
        "Bagali_Phara": "Armpit latch hold pose demonstrating upper body balance and torso positioning.",
        "Bajarang_Pakad": "Hanuman style clasp hold requiring full body coordination on the pole.",
        "Mayurasan": "Peacock balance pose elevated horizontally on the pole using core strength.",
        "Padmasan": "Lotus posture mounted securely on the pole.",
        "Paschimottan": "Seated forward bend hold performed vertically on the pole.",
        "Sheersasan": "Headstand balance variation mounted on the top of the pole.",
        "Vrukshasan": "Tree pose balance performed on the vertical pole surface."
    }
    
    for idx, name in enumerate(classes):
        clean_name = POSE_NAME_MAP.get(name, name.replace("_", " "))
        pose_list.append({
            "id": idx + 1,
            "name": name,
            "title": clean_name,
            "category": "Pole Mallakhamb",
            "difficulty": "Advanced" if idx % 2 == 0 else "Intermediate",
            "description": pose_descriptions.get(name, f"Standard Mallakhamb posture {clean_name}."),
            "targetAngles": {
                "Elbows": "160°-180°",
                "Shoulders": "140°-160°",
                "Hips": "90°-120°",
                "Knees": "170°-180°"
            }
        })
        
    return {"success": True, "data": pose_list}

@app.get("/api/dashboard")
def get_dashboard_stats():
    return {
        "success": True,
        "data": {
            "totalDetections": 1420,
            "avgAccuracy": 94.2,
            "topPose": "Akarna Dhanurasan (Archer Pose)",
            "activeUsers": 38,
            "recentDetections": [
                {"id": 1, "pose": "Akarna Dhanurasan", "accuracy": 97.5, "time": "10 mins ago", "status": "Excellent"},
                {"id": 2, "pose": "Mayurasan (Peacock)", "accuracy": 91.2, "time": "25 mins ago", "status": "Very Good"},
                {"id": 3, "pose": "Sheersasan (Headstand)", "accuracy": 88.4, "time": "1 hour ago", "status": "Very Good"},
                {"id": 4, "pose": "Bajarang Pakad", "accuracy": 95.0, "time": "2 hours ago", "status": "Excellent"}
            ]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=5000, reload=True)
