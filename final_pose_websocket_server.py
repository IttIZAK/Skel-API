import base64
import cv2
import numpy as np
import joblib
import json
import time
import os
from datetime import datetime
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import mediapipe as mp

app = FastAPI()

model = joblib.load("pose_model.pkl")
scaler = joblib.load("pose_scaler.pkl")

pose_counts = {}
reps_counts = {}
pose_states = {}
last_count_times = {}

mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def extract_features(landmarks):
    def get_coords(idx):
        lm = landmarks.landmark[idx]
        return [lm.x, lm.y]

    angles = []
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.RIGHT_HIP.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_KNEE.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_ANKLE.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.RIGHT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_ELBOW.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_WRIST.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_HIP.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_KNEE.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_ANKLE.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_ELBOW.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_WRIST.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.RIGHT_EAR.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_HIP.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_EAR.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_HIP.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.RIGHT_ELBOW.value)))
    angles.append(calculate_angle(get_coords(mp_pose.PoseLandmark.RIGHT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                  get_coords(mp_pose.PoseLandmark.LEFT_ELBOW.value)))

    return np.array(angles).reshape(1, -1)

def predict_pose(landmarks):
    features = extract_features(landmarks)
    features_scaled = scaler.transform(features)
    predicted_pose = model.predict(features_scaled)[0]
    confidence = max(model.predict_proba(features_scaled)[0])
    return predicted_pose, confidence

def count_reps(landmarks, predicted_pose, client_id):
    reps_counts.setdefault(predicted_pose, {})
    reps_counts[predicted_pose].setdefault(client_id, 0)
    state = pose_states.get(client_id, {"direction": None})
    lm = landmarks.landmark

    def get_coords(idx): return [lm[idx].x, lm[idx].y]

    if predicted_pose == "squat":
        angle = calculate_angle(get_coords(mp_pose.PoseLandmark.RIGHT_HIP.value),
                                get_coords(mp_pose.PoseLandmark.RIGHT_KNEE.value),
                                get_coords(mp_pose.PoseLandmark.RIGHT_ANKLE.value))
        if angle < 90 and state["direction"] != "down":
            state["direction"] = "down"
        if angle > 160 and state["direction"] == "down":
            reps_counts[predicted_pose][client_id] += 1
            state["direction"] = "up"

    elif predicted_pose == "pushup":
        angle = calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                get_coords(mp_pose.PoseLandmark.LEFT_ELBOW.value),
                                get_coords(mp_pose.PoseLandmark.LEFT_WRIST.value))
        if angle < 90 and state["direction"] != "down":
            state["direction"] = "down"
        if angle > 160 and state["direction"] == "down":
            reps_counts[predicted_pose][client_id] += 1
            state["direction"] = "up"

    elif predicted_pose == "situp":
        angle = calculate_angle(get_coords(mp_pose.PoseLandmark.LEFT_HIP.value),
                                get_coords(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                get_coords(mp_pose.PoseLandmark.LEFT_EAR.value))
        if angle < 100 and state["direction"] != "up":
            state["direction"] = "up"
        if angle > 140 and state["direction"] == "up":
            reps_counts[predicted_pose][client_id] += 1
            state["direction"] = "down"

    pose_states[client_id] = state

@app.websocket("/ws/pose")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    client_id = f"{websocket.client.host}_{int(time.time() * 1000)}" if websocket.client else f"unknown_{int(time.time() * 1000)}"
    print(f"[CONNECTED] {client_id}")

    pose_counts.setdefault(client_id, {})
    last_count_times.setdefault(client_id, {})
    pose_states.setdefault(client_id, {})

    current_target_pose = "squat"
    cooldown_seconds = 2

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      enable_segmentation=False,
                      min_detection_confidence=0.7,
                      min_tracking_confidence=0.7) as pose_detector:
        try:
            while True:
                data = await websocket.receive_text()

                try:
                    if data.startswith('{'):
                        command = json.loads(data)
                        if 'target_pose' in command:
                            current_target_pose = command['target_pose']
                            print(f"[TARGET] {client_id}: {current_target_pose}")
                        continue

                    decoded_data = base64.b64decode(data)
                    np_data = np.frombuffer(decoded_data, dtype=np.uint8)
                    frame = cv2.imdecode(np_data, cv2.IMREAD_COLOR)

                    if frame is None:
                        raise ValueError("Failed to decode image")

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
                    os.makedirs("debug_frames", exist_ok=True)
                    frame_path = f"debug_frames/frame_{client_id}_{timestamp}.jpg"
                    cv2.imwrite(frame_path, frame)
                    print(f"[RECEIVED FRAME] from {client_id} → saved to {frame_path}")

                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose_detector.process(image_rgb)

                    response = {
                        "pose": "N/A",
                        "confidence": 0.0,
                        "count": 0,
                        "reps": 0,
                        "target": current_target_pose,
                        "error": None
                    }

                    if results.pose_landmarks:
                        print(f"\033[92m[POSE DETECTED]\033[0m for {client_id}")
                        predicted_pose, confidence = predict_pose(results.pose_landmarks)
                        print(f" → Predicted: {predicted_pose}, confidence: {confidence:.3f}")

                        pose_counts[client_id].setdefault(current_target_pose, 0)
                        last_count_times[client_id].setdefault(current_target_pose, 0)

                        now = time.time()
                        if predicted_pose == current_target_pose and now - last_count_times[client_id][current_target_pose] >= cooldown_seconds:
                            pose_counts[client_id][current_target_pose] += 1
                            last_count_times[client_id][current_target_pose] = now

                        count_reps(results.pose_landmarks, predicted_pose, client_id)

                        response.update({
                            "pose": predicted_pose,
                            "confidence": round(confidence, 3),
                            "count": pose_counts[client_id][current_target_pose],
                            "reps": reps_counts.get(predicted_pose, {}).get(client_id, 0)
                        })
                    else:
                        print(f"\033[93m[NO POSE DETECTED]\033[0m for {client_id}")

                    await websocket.send_text(json.dumps(response))

                except Exception as e:
                    print(f"\033[91m[ERROR]\033[0m {client_id}: {e}")
                    await websocket.send_text(json.dumps({
                        "pose": "N/A",
                        "confidence": 0.0,
                        "count": 0,
                        "reps": 0,
                        "target": current_target_pose,
                        "error": str(e)
                    }))

        except WebSocketDisconnect:
            print(f"[DISCONNECTED] {client_id}")
            pose_counts.pop(client_id, None)
            last_count_times.pop(client_id, None)
            pose_states.pop(client_id, None)
        except Exception as e:
            print(f"\033[91m[CRITICAL ERROR]\033[0m {client_id}: {e}")

##python -m uvicorn final_pose_websocket_server:app --reload --host 0.0.0.0 --port 8000