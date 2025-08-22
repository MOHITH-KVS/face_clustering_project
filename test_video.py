import os
import cv2
import numpy as np
import pickle
from keras_facenet import FaceNet

# ===== Load FaceNet model =====
embedder = FaceNet()

# ===== Load trained k-NN model =====
if not os.path.exists("knn_face_model.pkl"):
    print("❌ No k-NN model found. Run cluster_faces.py first.")
    exit()

with open("knn_face_model.pkl", "rb") as f:
    knn = pickle.load(f)

# ===== Load cluster mapping for label names =====
with open("cluster_mapping.pkl", "rb") as f:
    cluster_mapping = pickle.load(f)

print(f"✅ Loaded k-NN model with {len(set(cluster_mapping.values()))} clusters.")

# ===== Set video path =====
VIDEO_PATH = "movie1.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Failed to open video.")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"🎥 Total frames: {total_frames}")

# ===== Fast forward until first face is found =====
print("⏩ Searching quickly for first face...")
frame_index = 0
frame_skip = 30  # skip this many frames while searching
face_found = False

while not face_found:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    if not ret:
        print("⚠️ End of video reached. No face found.")
        cap.release()
        exit()

    faces = embedder.extract(frame, threshold=0.95)
    if faces:
        print(f"✅ First face detected at frame {frame_index}")
        face_found = True
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index - 5))  # rewind slightly
        break

    frame_index += frame_skip

# ===== Main loop =====
print("🎞️ Starting main face recognition loop...")
while True:
    ret, frame = cap.read()
    if not ret:
        print("✅ End of video.")
        break

    faces = embedder.extract(frame, threshold=0.95)
    for face in faces:
        x, y, w, h = face['box']
        h_frame, w_frame = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        x2, y2 = min(w_frame, x + w), min(h_frame, y + h)
        face_crop = frame[y:y2, x:x2]

        if face_crop.size == 0:
            continue

        try:
            embedding = embedder.embeddings([face_crop])[0]
        except:
            continue

        # Predict using k-NN
        pred_label = knn.predict([embedding])[0]
        dist, _ = knn.kneighbors([embedding], n_neighbors=1)
        if dist[0][0] < 0.4:  # confidence threshold
            label = f"cluster_{pred_label}"
        else:
            label = "unknown"

        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Face Recognition (Agglomerative + k-NN)", frame)
    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break
    # Fast forward/backward controls
    elif key == ord("f"):
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(current + 500, total_frames))
    elif key == ord("b"):
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(current - 500, 0))
    elif key == 83:  # →
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(current + 100, total_frames))
    elif key == 81:  # ←
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(current - 100, 0))

cap.release()
cv2.destroyAllWindows()
