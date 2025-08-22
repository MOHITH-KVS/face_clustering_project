import cv2
import os

video_path = 'movie.mkv'  # make sure movie.mp4 is in the same folder
output_folder = 'frames'
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)
frame_rate = 1  # 1 frame per second
frame_count = 0
saved_count = 0

fps = int(cap.get(cv2.CAP_PROP_FPS))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count % (fps * frame_rate) == 0:
        frame_path = os.path.join(output_folder, f"frame_{saved_count}.jpg")
        cv2.imwrite(frame_path, frame)
        saved_count += 1
    frame_count += 1

cap.release()
print(f"✅ Extracted {saved_count} frames to '{output_folder}'")
