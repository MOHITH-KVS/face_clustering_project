import cv2
import os
from mtcnn import MTCNN

input_folder = 'frames'
output_folder = 'cropped_faces'
os.makedirs(output_folder, exist_ok=True)

detector = MTCNN()
frame_files = sorted(os.listdir(input_folder))

face_count = 0

for file in frame_files:
    img_path = os.path.join(input_folder, file)
    img = cv2.imread(img_path)

    if img is None:
        continue

    result = detector.detect_faces(img)

    for i, face in enumerate(result):
        x, y, width, height = face['box']
        x, y = abs(x), abs(y)  # prevent negative values

        # Crop face
        face_crop = img[y:y+height, x:x+width]

        # Save cropped face
        face_path = os.path.join(output_folder, f"face_{face_count}.jpg")
        cv2.imwrite(face_path, face_crop)
        face_count += 1

print(f"✅ Done: Saved {face_count} cropped faces in '{output_folder}'")
