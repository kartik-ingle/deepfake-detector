import os
import cv2

dataset_path = "dataset"

cropped_dataset_path = "cropped_dataset"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

for split in ["train", "validation", "test"]:

    for category in ["real", "fake"]:

        input_folder = os.path.join(
            dataset_path,
            split,
            category
        )

        output_folder = os.path.join(
            cropped_dataset_path,
            split,
            category
        )

        os.makedirs(output_folder, exist_ok=True)

        for filename in os.listdir(input_folder):

            img_path = os.path.join(
                input_folder,
                filename
            )

            img = cv2.imread(img_path)

            if img is None:
                continue

            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            if len(faces) == 0:

                print(f"No face detected in: {filename}")

                continue

            x, y, w, h = faces[0]

            face_crop = img[
                y:y+h,
                x:x+w
            ]

            save_path = os.path.join(
                output_folder,
                filename
            )

            cv2.imwrite(
                save_path,
                face_crop
            )

            print(f"Saved: {save_path}")