import os
import shutil
import tempfile
import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Tekshirib ko'rmoqchi bo'lgan ixtiyoriy videongiz yo'li:
VIDEO_PATH = r"D:\imoishora\imo_ishora_videos\Fasllar\Yoz.mp4"

def preview_video(video_path):
    if not os.path.exists(video_path):
        print(f"Fayl topilmadi: {video_path}")
        return

    # Unicode muammosini oldini olish uchun vaqtincha ASCII faylga nusxalaymiz
    temp_dir = tempfile.gettempdir()
    temp_video = os.path.join(temp_dir, "temp_preview.mp4")
    shutil.copy2(video_path, temp_video)

    cap = cv2.VideoCapture(temp_video)

    # Mukammal aniqlik uchun model_complexity=2 (yoki tezroq ishlashi uchun 1)
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # BGR dan RGB ga o'tkazish
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            # Chizish uchun qayta BGR ga o'tkazish
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # 1. Yuz konturi (imo-ishorada mimika muhim)
            mp_drawing.draw_landmarks(
                image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )
            # 2. Tana (Pose)
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )
            # 3. Chap qo'l (21 ta nuqta)
            mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            # 4. O'ng qo'l (21 ta nuqta)
            mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            cv2.imshow("MediaPipe Skelet Tekshiruvi (Chiqish uchun 'q' bosing)", image)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    if os.path.exists(temp_video):
        os.remove(temp_video)

if __name__ == "__main__":
    preview_video(VIDEO_PATH)