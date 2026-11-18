import os
import json
import shutil
import tempfile
import time
import gc
import ctypes
import cv2
import numpy as np
from tqdm import tqdm
from mediapipe.python.solutions import holistic as mp_holistic

# Yo'llar
BASE_DIR = r"D:\imoishora"
VIDEOS_DIR = os.path.join(BASE_DIR, "imo_ishora_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset_npy")
METADATA_FILE = os.path.join(BASE_DIR, "labels_map.json")
ERROR_LOG_FILE = os.path.join(BASE_DIR, "extract_errors.log")

# FAQAT Ko'z va Qosh nuqtalari (Lablar butunlay olib tashlandi - jami 14 ta nuqta)
# 33, 133, 159, 145 - Chap ko'z burchaklari va qovoqlari
# 362, 263, 386, 374 - O'ng ko'z burchaklari va qovoqlari
# 70, 105, 107 - Chap qosh (tashqi, o'rta, ichki)
# 300, 334, 336 - O'ng qosh (tashqi, o'rta, ichki)
FACE_EYE_BROW_INDICES = [
    33, 133, 159, 145,
    362, 263, 386, 374,
    70, 105, 107,
    300, 334, 336
]

FEATURE_DIM = 33 * 4 + 21 * 3 + 21 * 3 + len(FACE_EYE_BROW_INDICES) * 3  # Jami: 300

def prevent_windows_sleep(enable=True):
    """Kompyuter kechasi Sleep rejimiga o'tib qolmasligini ta'minlaydi"""
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        if enable:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        else:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass

def clean_word_name(raw_name):
    """Ko'rinmas maxsus belgilarni (masalan, soft-hyphen \u00ad) tozalaydi"""
    cleaned = raw_name.replace("\u00ad", "").replace("\u200b", "").strip()
    return cleaned if cleaned else raw_name.strip()

def extract_and_normalize_keypoints(results):
    """
    Har bir kadrdan nuqtalarni oladi va yelka markaziga nisbatan normallashtiradi.
    Jami vektor o'lchami: Pose(132) + LeftHand(63) + RightHand(63) + EyeBrow(42) = 300
    """
    center_x, center_y, scale = 0.5, 0.5, 1.0
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        l_sh = np.array([lm[11].x, lm[11].y], dtype=np.float32)
        r_sh = np.array([lm[12].x, lm[12].y], dtype=np.float32)
        center_x = float((l_sh[0] + r_sh[0]) / 2.0)
        center_y = float((l_sh[1] + r_sh[1]) / 2.0)
        dist = float(np.linalg.norm(l_sh - r_sh))
        if dist > 0.05:
            scale = dist

    def norm_x(x): return (x - center_x) / scale
    def norm_y(y): return (y - center_y) / scale
    def norm_z(z): return z / scale

    # 1. Pose - Yelka, tirsak, bilak va tana (0:132)
    if results.pose_landmarks:
        pose = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z), res.visibility] 
                         for res in results.pose_landmarks.landmark], dtype=np.float32).flatten()
    else:
        pose = np.full(33 * 4, np.nan, dtype=np.float32)

    # 2. Chap qo'l (132:195)
    if results.left_hand_landmarks:
        lh = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z)] 
                       for res in results.left_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        lh = np.full(21 * 3, np.nan, dtype=np.float32)

    # 3. O'ng qo'l (195:258)
    if results.right_hand_landmarks:
        rh = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z)] 
                       for res in results.right_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        rh = np.full(21 * 3, np.nan, dtype=np.float32)

    # 4. Ko'z va Qoshlar - Labsiz (258:300)
    if results.face_landmarks:
        flm = results.face_landmarks.landmark
        eyebrow = np.array([[norm_x(flm[idx].x), norm_y(flm[idx].y), norm_z(flm[idx].z)] 
                            for idx in FACE_EYE_BROW_INDICES], dtype=np.float32).flatten()
    else:
        eyebrow = np.full(len(FACE_EYE_BROW_INDICES) * 3, np.nan, dtype=np.float32)

    return np.concatenate([pose, lh, rh, eyebrow])

def interpolate_missing_frames(seq_matrix):
    """Harakat tezligidan uzilib qolgan (NaN) kadrlarni chiziqli interpolyatsiya orqali tiklaydi."""
    if seq_matrix.ndim != 2 or len(seq_matrix) == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)

    num_frames, num_features = seq_matrix.shape
    x = np.arange(num_frames)
    
    for col in range(num_features):
        y = seq_matrix[:, col]
        nans = np.isnan(y)
        if np.all(nans):
            seq_matrix[:, col] = 0.0
        elif np.any(nans):
            valid_x = x[~nans]
            valid_y = y[~nans]
            if len(valid_x) == 1:
                seq_matrix[:, col] = valid_y[0]
            else:
                seq_matrix[nans, col] = np.interp(x[nans], valid_x, valid_y)
            
    return np.nan_to_num(seq_matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def compute_hand_motion_energy(seq_matrix):
    """Qo'l barmoqlari va bilaklarning kadrlar orasidagi harakat tezligini hisoblaydi."""
    hands_data = seq_matrix[:, 132:258]
    diff = np.diff(hands_data, axis=0, prepend=hands_data[0:1])
    velocity = np.linalg.norm(diff, axis=1)

    kernel_size = 5
    if len(velocity) >= kernel_size:
        kernel = np.ones(kernel_size) / kernel_size
        velocity = np.convolve(velocity, kernel, mode="same")
    return velocity

def trim_idle_edges(segment, min_frames=12):
    """Segment boshi va oxiridagi qo'l qimirlamay turgan bo'sh kadrlarni qirqadi."""
    if len(segment) <= min_frames:
        return segment

    energy = compute_hand_motion_energy(segment)
    max_e = np.max(energy)
    if max_e < 1e-4:
        return segment

    active_indices = np.where(energy > (max_e * 0.08))[0]
    if len(active_indices) < 5:
        return segment

    start_idx = max(0, int(active_indices[0]) - 3)
    end_idx = min(len(segment), int(active_indices[-1]) + 4)

    if (end_idx - start_idx) < min_frames:
        return segment
    return segment[start_idx:end_idx]

def extract_first_part_only(seq_matrix, total_video_frames):
    """
    Videodagi 1-ishora tugab, pauza boshlangan joyni topadi va
    faqat 1-qismni (pauzagacha bo'lgan toza harakatni) qaytaradi.
    """
    n_read = len(seq_matrix)
    if n_read < 16:
        return seq_matrix

    velocity = compute_hand_motion_energy(seq_matrix)

    lw_y = seq_matrix[:, 15 * 4 + 1]
    rw_y = seq_matrix[:, 16 * 4 + 1]
    hands_height_up = -(lw_y + rw_y) / 2.0

    vel_norm = (velocity - np.min(velocity)) / (np.ptp(velocity) + 1e-6)
    height_norm = (hands_height_up - np.min(hands_height_up)) / (np.ptp(hands_height_up) + 1e-6)

    # Pauza balli: past tezlik + pastga tushgan qo'llar
    pause_score = 0.7 * vel_norm + 0.3 * height_norm

    # Asl video uzunligining 33% va 65% oralig'idan pauzani qidiramiz
    search_start = int(total_video_frames * 0.33)
    search_end = min(n_read - 1, int(total_video_frames * 0.65))

    if search_end <= search_start + 2:
        split_idx = int(total_video_frames * 0.5)
    else:
        split_idx = search_start + int(np.argmin(pause_score[search_start:search_end]))

    first_part = seq_matrix[:split_idx]
    return trim_idle_edges(first_part)

def safe_save_npy(file_path, array):
    """Unicode yo'llarda xatosiz saqlash uchun binary stream orqali yozadi."""
    with open(file_path, "wb") as f:
        np.save(f, array)

def safe_load_check(file_path):
    """Fayl mavjudligi va yangi 300 o'lchamda ekanligini tekshiradi."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) < 128:
        return False
    try:
        with open(file_path, "rb") as f:
            arr = np.load(f)
        return arr.ndim == 2 and arr.shape[1] == FEATURE_DIM and len(arr) > 0
    except Exception:
        return False

def process_single_video(video_path, temp_video_path):
    for attempt in range(3):
        try:
            shutil.copy2(video_path, temp_video_path)
            break
        except PermissionError:
            time.sleep(0.2)

    cap = cv2.VideoCapture(temp_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # VAQTNI TEJASH: Videoning faqat dastlabki 68% kadrini o'qiymiz (pauza shu oraliqda bo'ladi),
    # qolgan 32% ruscha qismini MediaPipe'dan o'tkazib vaqt yo'qotmaymiz!
    max_frames_to_read = int(total_frames * 0.68) if total_frames > 30 else 9999

    frames_data = []
    frame_idx = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:
        while cap.isOpened() and frame_idx < max_frames_to_read:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            keypoints = extract_and_normalize_keypoints(results)
            frames_data.append(keypoints)
            frame_idx += 1

    cap.release()
    if len(frames_data) == 0:
        return None
        
    raw_matrix = np.array(frames_data, dtype=np.float32)
    clean_matrix = interpolate_missing_frames(raw_matrix)
    effective_total = total_frames if total_frames > len(clean_matrix) else len(clean_matrix) * 2
    return extract_first_part_only(clean_matrix, effective_total)

def main():
    prevent_windows_sleep(True)
    start_time = time.time()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    temp_video_path = os.path.join(tempfile.gettempdir(), f"mp_worker_{os.getpid()}.mp4")

    video_tasks = []
    labels_dict = {}
    label_id = 0

    # BARCHA KATEGORIYALAR
    categories = sorted(os.listdir(VIDEOS_DIR))

    for category in categories:
        cat_path = os.path.join(VIDEOS_DIR, category)
        if not os.path.isdir(cat_path):
            continue

        files = sorted([f for f in os.listdir(cat_path) if f.lower().endswith(".mp4")])
        for file in files:
            raw_word = os.path.splitext(file)[0]
            word_name = clean_word_name(raw_word)
            unique_key = f"{category}/{word_name}"
            
            labels_dict[unique_key] = {
                "id": label_id,
                "word": word_name,
                "category": category,
                "file": file,
                "npy_file": f"{word_name}.npy",
                "feature_dim": FEATURE_DIM
            }
            video_tasks.append((category, word_name, os.path.join(cat_path, file), label_id))
            label_id += 1

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(labels_dict, f, ensure_ascii=False, indent=4)

    print("=" * 65)
    print(f"Jami topilgan kategoriyalar : {len(categories)} ta")
    print(f"Jami topilgan videolar      : {len(video_tasks)} ta")
    print(f"Rejim                       : Faqat 1-qism (pauzagacha) | Labsiz (300 dim)")
    print(f"Saqlash manzili             : {OUTPUT_DIR}")
    print("=" * 65)

    processed_count = 0
    skipped_count = 0
    error_count = 0

    try:
        for idx, (category, word_name, video_path, lbl_id) in enumerate(tqdm(video_tasks, desc="Skelet ajratilmoqda")):
            save_cat_dir = os.path.join(OUTPUT_DIR, category)
            os.makedirs(save_cat_dir, exist_ok=True)
            
            npy_save_path = os.path.join(save_cat_dir, f"{word_name}.npy")

            # Agar avvalgi 390 o'lchamli yoki _1/_2 fayllar qolgan bo'lsa tozalab, 300 o'lchamda yangilaydi
            for old_suffix in ["_1.npy", "_2.npy"]:
                old_p = os.path.join(save_cat_dir, f"{word_name}{old_suffix}")
                if os.path.exists(old_p):
                    try:
                        os.remove(old_p)
                    except OSError:
                        pass

            if safe_load_check(npy_save_path):
                skipped_count += 1
                continue

            try:
                first_part_matrix = process_single_video(video_path, temp_video_path)
                if first_part_matrix is not None and len(first_part_matrix) > 0:
                    safe_save_npy(npy_save_path, first_part_matrix)
                    processed_count += 1
                else:
                    error_count += 1
                    with open(ERROR_LOG_FILE, "a", encoding="utf-8") as err_f:
                        err_f.write(f"[BO'SH VIDEO] {video_path}\n")
            except Exception as e:
                error_count += 1
                with open(ERROR_LOG_FILE, "a", encoding="utf-8") as err_f:
                    err_f.write(f"[XATO] {video_path} -> {str(e)}\n")

            if (idx + 1) % 40 == 0:
                gc.collect()

    finally:
        prevent_windows_sleep(False)
        if os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass

    elapsed_min = (time.time() - start_time) / 60.0
    print("\n" + "=" * 65)
    print(f"JARAYON TO'LIQ YAKUNLANDI! (Sarflangan vaqt: {elapsed_min:.1f} daqiqa)")
    print(f"Yangi qayta ishlandi : {processed_count} ta video")
    print(f"Tayyor tashlab o'tildi: {skipped_count} ta video")
    print(f"Xatolar soni         : {error_count} ta")
    print("=" * 65)

if __name__ == "__main__":
    main()