import os
import shutil
import tempfile
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFont, ImageDraw, Image
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import drawing_styles as mp_drawing_styles

# Yo'llar
BASE_DIR = r"D:\imoishora"
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pth")
VIDEOS_DIR = os.path.join(BASE_DIR, "imo_ishora_videos")

FACE_EYE_BROW_INDICES = [
    33, 133, 159, 145,
    362, 263, 386, 374,
    70, 105, 107,
    300, 334, 336
]

# ==========================================
# 1. NEYRON TARMOQ ARXITEKTURASI
# ==========================================
class SignConvBiGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, 384, kernel_size=3, padding=1),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(384, 384, kernel_size=3, padding=1),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.15)
        )
        self.gru = nn.GRU(
            input_size=384,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.input_norm(x)
        x_conv = self.conv_block(x.transpose(1, 2))
        gru_out, _ = self.gru(x_conv.transpose(1, 2))
        attn_weights = torch.softmax(self.attention(gru_out), dim=1)
        attn_pool = torch.sum(attn_weights * gru_out, dim=1)
        max_pool, _ = torch.max(gru_out, dim=1)
        features = torch.cat([attn_pool, max_pool], dim=1)
        return self.classifier(features)

# ==========================================
# 2. SKELET AJRATISH VA TAYYORLASH FUNKSIYALARI
# ==========================================
def extract_and_normalize_keypoints(results):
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

    if results.pose_landmarks:
        pose = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z), res.visibility] 
                         for res in results.pose_landmarks.landmark], dtype=np.float32).flatten()
    else:
        pose = np.full(33 * 4, np.nan, dtype=np.float32)

    if results.left_hand_landmarks:
        lh = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z)] 
                       for res in results.left_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        lh = np.full(21 * 3, np.nan, dtype=np.float32)

    if results.right_hand_landmarks:
        rh = np.array([[norm_x(res.x), norm_y(res.y), norm_z(res.z)] 
                       for res in results.right_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        rh = np.full(21 * 3, np.nan, dtype=np.float32)

    if results.face_landmarks:
        flm = results.face_landmarks.landmark
        eyebrow = np.array([[norm_x(flm[idx].x), norm_y(flm[idx].y), norm_z(flm[idx].z)] 
                            for idx in FACE_EYE_BROW_INDICES], dtype=np.float32).flatten()
    else:
        eyebrow = np.full(len(FACE_EYE_BROW_INDICES) * 3, np.nan, dtype=np.float32)

    return np.concatenate([pose, lh, rh, eyebrow])

def interpolate_missing_frames(seq_matrix):
    if seq_matrix.ndim != 2 or len(seq_matrix) == 0:
        return np.empty((0, 300), dtype=np.float32)
    num_frames, num_features = seq_matrix.shape
    x = np.arange(num_frames)
    for col in range(num_features):
        y = seq_matrix[:, col]
        nans = np.isnan(y)
        if np.all(nans):
            seq_matrix[:, col] = 0.0
        elif np.any(nans):
            valid_x, valid_y = x[~nans], y[~nans]
            seq_matrix[nans, col] = valid_y[0] if len(valid_x) == 1 else np.interp(x[nans], valid_x, valid_y)
    return np.nan_to_num(seq_matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def prepare_tensor_for_model(raw_seq, seq_length, device):
    """(N, 300) matritsani 60 kadrga keltirib, 300 ta tezlik (velocity) ustunini qo'shadi -> (1, 60, 600)"""
    clean_seq = interpolate_missing_frames(raw_seq.copy())
    t = torch.tensor(clean_seq, dtype=torch.float32).T.unsqueeze(0)
    resized = F.interpolate(t, size=seq_length, mode="linear", align_corners=True)
    seq_60 = resized.squeeze(0).T.numpy()  # (60, 300)

    velocity = np.zeros_like(seq_60)
    velocity[1:] = seq_60[1:] - seq_60[:-1]
    combined = np.concatenate([seq_60, velocity * 3.0], axis=1)  # (60, 600)
    return torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(device)

def predict_top_k(model, classes_info, raw_seq, seq_length, device, k=3):
    if len(raw_seq) < 5:
        return []
    tensor_in = prepare_tensor_for_model(raw_seq, seq_length, device)
    with torch.no_grad():
        logits = model(tensor_in)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        top_probs, top_indices = torch.topk(probs, k=min(k, len(probs)))

    results = []
    for p, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
        # JSON yoki dict kaliti int yoki str bo'lishi mumkin
        info = classes_info.get(int(idx)) or classes_info.get(str(idx))
        word = info["word"] if info else f"ID_{idx}"
        results.append((word, float(p) * 100.0))
    return results

def draw_uzbek_text(frame, text, pos, font_size=26, color=(0, 255, 0)):
    """O'zbekcha O', G', Sh, Ch harflarini ekranda chiroyli chiqarish uchun"""
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ==========================================
# 3. REJIMLAR: VIDEO TEST VA LIVE WEBCAM
# ==========================================
def test_on_video_file(video_path, model, classes_info, seq_length, device, use_second_half=False):
    if not os.path.exists(video_path):
        print(f"Fayl topilmadi: {video_path}")
        return

    temp_video = os.path.join(tempfile.gettempdir(), "temp_test_vid.mp4")
    shutil.copy2(video_path, temp_video)
    cap = cv2.VideoCapture(temp_video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Agar use_second_half=True bo'lsa, model HECH QACHON KO'RMAGAN 2-qismni (ruscha qismidagi ishorani) oladi!
    start_f = int(total_frames * 0.50) if use_second_half else 0
    end_f = total_frames if use_second_half else int(total_frames * 0.55)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames_keypoints = []
    frames_bgr = []

    with mp_holistic.Holistic(model_complexity=1, smooth_landmarks=True) as holistic:
        curr_f = start_f
        while cap.isOpened() and curr_f < end_f:
            ret, frame = cap.read()
            if not ret:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            kp = extract_and_normalize_keypoints(results)
            frames_keypoints.append(kp)

            # Chizish
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            frames_bgr.append(frame)
            curr_f += 1

    cap.release()
    raw_seq = np.array(frames_keypoints, dtype=np.float32)
    predictions = predict_top_k(model, classes_info, raw_seq, seq_length, device, k=3)

    print("\n" + "=" * 55)
    print(f"Tanlangan video : {os.path.basename(video_path)}")
    print(f"Tekshirilgan qism: {'2-qism (Model ko`rmagan!)' if use_second_half else '1-qism'}")
    print("NATIJALAR (TOP-3):")
    for rank, (w, prob) in enumerate(predictions, 1):
        print(f"  {rank}) {w:<28} -> {prob:6.2f}%")
    print("=" * 55)

    # Videoni natija bilan ekranda ko'rsatish
    for frame in frames_bgr:
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (520, 140), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)
        for i, (w, prob) in enumerate(predictions):
            clr = (0, 255, 0) if i == 0 else (200, 200, 200)
            frame = draw_uzbek_text(frame, f"{i+1}. {w}: {prob:.1f}%", (20, 18 + i * 38), font_size=26, color=clr)

        cv2.imshow("Video Test (Chiqish uchun 'q')", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()

def run_live_webcam(model, classes_info, seq_length, device):
    cap = cv2.VideoCapture(0)
    recording_buffer = []
    is_recording = False
    idle_counter = 0
    last_predictions = []
    sentence_words = []

    print("\n[VEB-KAMERA ISHGA TUSHDI]")
    print("- Ishora ko'rsatish uchun qo'lingizni ko'taring (avtomatik yozib oladi).")
    print("- Qo'lingizni tushirib 0.5 soniya to'xtasangiz, so'zni tarjima qiladi.")
    print("- 'c' tugmasi: Gapni tozalash | 'q' tugmasi: Chiqish.\n")

    with mp_holistic.Holistic(model_complexity=1, smooth_landmarks=True) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Oyna effekti (qulay bo'lishi uchun)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            kp = extract_and_normalize_keypoints(results)

            # Qo'l kadrda bormi yoki harakatdami?
            hands_visible = (results.left_hand_landmarks is not None) or (results.right_hand_landmarks is not None)

            if hands_visible:
                is_recording = True
                idle_counter = 0
                recording_buffer.append(kp)
            else:
                if is_recording:
                    idle_counter += 1
                    recording_buffer.append(kp)
                    # Qo'l tushirilgach 10 kadr (~0.35 soniya) kutib, tarjima qiladi
                    if idle_counter >= 10:
                        if len(recording_buffer) >= 14:
                            raw_seq = np.array(recording_buffer[:-8], dtype=np.float32)
                            last_predictions = predict_top_k(model, classes_info, raw_seq, seq_length, device, k=3)
                            if last_predictions and last_predictions[0][1] >= 35.0:
                                top_word = last_predictions[0][0]
                                if not sentence_words or sentence_words[-1] != top_word:
                                    sentence_words.append(top_word)
                                    if len(sentence_words) > 7:
                                        sentence_words.pop(0)
                        recording_buffer = []
                        is_recording = False
                        idle_counter = 0

            # Agar to'xtovsiz 90 kadr (~3 soniya) yozilsa, avtomatik tarjima qilish
            if len(recording_buffer) >= 90:
                raw_seq = np.array(recording_buffer, dtype=np.float32)
                last_predictions = predict_top_k(model, classes_info, raw_seq, seq_length, device, k=3)
                if last_predictions and last_predictions[0][1] >= 35.0:
                    top_word = last_predictions[0][0]
                    if not sentence_words or sentence_words[-1] != top_word:
                        sentence_words.append(top_word)
                recording_buffer = []
                is_recording = False

            # Skeletni chizish
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # UI Panel
            h, w_img, _ = frame.shape
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w_img, 135), (20, 20, 20), -1)
            cv2.rectangle(overlay, (0, h - 55), (w_img, h), (10, 10, 10), -1)
            frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

            status_text = f"YOZILMOQDA ({len(recording_buffer)} kadr)..." if is_recording else "QO'LINGIZNI KO'TARIB ISHORA QILING"
            status_clr = (0, 165, 255) if is_recording else (180, 180, 180)
            frame = draw_uzbek_text(frame, status_text, (15, 10), font_size=20, color=status_clr)

            for i, (w_pred, prob) in enumerate(last_predictions):
                clr = (0, 255, 0) if i == 0 else (200, 200, 200)
                frame = draw_uzbek_text(frame, f"{i+1}. {w_pred} ({prob:.1f}%)", (15 + i * 210, 48), font_size=22, color=clr)

            sentence_str = "Gap: " + " -> ".join(sentence_words)
            frame = draw_uzbek_text(frame, sentence_str, (15, h - 42), font_size=24, color=(255, 255, 0))

            cv2.imshow("Imo-ishora Jonli Tarjimon (Chiqish: 'q', Tozalash: 'c')", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                sentence_words.clear()
                last_predictions.clear()

    cap.release()
    cv2.destroyAllWindows()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    classes_info = checkpoint["classes"]
    seq_length = checkpoint["seq_length"]
    model_input_dim = checkpoint["model_input_dim"]
    hidden_dim = checkpoint["hidden_dim"]
    num_classes = checkpoint["num_classes"]

    model = SignConvBiGRU(model_input_dim, hidden_dim, num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"Model yuklandi! Klasslar soni: {num_classes} ta | Qurilma: {device}")
    print("\nRejimni tanlang:")
    print("  1 - Videoning 1-qismida (o'qitilgan qismida) tekshirish")
    print("  2 - Videoning 2-qismida (model KO'RMAGAN ruscha qismida) haqiqiy imtihon qilish")
    print("  3 - Veb-kamera (Live) orqali jonli imo-ishora tarjimasi")

    choice = input("\nTanlovingiz (1 / 2 / 3): ").strip()

    # Misol uchun standart video (xohlagan videongiz yo'lini kiritishingiz mumkin)
    sample_video = os.path.join(VIDEOS_DIR, "Fasllar", "Qish.mp4")

    if choice in ["1", "2"]:
        custom_path = input(f"Video yo'lini kiriting (Enter bossangiz '{sample_video}' olinadi): ").strip().strip('"')
        target_video = custom_path if custom_path else sample_video
        test_on_video_file(target_video, model, classes_info, seq_length, device, use_second_half=(choice == "2"))
    elif choice == "3":
        run_live_webcam(model, classes_info, seq_length, device)

if __name__ == "__main__":
    main()