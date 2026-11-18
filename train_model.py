import os
import re
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Yo'llar va Giperparametrlar
BASE_DIR = r"D:\imoishora"
DATASET_DIR = os.path.join(BASE_DIR, "dataset_npy")
METADATA_FILE = os.path.join(BASE_DIR, "labels_map.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SEQ_LENGTH = 60          # Standart kadrlar soni
RAW_FEATURE_DIM = 300    # Pose(132) + Chap qo'l(63) + O'ng qo'l(63) + Ko'z-Qosh(42)
MODEL_INPUT_DIM = 600    # 300 (Koordinatalar) + 300 (Harakat tezligi / Delta) = 600
VIRTUAL_MULTIPLIER = 15  # Har epochda 15 xil tezkor variatsiya
EPOCHS = 50
BATCH_SIZE = 128
LR = 0.002

def normalize_word_label(word):
    return re.sub(r"\s*\(\d+\)$", "", word).strip()

def normalize_sequence_length(seq, target_len=SEQ_LENGTH):
    """Vektorlashtirilgan tezkor interpolyatsiya"""
    t = torch.tensor(seq, dtype=torch.float32).T.unsqueeze(0)  # (1, 300, frames)
    resized = F.interpolate(t, size=target_len, mode="linear", align_corners=True)
    return resized.squeeze(0).T.numpy()  # (target_len, 300)

class FastSignDataset(Dataset):
    def __init__(self, base_sequences, base_labels, multiplier=15, is_train=True):
        self.base_sequences = base_sequences  # (N, 60, 300)
        self.base_labels = base_labels
        self.multiplier = multiplier if is_train else 1
        self.is_train = is_train
        self.num_base = len(base_sequences)

    def __len__(self):
        return self.num_base * self.multiplier

    def __getitem__(self, idx):
        base_idx = idx % self.num_base
        seq = self.base_sequences[base_idx].copy()  # (60, 300)
        label = self.base_labels[base_idx]

        if self.is_train and (idx >= self.num_base):
            # 1. Masshtab (0.90x - 1.10x)
            scale = np.random.uniform(0.90, 1.10)
            seq *= scale

            # 2. Siljish (Shift X, Y)
            shift_x = np.random.uniform(-0.03, 0.03)
            shift_y = np.random.uniform(-0.03, 0.03)
            seq[:, 0:132:4] += shift_x
            seq[:, 1:132:4] += shift_y
            seq[:, 132:300:3] += shift_x
            seq[:, 133:300:3] += shift_y

            # 3. Kichik shovqin
            seq += np.random.normal(0, 0.008, seq.shape).astype(np.float32)

        # Harakat tezligini (Velocity / Delta) hisoblash: v[t] = x[t] - x[t-1]
        velocity = np.zeros_like(seq)
        velocity[1:] = seq[1:] - seq[:-1]
        # Tezlikni kuchaytirib beramiz (model harakat yo'nalishini darhol ushlashi uchun)
        combined = np.concatenate([seq, velocity * 3.0], axis=1)  # (60, 600)

        return torch.from_numpy(combined), torch.tensor(label, dtype=torch.long)

class SignConvBiGRU(nn.Module):
    """
    1400+ klass uchun eng samarali gibrid arxitektura:
    1D-CNN (lokal harakatlarni ushlaydi) + Bi-GRU (vaqt bog'liqligi) + Global Pooling
    """
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        
        # Conv1d (Batch, Channels, SeqLen) kutadi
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
        
        # Attention + MaxPool birlashmasi (hidden*2 * 2 = hidden*4)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # x: (Batch, SeqLen=60, Features=600)
        x = self.input_norm(x)
        
        # 1D-CNN uchun o'girish: (Batch, 600, 60)
        x_conv = self.conv_block(x.transpose(1, 2))
        
        # GRU uchun qaytarish: (Batch, 60, 384)
        gru_out, _ = self.gru(x_conv.transpose(1, 2))  # (Batch, 60, hidden*2)
        
        # 1. Attention Pooling
        attn_weights = torch.softmax(self.attention(gru_out), dim=1)
        attn_pool = torch.sum(attn_weights * gru_out, dim=1)
        
        # 2. Max Pooling (eng keskin harakat nuqtalarini ushlaydi)
        max_pool, _ = torch.max(gru_out, dim=1)
        
        features = torch.cat([attn_pool, max_pool], dim=1)
        return self.classifier(features)

def main():
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        labels_map = json.load(f)

    base_sequences = []
    base_labels = []
    word_to_class_id = {}
    classes_info = {}
    skipped_files = 0

    for unique_key, info in labels_map.items():
        category = info["category"]
        raw_word = info["word"]
        npy_filename = info.get("npy_file", f"{raw_word}.npy")
        npy_path = os.path.join(DATASET_DIR, category, npy_filename)

        if not os.path.exists(npy_path):
            skipped_files += 1
            continue

        try:
            with open(npy_path, "rb") as f:
                raw_seq = np.load(f)
        except Exception:
            skipped_files += 1
            continue

        if raw_seq.ndim != 2 or len(raw_seq) < 3 or raw_seq.shape[1] != RAW_FEATURE_DIM:
            skipped_files += 1
            continue

        raw_seq = np.nan_to_num(raw_seq, nan=0.0, posinf=0.0, neginf=0.0)
        norm_seq = normalize_sequence_length(raw_seq, SEQ_LENGTH)
        clean_word = normalize_word_label(raw_word)

        if clean_word not in word_to_class_id:
            new_id = len(word_to_class_id)
            word_to_class_id[clean_word] = new_id
            classes_info[new_id] = {"word": clean_word, "categories": [category]}
        else:
            existing_id = word_to_class_id[clean_word]
            if category not in classes_info[existing_id]["categories"]:
                classes_info[existing_id]["categories"].append(category)

        base_sequences.append(norm_seq)
        base_labels.append(word_to_class_id[clean_word])

    base_sequences = np.array(base_sequences, dtype=np.float32)
    num_classes = len(word_to_class_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"Qurilma (Device)              : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU - DIQQAT!'})")
    print(f"Yuklangan videolar            : {len(base_sequences)} ta | Noyob so'zlar: {num_classes} ta")
    print(f"Har epochdagi namunalar       : {len(base_sequences) * VIRTUAL_MULTIPLIER} ta")
    print("=" * 70)

    train_dataset = FastSignDataset(base_sequences, base_labels, multiplier=VIRTUAL_MULTIPLIER, is_train=True)
    eval_dataset = FastSignDataset(base_sequences, base_labels, multiplier=1, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SignConvBiGRU(MODEL_INPUT_DIM, hidden_dim=256, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, steps_per_epoch=len(train_loader), epochs=EPOCHS
    )
    best_clean_acc = 0.0
    save_path = os.path.join(MODEL_DIR, "sign_model.pth")
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * batch_x.size(0)
            train_correct += (outputs.argmax(dim=1) == batch_y).sum().item()
            train_total += batch_x.size(0)

        train_acc = (train_correct / train_total) * 100.0

        # Toza videolarda tekshirish
        model.eval()
        eval_correct, eval_total = 0, 0
        with torch.no_grad():
            for bx, by in eval_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                eval_correct += (out.argmax(dim=1) == by).sum().item()
                eval_total += bx.size(0)
        eval_acc = (eval_correct / eval_total) * 100.0

        ep_sec = time.time() - ep_start
        curr_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch:02d}/{EPOCHS}] ({ep_sec:4.1f}s) | Loss: {train_loss/train_total:.4f} | "
              f"Train Acc: {train_acc:6.2f}% | Clean Acc: {eval_acc:6.2f}% | LR: {curr_lr:.5f}")

        if eval_acc >= best_clean_acc:
            best_clean_acc = eval_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes_info,
                "seq_length": SEQ_LENGTH,
                "raw_feature_dim": RAW_FEATURE_DIM,
                "model_input_dim": MODEL_INPUT_DIM,
                "hidden_dim": 256,
                "num_classes": num_classes
            }, save_path)

    total_min = (time.time() - start_time) / 60.0
    print("=" * 70)
    print(f"O'QITISH YAKUNLANDI! (Vaqt: {total_min:.1f} daqiqa | Eng yuqori Clean Acc: {best_clean_acc:.2f}%)")
    print(f"Model saqlandi: {save_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()