import os
import cv2
import numpy as np
import csv
import random
import shutil
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# =============================================
# THIẾT LẬP CÁC THAM SỐ
# =============================================
DATA_DIR = r"C:\code.python\big_hand_gesture"

CLASS_0_NAME = "A"
CLASS_1_NAME = "Five"

train_dir = os.path.join(DATA_DIR, "train")
test_dir  = os.path.join(DATA_DIR, "test")

train_class_0_dir = os.path.join(train_dir, "class_0")
train_class_1_dir = os.path.join(train_dir, "class_1")
test_class_0_dir  = os.path.join(test_dir,  "class_0")
test_class_1_dir  = os.path.join(test_dir,  "class_1")

CSV_OUTPUT = r"C:\code.python\big_hand_gesture\ket_qua_thi_nghiem.csv"

# =============================================
# BƯỚC 1: CHIA NGẪU NHIÊN ẢNH VÀO CLASS_0 VÀ CLASS_1
# =============================================
def distribute_images_to_classes(source_dir, class_0_dir, class_1_dir, random_seed=42):
    os.makedirs(class_0_dir, exist_ok=True)
    os.makedirs(class_1_dir, exist_ok=True)

    class_0_imgs = [f for f in os.listdir(source_dir)
                    if f.split("-")[0] == CLASS_0_NAME and
                    f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png'))]
    class_1_imgs = [f for f in os.listdir(source_dir)
                    if f.split("-")[0] == CLASS_1_NAME and
                    f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png'))]

    min_count = min(len(class_0_imgs), len(class_1_imgs))

    random.seed(random_seed)
    random.shuffle(class_0_imgs)
    random.shuffle(class_1_imgs)

    class_0_imgs = class_0_imgs[:min_count]
    class_1_imgs = class_1_imgs[:min_count]

    for img_name in class_0_imgs:
        shutil.copy2(os.path.join(source_dir, img_name),
                     os.path.join(class_0_dir, img_name))

    for img_name in class_1_imgs:
        shutil.copy2(os.path.join(source_dir, img_name),
                     os.path.join(class_1_dir, img_name))

    print(f"  → class_0 ({CLASS_0_NAME}): {len(class_0_imgs)} ảnh")
    print(f"  → class_1 ({CLASS_1_NAME}): {len(class_1_imgs)} ảnh")
    return len(class_0_imgs), len(class_1_imgs)

print("=" * 60)
print("BƯỚC 1: Phân phối ảnh vào class_0 và class_1")
print("=" * 60)
print(f"\nPhân loại: class_0='{CLASS_0_NAME}' (nắm), class_1='{CLASS_1_NAME}' (5 ngón)")

print(f"\n[TRAIN] Chia ảnh từ: {train_dir}")
n_train_0, n_train_1 = distribute_images_to_classes(
    train_dir, train_class_0_dir, train_class_1_dir, random_seed=42)

print(f"\n[TEST] Chia ảnh từ: {test_dir}")
n_test_0, n_test_1 = distribute_images_to_classes(
    test_dir, test_class_0_dir, test_class_1_dir, random_seed=42)

# =============================================
# HÀM TIỀN XỬ LÝ ẢNH
# =============================================
def preprocess_image(img_path, img_size):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (img_size, img_size))
    img = img / 255.0
    img = img.flatten()
    return img

# =============================================
# HÀM ĐỌC DỮ LIỆU TỪ CLASS_0 VÀ CLASS_1
# =============================================
def load_data_from_classes(class_0_dir, class_1_dir, img_size):
    images, labels = [], []

    for img_name in os.listdir(class_0_dir):
        img_path = os.path.join(class_0_dir, img_name)
        img = preprocess_image(img_path, img_size)
        if img is not None:
            images.append(img)
            labels.append(0)

    for img_name in os.listdir(class_1_dir):
        img_path = os.path.join(class_1_dir, img_name)
        img = preprocess_image(img_path, img_size)
        if img is not None:
            images.append(img)
            labels.append(1)

    return np.array(images), np.array(labels)

# =============================================
# BƯỚC 2: THỬ NGHIỆM VỚI NHIỀU BỘ THAM SỐ
# =============================================
from sklearn.decomposition import PCA

EXPERIMENTS = [
    (32,  1e-9,  False, None,  "IMG=32, var=1e-9, no PCA"),
    (32,  1e-6,  False, None,  "IMG=32, var=1e-6, no PCA"),
    (32,  1e-3,  False, None,  "IMG=32, var=1e-3, no PCA"),
    (64,  1e-9,  False, None,  "IMG=64, var=1e-9, no PCA"),
    (64,  1e-6,  False, None,  "IMG=64, var=1e-6, no PCA"),
    (64,  1e-3,  False, None,  "IMG=64, var=1e-3, no PCA"),
    (128, 1e-9,  False, None,  "IMG=128, var=1e-9, no PCA"),
    (128, 1e-6,  False, None,  "IMG=128, var=1e-6, no PCA"),
    (128, 1e-3,  False, None,  "IMG=128, var=1e-3, no PCA"),
    (64,  1e-9,  True,  50,    "IMG=64, var=1e-9, PCA=50"),
    (64,  1e-9,  True,  100,   "IMG=64, var=1e-9, PCA=100"),
    (64,  1e-6,  True,  50,    "IMG=64, var=1e-6, PCA=50"),
    (128, 1e-9,  True,  50,    "IMG=128, var=1e-9, PCA=50"),
    (128, 1e-9,  True,  100,   "IMG=128, var=1e-9, PCA=100"),
    (128, 1e-6,  True,  100,   "IMG=128, var=1e-6, PCA=100"),
]

print("\n" + "=" * 60)
print("BƯỚC 2: Thử nghiệm với nhiều bộ tham số")
print("=" * 60)

results = []

for idx, (img_size, var_smoothing, use_pca, n_components, mo_ta) in enumerate(EXPERIMENTS):
    print(f"\n[{idx+1}/{len(EXPERIMENTS)}] {mo_ta}")

    X_train, y_train = load_data_from_classes(
        train_class_0_dir, train_class_1_dir, img_size)
    X_test, y_test = load_data_from_classes(
        test_class_0_dir, test_class_1_dir, img_size)

    pca_info = "Không"
    if use_pca and n_components is not None:
        max_components = min(n_components, X_train.shape[0], X_train.shape[1])
        pca = PCA(n_components=max_components)
        X_train = pca.fit_transform(X_train)
        X_test  = pca.transform(X_test)
        pca_info = f"{max_components} chiều"

    nb_model = GaussianNB(var_smoothing=var_smoothing)
    nb_model.fit(X_train, y_train)

    y_pred = nb_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=[CLASS_0_NAME, CLASS_1_NAME],
                                   output_dict=True)

    precision_0 = report[CLASS_0_NAME]['precision']
    recall_0    = report[CLASS_0_NAME]['recall']
    f1_0        = report[CLASS_0_NAME]['f1-score']
    precision_1 = report[CLASS_1_NAME]['precision']
    recall_1    = report[CLASS_1_NAME]['recall']
    f1_1        = report[CLASS_1_NAME]['f1-score']

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Train: {X_train.shape[0]} ảnh | Test: {X_test.shape[0]} ảnh")
    if use_pca:
        print(f"  PCA: {pca_info}")

    results.append({
        "STT"           : idx + 1,
        "Mo_ta"         : mo_ta,
        "IMG_SIZE"      : img_size,
        "var_smoothing" : var_smoothing,
        "PCA"           : pca_info,
        "So_train"      : X_train.shape[0],
        "So_test"       : X_test.shape[0],
        "Accuracy"      : round(acc, 4),
        "Accuracy_%"    : round(acc * 100, 2),
        f"Precision_{CLASS_0_NAME}" : round(precision_0, 4),
        f"Recall_{CLASS_0_NAME}"    : round(recall_0, 4),
        f"F1_{CLASS_0_NAME}"        : round(f1_0, 4),
        f"Precision_{CLASS_1_NAME}" : round(precision_1, 4),
        f"Recall_{CLASS_1_NAME}"    : round(recall_1, 4),
        f"F1_{CLASS_1_NAME}"        : round(f1_1, 4),
        "TP" : int(tp),
        "TN" : int(tn),
        "FP" : int(fp),
        "FN" : int(fn),
    })

# =============================================
# BƯỚC 3: LƯU KẾT QUẢ VÀO FILE CSV
# =============================================
print("\n" + "=" * 60)
print("BƯỚC 3: Lưu kết quả vào CSV")
print("=" * 60)

fieldnames = list(results[0].keys())
with open(CSV_OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"✓ Đã lưu kết quả vào: {CSV_OUTPUT}")

# =============================================
# BƯỚC 4: IN BẢNG TỔNG KẾT VÀ TÌM THAM SỐ TỐT NHẤT
# =============================================
print("\n" + "=" * 60)
print("BẢNG TỔNG KẾT KẾT QUẢ")
print("=" * 60)
print(f"{'STT':<4} {'Mô tả':<40} {'Accuracy':>10} {'Accuracy%':>10}")
print("-" * 68)
for r in results:
    print(f"{r['STT']:<4} {r['Mo_ta']:<40} {r['Accuracy']:>10.4f} {r['Accuracy_%']:>9.2f}%")

best = max(results, key=lambda x: x["Accuracy"])
print("\n" + "=" * 60)
print(f"🏆 THAM SỐ TỐT NHẤT:")
print(f"   {best['Mo_ta']}")
print(f"   Accuracy: {best['Accuracy']} ({best['Accuracy_%']}%)")
print("=" * 60)

# =============================================
# BƯỚC 5: HIỂN THỊ DỰ ĐOÁN VỚI BỘ THAM SỐ TỐT NHẤT
# =============================================
best_exp = EXPERIMENTS[best["STT"] - 1]
best_img_size, best_var, best_use_pca, best_n_comp, _ = best_exp

X_train_best, y_train_best = load_data_from_classes(
    train_class_0_dir, train_class_1_dir, best_img_size)
X_test_best, y_test_best = load_data_from_classes(
    test_class_0_dir, test_class_1_dir, best_img_size)

if best_use_pca and best_n_comp is not None:
    max_comp = min(best_n_comp, X_train_best.shape[0], X_train_best.shape[1])
    pca_best = PCA(n_components=max_comp)
    X_train_vis = pca_best.fit_transform(X_train_best)
    X_test_vis  = pca_best.transform(X_test_best)
else:
    X_train_vis = X_train_best
    X_test_vis  = X_test_best

nb_best = GaussianNB(var_smoothing=best_var)
nb_best.fit(X_train_vis, y_train_best)
y_pred_best = nb_best.predict(X_test_vis)

# =============================================
# HÀM HIỂN THỊ ẢNH DỰ ĐOÁN - ĐỊNH DẠNG GIỐNG ẢNH MẪU
# =============================================
def display_sample_predictions(X_test_raw, y_test, y_pred, img_size, num_samples=24):
    
    cols = 6
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
    axes = axes.flatten()

    for i in range(len(axes)):
        ax = axes[i]
        if i < min(num_samples, len(X_test_raw)):
            img = X_test_raw[i].reshape(img_size, img_size)
            ax.imshow(img, cmap='gray', aspect='auto')

            true_label = str(y_test[i])   # hiển thị số: "0" hoặc "1"
            pred_label = str(y_pred[i])   # hiển thị số: "0" hoặc "1"

            # Tiêu đề: Thực tế trên, Dự đoán dưới, không màu
            ax.set_title(
                f"Thực tế: {true_label}\nDự đoán: {pred_label}",
                fontsize=9,
                pad=4,
                loc='center'
            )
        else:
            ax.set_visible(False)  # ẩn ô thừa

        ax.axis('off')

    plt.tight_layout()

    img_output = r"C:\code.python\big_hand_gesture\ket_qua_du_doan.png"
    plt.savefig(img_output, dpi=100, bbox_inches='tight')
    print(f"✓ Đã lưu hình ảnh dự đoán: {img_output}")
    plt.show()

display_sample_predictions(X_test_best, y_test_best, y_pred_best,
                           best_img_size, num_samples=24)
# =============================================
# BƯỚC 6: VẼ MA TRẬN NHẦM LẪN (BỘ THAM SỐ TỐT NHẤT)
# =============================================
cm_best = confusion_matrix(y_test_best, y_pred_best)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_best, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)

classes = [f"class_0 ({CLASS_0_NAME})", f"class_1 ({CLASS_1_NAME})"]
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(classes, fontsize=11)
ax.set_yticklabels(classes, fontsize=11)

# Ghi số vào từng ô
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_best[i, j]),
                ha='center', va='center',
                fontsize=16, fontweight='bold',
                color='white' if cm_best[i, j] > cm_best.max()/2 else 'black')

ax.set_xlabel("Dự đoán", fontsize=12)
ax.set_ylabel("Thực tế", fontsize=12)
ax.set_title(f"Ma trận nhầm lẫn\n{best['Mo_ta']}\nAccuracy: {best['Accuracy_%']}%", fontsize=12)

plt.tight_layout()

cm_output = r"C:\code.python\big_hand_gesture\ma_tran_nham_lan.png"
plt.savefig(cm_output, dpi=100, bbox_inches='tight')
print(f"✓ Đã lưu ma trận nhầm lẫn: {cm_output}")
plt.show()
