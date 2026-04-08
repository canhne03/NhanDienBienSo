import cv2
import numpy as np
import easyocr
import re

# ========================
# 1. Đọc ảnh
# ========================
img = cv2.imread("data/biensovuong.jpg")

if img is None:
    print("❌ Không đọc được ảnh!")
    exit()

orig = img.copy()

# ========================
# 2. Tiền xử lý
# ========================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

thresh = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    11, 2
)

edges = cv2.Canny(thresh, 100, 200)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

# ========================
# 3. Contours
# ========================
contours, _ = cv2.findContours(
    morph,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

best_plate = None
max_area = 0

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    ratio = w / float(h)
    area = w * h

    if area > 2000 and 1 < ratio < 6:
        if area > max_area:
            max_area = area
            best_plate = (x, y, w, h)

# ========================
# 4. OCR + TIGHT BBOX (Ôm khít nội dung)
# ========================
reader = easyocr.Reader(['en'], gpu=False)
plate_text = ""

if best_plate is not None:
    px, py, pw, ph = best_plate
    plate_roi = gray[py:py+ph, px:px+pw]

    # Tiền xử lý cho OCR
    roi_resize = cv2.resize(plate_roi, None, fx=2, fy=2)
    _, roi_bin = cv2.threshold(roi_resize, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Đọc OCR với bộ lọc ký tự
    char_list = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    result = reader.readtext(roi_bin, allowlist=char_list)

    if result:
        # Tập hợp tất cả tọa độ của các khối chữ đọc được
        all_coords = []
        texts = []
        for (bbox, text, prob) in result:
            if prob > 0.3:
                all_coords.extend(bbox)
                texts.append(text)
        
        if all_coords:
            # Tìm hộp bao phủ tất cả các khối chữ (Tight BBox)
            all_coords = np.array(all_coords)
            
            # Tọa độ cực trị trong ảnh đã resize (2x)
            xmin_bin = np.min(all_coords[:, 0])
            ymin_bin = np.min(all_coords[:, 1])
            xmax_bin = np.max(all_coords[:, 0])
            ymax_bin = np.max(all_coords[:, 1])
            
            # Chuyển về hệ tọa độ ảnh gốc
            # (Tọa độ trong ROI = Tọa độ trong bin / 2)
            # (Tọa độ trong Ảnh gốc = Tọa độ trong ROI + Tọa độ gốc ROI)
            final_x = int(px + xmin_bin / 2)
            final_y = int(py + ymin_bin / 2)
            final_w = int((xmax_bin - xmin_bin) / 2)
            final_h = int((ymax_bin - ymin_bin) / 2)

            plate_text = "".join(texts).upper()
            plate_text = re.sub(r'[^A-Z0-9]', '', plate_text)

            # Vẽ khung ÔM KHÍT nội dung
            cv2.rectangle(orig, (final_x, final_y), (final_x + final_w, final_y + final_h), (0, 255, 0), 2)

            cv2.putText(
                orig,
                plate_text,
                (final_x, final_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

# ========================
# 5. Hiển thị
# ========================
print("Biển số:", plate_text)

# Sử dụng matplotlib để hiển thị vì cv2.imshow có thể không chạy được trên môi trường server
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
plt.title(f"Biển số: {plate_text}")
plt.axis('off')
plt.show()