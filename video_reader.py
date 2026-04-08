import cv2 as cv
import easyocr
import re

video_path = './data/plate2.mp4'

# OCR init 1 lần
reader = easyocr.Reader(['en'], gpu=False)

def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

def preprocess_plate(plate_img):
    gray = cv.cvtColor(plate_img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary

cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Không mở được video!")
    exit()

frame_count = 0
last_text = ""
best_box = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # ========================
    # 🔥 Resize giảm tải
    # ========================
    scale = 0.6
    img = cv.resize(frame, None, fx=scale, fy=scale)

    display = img.copy()

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)
    edges = cv.Canny(binary, 50, 150)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    img_size = img.shape[0] * img.shape[1]

    # ========================
    # 🔥 CHỈ LẤY BOX TỐT NHẤT
    # ========================
    max_area = 0
    best_box = None

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)

        ratio = w / h
        area_ratio = (w * h) / img_size

        if (2 < ratio < 6) and (0.01 < area_ratio < 0.2):
            if w * h > max_area:
                max_area = w * h
                best_box = (x, y, w, h)

    plate_text = last_text

    # ========================
    # 🔥 OCR ít lại (mỗi 5 frame)
    # ========================
    if best_box and frame_count % 5 == 0:
        x, y, w, h = best_box

        plate_img = crop_plate(img, x, y, w, h)
        plate_ready = preprocess_plate(plate_img)

        result = reader.readtext(
            plate_ready,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
            detail=1
        )

        texts = []
        for (_, text, conf) in result:
            if conf > 0.4:
                texts.append(text)

        if texts:
            plate_text = "".join(texts)
            plate_text = plate_text.upper()
            plate_text = re.sub(r'[^A-Z0-9]', '', plate_text)

            last_text = plate_text  # cache lại

    # ========================
    # VẼ
    # ========================
    if best_box:
        x, y, w, h = best_box

        cv.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

        if plate_text != "":
            cv.putText(
                display,
                plate_text,
                (x, y - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv.imshow("FAST Plate Detection", display)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()