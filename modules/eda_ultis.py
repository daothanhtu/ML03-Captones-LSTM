import os
import cv2

def read_yolo(txt_path):
    """Đọc file nhãn YOLO, trả về list (cls, xc, yc, bw, bh)."""
    if not os.path.isfile(txt_path):
        return []
    du_lieu_nhan = []
    with open(txt_path, encoding="utf-8") as f:
        lines = f.readlines()
        for dong in lines:
            dong = dong.strip()
            if dong == "":
                continue
            cac_phan = dong.split()
            if len(cac_phan) >= 5:
                cls = int(float(cac_phan[0]))
                xc = float(cac_phan[1])
                yc = float(cac_phan[2])
                bw = float(cac_phan[3])
                bh = float(cac_phan[4])
                du_lieu_nhan.append((cls, xc, yc, bw, bh))
    return du_lieu_nhan

# Tài liệu tham khảo: https://docs.opencv.org/4.x/dc/da5/tutorial_py_drawing_functions.html
def draw_bbox_on_image(img_bgr, nhan_list, class_names):
    """Vẽ bbox lên ảnh OpenCV (BGR)."""
    h, w = img_bgr.shape[:2]
    for cls, xc, yc, bw, bh in nhan_list:
        cx = xc * w
        cy = yc * h
        half_w = (bw * w) / 2
        half_h = (bh * h) / 2
        x1 = int(cx - half_w)
        y1 = int(cy - half_h)
        x2 = int(cx + half_w)
        y2 = int(cy + half_h)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        ten = class_names[cls] if cls < len(class_names) else str(cls)
        cv2.putText(img_bgr, ten, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return img_bgr
