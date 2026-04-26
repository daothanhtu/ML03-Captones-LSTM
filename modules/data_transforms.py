from torchvision import transforms

# ============================
# DATA AUGMENTATION & TRANSFORMS
# ============================
# Gợi ý cho cảnh vòng xuyến: xe có thể đi vào/ra theo mọi góc → cần xoay + lật ngang
# + dịch chuyển/tỉ lệ nhẹ (không lật dọc: trời/đường sẽ bị đảo, thường hại mô hình giao thông).
def get_data_transforms():
    # Định nghĩa transforms cho train và val/test
    data_transform = {
        # Train transforms: Có augmentation để tăng tính đa dạng
        'train': transforms.Compose([
            transforms.Resize(size=(256, 256)),      # Hơi lớn hơn 180 để sau khi xoay ít viền đen
            transforms.RandomAffine(
                degrees=(-45, 45),                   # Góc tiếp cận đa dạng (mọi hướng trong vòng)
                translate=(0.06, 0.06),              # Vị trí xe lệch nhẹ trong khung
                scale=(0.92, 1.08),                  # Xe gần/xa camera hơn một chút
                fill=0,
            ),
            transforms.CenterCrop(size=180),         # Giữ kích thước huấn luyện như cũ
            transforms.RandomHorizontalFlip(p=0.5),  # Đối xứng trái/phải làn / hướng trong roundabout
            transforms.ColorJitter(
                brightness=0.15,                     # Ánh sáng thời điểm khác nhau
                contrast=0.15,
                saturation=0.15,
            ),
            transforms.RandomApply(                  # Làm mờ nhẹ, không áp dụng mọi ảnh
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                p=0.25,
            ),
        ]),
        
        # Val/Test transforms: Không có augmentation
        'val': transforms.Compose([
            transforms.Resize(size=(224, 224)),      # Chỉ resize
        ])
    }
    return data_transform
