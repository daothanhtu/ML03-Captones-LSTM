# ============================
# THIẾT LẬP RANDOM SEED
# ============================
import random
import numpy as np
import torch

def set_seed(seed):
    """
    Cố định random seed để đảm bảo kết quả có thể tái tạo (reproducible).
    
    Args:
        seed (int): Giá trị seed để khởi tạo random number generator
        
    Tại sao cần set seed?
        - Khi train model, có nhiều thao tác random như:
          + Khởi tạo weights của neural network
          + Shuffle data trong mỗi epoch
          + Dropout layers
          + Data augmentation ngẫu nhiên
        - Cố định seed giúp mỗi lần chạy code sẽ cho kết quả giống nhau
        - Điều này rất quan trọng để:
          + Debug code dễ dàng hơn
          + So sánh các thí nghiệm một cách công bằng
          + Chia sẻ kết quả có thể tái tạo được
    """
    random.seed(seed)                           # Cố định random cho thư viện Python
    np.random.seed(seed)                        # Cố định random cho NumPy
    torch.manual_seed(seed)                     # Cố định random cho PyTorch (CPU)
    torch.cuda.manual_seed(seed)                # Cố định random cho PyTorch (1 GPU)
    torch.cuda.manual_seed_all(seed)            # Cố định random cho PyTorch (nhiều GPU)
    torch.backends.cudnn.deterministic = True   # Đảm bảo các thuật toán là deterministic
    torch.backends.cudnn.benchmark = False      # Tắt tối ưu hóa tự động (để đảm bảo reproducibility)
