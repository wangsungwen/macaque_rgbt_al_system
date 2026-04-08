import os
import cv2
import numpy as np

def create_dummy_data(base_path="./data", num_samples=5):
    """
    建立測試用的虛擬雙模態資料 (全黑/全白影像與隨機標籤)
    """
    splits = ['train', 'val']
    modalities = ['rgb', 'thermal']
    
    for split in splits:
        rgb_dir = os.path.join(base_path, split, 'images', 'rgb')
        thr_dir = os.path.join(base_path, split, 'images', 'thermal')
        lbl_dir = os.path.join(base_path, split, 'labels')
        
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(thr_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        print(f"[*] 正在為 {split} 生成 {num_samples} 組虛擬資料...")
        
        for i in range(num_samples):
            filename = f"dummy_{i:03d}.jpg"
            
            # 1. 生成 RGB 影像 (隨機雜訊)
            rgb_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(rgb_dir, filename), rgb_img)
            
            # 2. 生成 Thermal 影像 (隨機雜訊)
            thr_img = np.random.randint(0, 255, (640, 640), dtype=np.uint8)
            cv2.imwrite(os.path.join(thr_dir, filename), thr_img)
            
            # 3. 生成 YOLO 格式標籤 (class cx cy w h)
            # 假設每一張圖都有一個位於中心、大小為 20% 的台灣獼猴 (class 0)
            with open(os.path.join(lbl_dir, f"dummy_{i:03d}.txt"), "w") as f:
                f.write("0 0.5 0.5 0.2 0.2\n")
                
    print("\n[Success] 虛擬測試資料生成完畢！")
    print("現在您可以再次執行 `python train.py` 來測試訓練迴圈是否能順利跑起來。")

if __name__ == "__main__":
    create_dummy_data()
