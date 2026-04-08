import os
import argparse

def init_directories(base_path="./data"):
    """
    初始化 YOLO 格式的資料夾結構：
    data/
      train/images/{rgb,thermal}, labels/{rgb,thermal}
      val/images/{rgb,thermal}, labels/{rgb,thermal}
      test/images/{rgb,thermal}, labels/{rgb,thermal}
    """
    splits = ['train', 'val', 'test']
    subdirs = ['images', 'labels']
    modalities = ['rgb', 'thermal']

    print(f"[*] 正在初始化資料集目錄結構於: {os.path.abspath(base_path)}")
    
    count = 0
    for split in splits:
        for subdir in subdirs:
            for modality in modalities:
                path = os.path.join(base_path, split, subdir, modality)
                if not os.path.exists(path):
                    os.makedirs(path, exist_ok=True)
                    print(f" [+] 建立目錄: {path}")
                    count += 1
    
    print(f"[*] 初始化完成，共建立/檢查了 {count} 個子路徑。")
    print("\n[Tip] 請將標記好的影像與標籤放入對應目錄：")
    print("      - 影像 (Image): data/[split]/images/[modality]/*.jpg")
    print("      - 標籤 (Label): data/[split]/labels/[modality]/*.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macaque RGBT Dataset Manager")
    parser.add_argument('--init', action='store_true', help='初始化資料夾結構')
    args = parser.parse_args()

    if args.init:
        init_directories()
    else:
        parser.print_help()
