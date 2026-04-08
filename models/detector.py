import torch

class DualModalDetector:
    def __init__(self, config):
        """此處以偽代碼表示模型載入，實務上可替換為 ultralytics 的 YOLO 載入"""
        print(f"[Detector] 載入 RGB 模型: {config['rgb_weight']}")
        print(f"[Detector] 載入 Thermal 模型: {config['thermal_weight']}")
        self.conf_thresh = config['conf_thresh']
        self.device = config['device']
        # self.model_rgb = YOLO(config['rgb_weight']).to(self.device)
        # self.model_thr = YOLO(config['thermal_weight']).to(self.device)

    def predict(self, rgb_img, thermal_img):
        """
        執行推論並回傳格式化結果。
        實務上應呼叫模型：results_rgb = self.model_rgb(rgb_img)
        """
        # 模擬預測結果格式：[{'bbox': [x1, y1, x2, y2], 'confidence': 0.85, 'class': 0}]
        rgb_preds = [] 
        thermal_preds = [] 
        return rgb_preds, thermal_preds