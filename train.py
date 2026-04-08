import os
import torch
import torch.optim as optim
import traceback
from torch.utils.data import DataLoader
from ultralytics import YOLO
from types import SimpleNamespace

# 引入自定義的雙模態資料載入器與批次打包函數
from data.dataset import DualModalDataset, dual_modal_collate_fn
# 引入物理約束損失函數
from models.physics_loss import PhysicsGuidedLoss

# 若要計算 YOLO 原生 Task Loss，需要引入 Ultralytics 的損失函數模組
from ultralytics.utils.loss import v8DetectionLoss

class ReachableDict(dict):
    """支援 .屬性 與 ["索引"] 雙重存取的自定義字典，並確保 __dict__ 與 self 同步"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

def decode_yolo_predictions(raw_preds, img_size=640, conf_thresh=0.25):
    """
    【關鍵解碼器】
    將 YOLO 模型輸出的 Raw Tensors 轉換為 PhysicsGuidedLoss 需要的絕對像素座標。
    訓練模式下 raw_preds 可能是一個 List (包含多個尺度的 Feature Maps)。
    """
    # 如果是 List/Tuple，在訓練模式下通常第一個元素是模型的主輸出
    if isinstance(raw_preds, (list, tuple)):
        # 嘗試找出形狀為 [B, 4+C, Anchors] 的張量
        for p in raw_preds:
            if isinstance(p, torch.Tensor) and len(p.shape) == 3:
                raw_preds = p
                break
        else:
            # 若找不到合適張量，可能需要進一步解碼 (此處簡化處理)
            if isinstance(raw_preds[0], torch.Tensor):
                raw_preds = raw_preds[0]
            else:
                return torch.empty((0, 4)), torch.empty((0, 1))

    # 如果還是 dict (某些輸出格式)，提取 Tensor
    if isinstance(raw_preds, dict):
        # 尋找可能的 key
        for k in ['one2one', 'one2many', 'main']:
            if k in raw_preds:
                raw_preds = raw_preds[k]
                if isinstance(raw_preds, (list, tuple)): raw_preds = raw_preds[0]
                break
    
    if not hasattr(raw_preds, 'shape') or len(raw_preds.shape) != 3:
        return torch.empty((0, 4)), torch.empty((0, 1))
        
    batch_size, dims, num_anchors = raw_preds.shape
    
    all_boxes = []
    all_scores = []
    
    for b in range(batch_size):
        pred = raw_preds[b].transpose(0, 1)
        
        # 提取候選框與分數
        boxes_cxcywh = pred[:, :4] 
        scores = pred[:, 4:]
        
        max_scores, _ = torch.max(scores, dim=1)
        mask = max_scores > conf_thresh
        
        filtered_boxes = boxes_cxcywh[mask]
        filtered_scores = max_scores[mask].unsqueeze(1)
        
        if filtered_boxes.shape[0] > 0:
            cx, cy, w, h = filtered_boxes.unbind(1)
            scale = img_size if filtered_boxes.max() <= 1.01 else 1.0
            
            x1 = (cx - w / 2) * scale
            y1 = (cy - h / 2) * scale
            x2 = (cx + w / 2) * scale
            y2 = (cy + h / 2) * scale
            
            boxes_x1y1x2y2 = torch.stack((x1, y1, x2, y2), dim=1)
            
            all_boxes.append(boxes_x1y1x2y2)
            all_scores.append(filtered_scores)
            
    if len(all_boxes) > 0:
        final_boxes = torch.cat(all_boxes, dim=0)
        final_scores = torch.cat(all_scores, dim=0)
    else:
        final_boxes = torch.empty((0, 4), device=raw_preds.device)
        final_scores = torch.empty((0, 1), device=raw_preds.device)
        
    return final_boxes, final_scores


def train_with_physics_guidance(model, train_loader, epochs, device):
    """
    整合物理約束的 RGT 雙模態訓練迴圈
    """
    print(f"\n{'='*50}")
    print("啟動具備物理約束的 RGT 雙模態訓練...")
    print(f"{'='*50}\n")
    
    model.to(device)
    model.train()
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    physics_criterion = PhysicsGuidedLoss(geo_weight=0.5, thermal_weight=0.2)
    task_criterion = v8DetectionLoss(model) 
    
    # 解決 Ultralytics 內建損失函數屬性存取衝突 (例如 self.hyp.box)
    def ensure_hyps(obj):
        if obj is None: return
        # 定義 YOLOv8/11/12 期待的基礎 Hyperparameters
        defaults = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}
        if hasattr(obj, 'hyp'):
            if isinstance(obj.hyp, dict):
                obj.hyp = ReachableDict(obj.hyp)
            # 補齊缺失的 Gain 參數
            for k, v in defaults.items():
                if k not in obj.hyp:
                    obj.hyp[k] = v
        if hasattr(obj, 'args'):
            if isinstance(obj.args, dict):
                obj.args = ReachableDict(obj.args)
    
    ensure_hyps(task_criterion)
    
    os.makedirs('models/weights', exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_task_loss = 0.0
        total_phys_loss = 0.0
        
        for batch_idx, (rgb_imgs, thermal_imgs, targets_dict) in enumerate(train_loader):
            rgb_imgs = rgb_imgs.to(device)
            thermal_imgs = thermal_imgs.to(device)
            for k, v in targets_dict.items():
                if isinstance(v, torch.Tensor):
                    targets_dict[k] = v.to(device)
            
            targets = ReachableDict(targets_dict)
            
            optimizer.zero_grad()
            
            # 1. 前向傳播
            raw_preds = model(rgb_imgs)
            
            # 2. 計算 Task Loss
            try:
                if hasattr(model, 'criterion') and model.criterion is not None:
                    task_loss, _ = model.criterion(raw_preds, targets)
                else:
                    task_loss, _ = task_criterion(raw_preds, targets)
            except AttributeError as e:
                if 'box' in str(e) and hasattr(targets, 'bboxes'):
                    targets.box = targets.bboxes
                # 重新執行一次，並印出詳細 traceback
                try:
                    if hasattr(model, 'criterion') and model.criterion is not None:
                        task_loss, _ = model.criterion(raw_preds, targets)
                    else:
                        task_loss, _ = task_criterion(raw_preds, targets)
                except Exception as e2:
                    print(f"[Debug] Inner Loss Error: {e2}")
                    traceback.print_exc()
                    raise e2
            
            # 3. 計算 Physics Loss
            pred_boxes, pred_classes = decode_yolo_predictions(raw_preds, img_size=640, conf_thresh=0.3)
            phys_loss = physics_criterion(pred_boxes, pred_classes, thermal_imgs)
            
            # 4. 聯合優化
            # 確保損失是標量 (Scalar) 以利反向傳播
            if task_loss.dim() > 0: task_loss = task_loss.sum()
            if phys_loss.dim() > 0: phys_loss = phys_loss.mean()
            
            loss = task_loss + phys_loss
            
            if torch.isnan(loss):
                print("[Warning] Loss is NaN, skipping batch...")
                continue
                
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_task_loss += task_loss.item()
            total_phys_loss += phys_loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx} | Task: {task_loss.item():.4f} | Phys: {phys_loss.item():.4f}")
                
        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {total_loss/len(train_loader):.4f}")

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"運行裝置: {device}")

    model_path = 'yolov12n.pt' if os.path.exists('yolov12n.pt') else 'yolov8n.pt'
    print(f"正在載入基礎模型: {model_path}")
    yolo_wrapper = YOLO(model_path)
    pytorch_model = yolo_wrapper.model
    pytorch_model.train()

    try:
        train_dataset = DualModalDataset(data_root='./data', split='train', img_size=640)
        train_loader = DataLoader(
            dataset=train_dataset, 
            batch_size=8, 
            shuffle=True, 
            num_workers=0, 
            collate_fn=dual_modal_collate_fn,
            pin_memory=False
        )
        
        train_with_physics_guidance(pytorch_model, train_loader, epochs=10, device=device)
        
    except Exception as e:
        print(f"發生錯誤: {e}")
        traceback.print_exc()