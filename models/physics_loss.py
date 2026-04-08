import torch
import torch.nn as nn
import torchvision.ops as ops

class AutoThermalCalibrator(nn.Module):
    def __init__(self, eps=1e-6):
        super(AutoThermalCalibrator, self).__init__()
        self.eps = eps

    def forward(self, thermal_tensor):
        """動態判斷熱像儀張量格式並標準化至 [0, 1]"""
        # 為了不影響梯度流，極值的提取我們使用 .detach()
        max_val = thermal_tensor.max().detach()
        min_val = thermal_tensor.min().detach()

        if max_val <= 1.0:
            return thermal_tensor
        elif max_val <= 255.0:
            return thermal_tensor / 255.0
        else:
            scale = max_val - min_val + self.eps
            return (thermal_tensor - min_val) / scale

class PhysicsGuidedLoss(nn.Module):
    def __init__(self, geo_weight=0.5, thermal_weight=0.1, variance_threshold=0.05):
        super(PhysicsGuidedLoss, self).__init__()
        self.geo_weight = geo_weight
        self.thermal_weight = thermal_weight
        self.variance_threshold = variance_threshold
        self.calibrator = AutoThermalCalibrator()
        
    def forward(self, pred_boxes, pred_classes, thermal_tensor):
        """
        pred_boxes: [N, 4] 格式 (x_min, y_min, x_max, y_max)
        pred_classes: [N, 1] 模型預測的類別機率
        thermal_tensor: [Batch, C, H, W] 原始熱像儀張量
        """
        # 若畫面中沒有任何預測框，則不產生物理損失
        if pred_boxes.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=thermal_tensor.device)

        macaque_probs = pred_classes.squeeze(-1) if pred_classes.dim() > 1 else pred_classes
        
        # --- 1. 幾何長寬比約束 (Geometric Loss) ---
        widths = pred_boxes[:, 2] - pred_boxes[:, 0]
        heights = pred_boxes[:, 3] - pred_boxes[:, 1]
        aspect_ratios = widths / (heights + 1e-6) 
        
        # 懲罰長寬比接近 1.0 (人類後腦勺) 的高置信度目標
        geo_penalty = torch.exp(-torch.pow(aspect_ratios - 1.0, 2) / 0.1)
        loss_geo = torch.mean(geo_penalty * macaque_probs)

        # --- 2. 熱分佈約束 (Thermal Variance Loss) ---
        calibrated_thermal = self.calibrator(thermal_tensor)
        
        # 建立 RoI 索引 [batch_index, x1, y1, x2, y2]
        # 此處簡化處理，假設 batch_index 皆為 0 (實務上需依 batch 展開)
        batch_indices = torch.zeros((pred_boxes.shape[0], 1), device=pred_boxes.device)
        rois = torch.cat([batch_indices, pred_boxes], dim=1)
        
        # 從熱像圖中提取預測框區域並計算變異數
        cropped_thermals = ops.roi_align(calibrated_thermal, rois, output_size=(14, 14), spatial_scale=1.0)
        thermal_vars = torch.var(cropped_thermals, dim=(1, 2, 3))
        
        # 懲罰熱分佈過於均勻 (變異數小於閾值) 的目標
        thermal_penalty = torch.relu(self.variance_threshold - thermal_vars)
        loss_thermal = torch.mean(thermal_penalty * macaque_probs)

        return (self.geo_weight * loss_geo) + (self.thermal_weight * loss_thermal)