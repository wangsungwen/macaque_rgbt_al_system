from active_learning.utils import calculate_iou

class ResultFusion:
    def __init__(self, iou_thresh=0.5):
        self.iou_thresh = iou_thresh

    def fuse(self, rgb_preds, thermal_preds):
        """簡單的融合邏輯：取置信度較高者，或將未重疊的預測合併"""
        fused = []
        matched_thermal_idx = set()

        for rgb_p in rgb_preds:
            best_match = None
            best_iou = self.iou_thresh
            
            for i, thr_p in enumerate(thermal_preds):
                iou = calculate_iou(rgb_p['bbox'], thr_p['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_match = i

            if best_match is not None:
                # 若匹配，取置信度較高者
                fused.append(rgb_p if rgb_p['confidence'] > thermal_preds[best_match]['confidence'] else thermal_preds[best_match])
                matched_thermal_idx.add(best_match)
            else:
                fused.append(rgb_p)

        # 加入未匹配的 Thermal 預測
        for i, thr_p in enumerate(thermal_preds):
            if i not in matched_thermal_idx:
                fused.append(thr_p)

        return fused