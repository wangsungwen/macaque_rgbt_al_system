import cv2
import os
import time
from active_learning.al_strategies import ActiveLearningSampler

class EdgeALManager:
    def __init__(self, config):
        self.save_dir = config['save_dir']
        self.sampler = ActiveLearningSampler(
            config['uncertainty_range'], 
            config['iou_match_thresh'], 
            config['conf_diff_thresh']
        )
        os.makedirs(self.save_dir, exist_ok=True)

    def process_frame(self, frame_id, rgb_img, thermal_img, rgb_preds, thermal_preds, fused_preds, active_tracks):
        is_hard_sample = False
        reason = ""

        if self.sampler.check_uncertainty(fused_preds):
            is_hard_sample, reason = True, "Uncertainty"
        elif self.sampler.check_modality_discrepancy(rgb_preds, thermal_preds):
            is_hard_sample, reason = True, "ModalityDiff"
        elif self.sampler.check_tracking_inconsistency(frame_id, active_tracks):
            is_hard_sample, reason = True, "TrackLost"

        if is_hard_sample:
            self._save_data(frame_id, rgb_img, thermal_img, reason)
        
        return is_hard_sample

    def _save_data(self, frame_id, rgb_img, thermal_img, reason):
        ts = int(time.time())
        cv2.imwrite(os.path.join(self.save_dir, f"{ts}_f{frame_id}_{reason}_RGB.jpg"), rgb_img)
        cv2.imwrite(os.path.join(self.save_dir, f"{ts}_f{frame_id}_{reason}_THR.jpg"), thermal_img)
        print(f"[AL Manager] 已存困難樣本: 幀數 {frame_id}, 觸發原因: {reason}")