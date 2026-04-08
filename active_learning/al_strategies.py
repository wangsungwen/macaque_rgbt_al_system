from .utils import calculate_iou

class ActiveLearningSampler:
    def __init__(self, uncertainty_range, iou_match_thresh, conf_diff_thresh):
        self.uncertainty_range = uncertainty_range
        self.iou_match_thresh = iou_match_thresh
        self.conf_diff_thresh = conf_diff_thresh
        self.track_history = {}

    def check_uncertainty(self, fused_preds):
        for pred in fused_preds:
            if self.uncertainty_range[0] <= pred['confidence'] <= self.uncertainty_range[1]:
                return True
        return False

    def check_modality_discrepancy(self, rgb_preds, thermal_preds):
        if (len(rgb_preds) > 0 and len(thermal_preds) == 0) or \
           (len(thermal_preds) > 0 and len(rgb_preds) == 0):
            return True

        for rgb_p in rgb_preds:
            matched = False
            for thr_p in thermal_preds:
                if calculate_iou(rgb_p['bbox'], thr_p['bbox']) > self.iou_match_thresh:
                    matched = True
                    if abs(rgb_p['confidence'] - thr_p['confidence']) > self.conf_diff_thresh:
                        return True
            if not matched and rgb_p['confidence'] > 0.6:
                return True
        return False

    def check_tracking_inconsistency(self, frame_id, current_tracks):
        current_ids = set([track['id'] for track in current_tracks])
        trigger = False
        if self.track_history:
            if self.track_history.get('ids', set()) - current_ids:
                trigger = True
        self.track_history = {'frame': frame_id, 'ids': current_ids}
        return trigger