class TrackerWrapper:
    def __init__(self):
        print("[Tracker] 初始化多目標追蹤器 (ByteTrack)")
        # 實務上在此處初始化您的 Tracker 物件

    def update(self, fused_preds, frame):
        """
        更新追蹤狀態。
        實務上將預測框轉為 Tracker 所需格式並更新。
        """
        active_tracks = []
        # 模擬回傳追蹤結果格式
        # for track in updated_tracks:
        #     active_tracks.append({'id': track.track_id, 'bbox': track.tlbr})
        return active_tracks