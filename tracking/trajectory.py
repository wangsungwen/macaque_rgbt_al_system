class TrajectoryManager:
    def __init__(self):
        self.trajectories = {}

    def log_position(self, tracks, frame_id):
        for track in tracks:
            tid = track['id']
            if tid not in self.trajectories:
                self.trajectories[tid] = []
            # 記錄中心點座標
            bbox = track['bbox']
            center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            self.trajectories[tid].append({'frame': frame_id, 'pos': center})