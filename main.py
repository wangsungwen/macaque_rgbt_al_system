import yaml
import time
from core.stream_reader import DualStreamReader
from core.edge_pipeline import EdgeALManager
from models.detector import DualModalDetector
from models.fusion import ResultFusion
# 引入兩種追蹤器
from tracking.byte_tracker import TrackerWrapper as ByteTrackWrapper
from tracking.bot_sort_tracker import BoTSORTWrapper
from tracking.trajectory import TrajectoryManager
from communication.mqtt_client import MQTTManager
from communication.alert_manager import AlertManager

def load_config(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def get_tracker(config):
    """根據設定檔實例化對應的追蹤器"""
    tracker_type = config.get('tracker_type', 'botsort').lower()
    if tracker_type == 'botsort':
        return BoTSORTWrapper(config)
    else:
        return ByteTrackWrapper(config) # 假設原本的 ByteTrackWrapper 也支援讀取設定

def main():
    # 1. 載入設定檔 (包含新增的 tracking 設定)
    cfg_al = load_config("config/al_config.yaml")['active_learning']
    cfg_model = load_config("config/model_config.yaml")['model']
    cfg_track = load_config("config/model_config.yaml").get('tracking', {})
    cfg_mqtt = load_config("config/mqtt_config.yaml")['mqtt']

    # 2. 初始化各模組
    stream = DualStreamReader(rgb_source=0, thermal_source=1)
    detector = DualModalDetector(cfg_model)
    fusion = ResultFusion()
    
    # [更新] 動態載入追蹤器
    tracker = get_tracker(cfg_track)
    traj_manager = TrajectoryManager()
    
    mqtt_client = MQTTManager(cfg_mqtt)
    mqtt_client.connect()
    alert_mgr = AlertManager(mqtt_client)
    
    al_manager = EdgeALManager(cfg_al)

    print("=== 系統啟動：RGB-T 雙模態驅猴與主動學習系統 ===")
    frame_id = 0

    try:
        while True:
            ret, rgb_img, thermal_img = stream.read()
            if not ret:
                break
                
            frame_id += 1

            # A. 雙模態推論
            rgb_preds, thermal_preds = detector.predict(rgb_img, thermal_img)

            # B. 預測結果融合
            fused_preds = fusion.fuse(rgb_preds, thermal_preds)

            # C. 目標追蹤 [更新] 需傳入 rgb_img 供 BoT-SORT 計算 CMC
            active_tracks = tracker.update(fused_preds, rgb_img)
            traj_manager.log_position(active_tracks, frame_id)

            # D. 驅離警報評估
            alert_mgr.trigger_defense(active_tracks)

            # E. 主動學習評估
            al_manager.process_frame(
                frame_id, rgb_img, thermal_img, 
                rgb_preds, thermal_preds, 
                fused_preds, active_tracks
            )

    except KeyboardInterrupt:
        print("\n收到中斷指令，正在安全關閉系統...")
    finally:
        stream.release()
        print("系統已關閉。")

if __name__ == "__main__":
    main()