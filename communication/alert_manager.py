class AlertManager:
    def __init__(self, mqtt_manager):
        self.mqtt = mqtt_manager

    def trigger_defense(self, active_tracks):
        """如果畫面中存在獼猴軌跡，觸發硬體驅趕與 MQTT 警示"""
        if len(active_tracks) > 0:
            print("[Alert] 啟動果園現場聲光驅離設備！")
            self.mqtt.send_alert({
                "event": "macaque_detected",
                "count": len(active_tracks),
                "action": "trigger_light_and_sound"
            })