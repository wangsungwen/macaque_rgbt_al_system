import json
import paho.mqtt.client as mqtt

class MQTTManager:
    def __init__(self, config):
        self.client = mqtt.Client(client_id=config['client_id'])
        self.broker = config['broker']
        self.port = config['port']
        self.topic_alert = config['topics']['alert']

    def connect(self):
        try:
            self.client.connect(self.broker, self.port, 60)
            self.client.loop_start()
            print(f"[MQTT] 成功連接至 {self.broker}")
        except Exception as e:
            print(f"[MQTT] 連接失敗: {e}")

    def send_alert(self, message_dict):
        payload = json.dumps(message_dict)
        self.client.publish(self.topic_alert, payload)
        print(f"[MQTT] 發送警報: {payload}")