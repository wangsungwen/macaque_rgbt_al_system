import cv2
import numpy as np

class DualStreamReader:
    def __init__(self, rgb_source=0, thermal_source=1):
        self.cap_rgb = cv2.VideoCapture(rgb_source)
        self.cap_thr = cv2.VideoCapture(thermal_source)

    def read(self):
        ret_rgb, frame_rgb = self.cap_rgb.read()
        ret_thr, frame_thr = self.cap_thr.read()
        
        if not ret_rgb or not ret_thr:
            return False, None, None

        # 實務上此處應加入硬體或軟體層級的空間對齊 (Spatial Alignment) 邏輯
        # 例如使用 Homography Matrix 轉換 frame_thr 以對齊 frame_rgb
        return True, frame_rgb, frame_thr

    def release(self):
        self.cap_rgb.release()
        self.cap_thr.release()