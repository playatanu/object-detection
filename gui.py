import cv2
import time

class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0
        self.frame_count = 0
        self.prev_time = time.time()
        
    def update(self):
        self.frame_count += 1
        current_time = time.time()
        delta_time = current_time - self.prev_time
        
        if delta_time > 0:
            instant_fps = 1.0 / delta_time
            
            if self.fps == 0:
                self.fps = instant_fps
            else:
                self.fps = (self.smoothing * self.fps) + ((1 - self.smoothing) * instant_fps)
        
        self.prev_time = current_time
        return self.fps
    
    def get_fps(self):
        return self.fps
    
    def draw(self, frame, position=(10,30), color=(0,0,0), scale=0.8, thickness=1):
        text = f"FPS:{int(self.fps)}"
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        return frame
    
    