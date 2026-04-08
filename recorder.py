import cv2

class Recorder:
    def __init__(self, cap,  output_path):
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.out = cv2.VideoWriter(output_path, self.fourcc, 20.0, (self.width, self.height))
        
    def write(self, frame):
        self.out.write(frame)
    
    def release(self):
        self.out.release()