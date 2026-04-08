import cv2
import numpy as np
import onnxruntime as ort
from sort_tracker import Sort
from gui import FPSCounter
from recorder import Recorder

VIDEO_PATH = "video/conveyor-belt.mp4"
OUTPUT_PATH = "output/yolov8-output.mp4"
ONNX_MODEL = "model/yolov8n.onnx"

INPUT_SIZE = (640, 640)
SCORE_THRESH = 0.5
NMS_THRESH = 0.45

CLASS_NAMES = ["product"]

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
session = ort.InferenceSession(ONNX_MODEL, providers=providers)

input_name = session.get_inputs()[0].name
output_names = [o.name for o in session.get_outputs()]

tracker = Sort(max_age=20, min_hits=1, iou_threshold=0.3)

track_history = {}
counted_ids = set()
count = 0

def preprocess(frame):
    
    img = cv2.resize(frame, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    
    img = np.expand_dims(img, axis=0)
    
    return img

def apply_nms(boxes, scores):
    
    if len(boxes) == 0:
        return []

    boxes_xywh = [
        [int(x1), int(y1), int(x2 - x1), int(y2 - y1)] for x1, y1, x2, y2 in boxes
    ]

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, SCORE_THRESH, NMS_THRESH)

    if len(indices) == 0:
        return []

    return indices.flatten()

def decode_yolov8_output(output, score_thresh=0.5):
    
    boxes = []
    scores = []
    
    if len(output.shape) == 3:
        output = output[0]
    
    output = output.T
    
    for detection in output:
        cx, cy, w, h, conf = detection
        
        if conf >= score_thresh:
            x1 = cx - w/2
            y1 = cy - h/2
            x2 = cx + w/2
            y2 = cy + h/2
            
            boxes.append([x1, y1, x2, y2])
            scores.append(conf)
    
    return np.array(boxes), np.array(scores)

def postprocess(outputs, orig_shape):

    if isinstance(outputs, list):
        output_data = outputs[0]
    else:
        output_data = outputs
    
    orig_h, orig_w = orig_shape[:2]
    input_h, input_w = INPUT_SIZE
    
    scale_x = orig_w / input_w
    scale_y = orig_h / input_h
    
    boxes, scores = decode_yolov8_output(output_data, SCORE_THRESH)
    
    dets = []
    
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        
        x1_orig = int(x1 * scale_x)
        y1_orig = int(y1 * scale_y)
        x2_orig = int(x2 * scale_x)
        y2_orig = int(y2 * scale_y)
        
        x1_orig = max(0, min(x1_orig, orig_w))
        y1_orig = max(0, min(y1_orig, orig_h))
        x2_orig = max(0, min(x2_orig, orig_w))
        y2_orig = max(0, min(y2_orig, orig_h))
        
        if x2_orig <= x1_orig or y2_orig <= y1_orig:
            continue
        
        dets.append([x1_orig, y1_orig, x2_orig, y2_orig, float(score)])
    
    if len(dets) == 0:
        return np.empty((0, 5))
    
    dets = np.array(dets)
    
    keep = apply_nms(dets[:, :4], dets[:, 4])
    
    if len(keep) == 0:
        return np.empty((0, 5))
    
    return dets[keep]

cap = cv2.VideoCapture(VIDEO_PATH)
recorder = Recorder(cap, OUTPUT_PATH)
fps_counter = FPSCounter(smoothing=0.9)
thickness = 1

while True:
    
    ret, frame = cap.read()
    if not ret:
        break
    
    h, w = frame.shape[:2]
    line_x = w // 2 + 150

    cv2.line(frame, (line_x, 0), (line_x, h), (0, 0, 255), 2)

    input_tensor = preprocess(frame)
    outputs = session.run(output_names, {input_name: input_tensor})
    
    detections = postprocess(outputs, frame.shape)
    
    tracks = tracker.update(detections)

    for track in tracks:
        x1, y1, x2, y2, track_id = track.astype(int)

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 135), 2)
        cv2.circle(frame, (cx, cy), 2, (255, 0, 135), -1)

        text = f" Product"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        tx = x1
        ty = y1 - 10

        cv2.rectangle(frame, (tx -1, ty - text_h - 3), (tx + text_w + 5, ty + baseline + 3), (255, 0, 135), -1)
        cv2.putText(frame, text, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        if track_id in track_history:
            prev_x = track_history[track_id]

            # crossed LEFT -> RIGHT
            if prev_x < line_x and cx >= line_x:
                if track_id not in counted_ids:
                    count += 1
                    counted_ids.add(track_id)

        track_history[track_id] = cx

    cv2.putText(
        frame,
        f"COUNT: {count}",
        (w - 100, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    fps_counter.update()
    frame = fps_counter.draw(frame, position=(10, 30))
    
    cv2.imshow("Product Counting - YOLOv8", frame)
    recorder.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
recorder.release()
cv2.destroyAllWindows()