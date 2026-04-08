# 🚀 Object Detection Model Comparison

This repository demonstrates **object detection using multiple deep learning models**.  
Each model is trained and evaluated on the same dataset to compare **accuracy, speed, and real-world performance**.

---

## 📌 Supported Detection Models

### 1️⃣ Faster R-CNN (FRCNN)

Two-stage detector known for high accuracy and strong localization performance.

<p align="center">
  <img src="assets/frcnn.gif" width="700"/>
</p>

---

### 2️⃣ SSD MobileNet

Lightweight single-shot detector optimized for **real-time inference** and edge devices.

<p align="center">
  <img src="assets/ssd_mobilenet.gif" width="700"/>
</p>

---

### 3️⃣ RetinaNet

One-stage detector using **Focal Loss** to handle class imbalance effectively.

<p align="center">
  <img src="assets/retinanet.gif" width="700"/>
</p>

---

### 4️⃣ YOLOv8n

Ultra-fast detection model designed for real-time applications with excellent speed–accuracy balance.

<p align="center">
  <img src="assets/yolov8n.gif" width="700"/>
</p>

---

## Features

-  Frame extraction from video datasets  
-  Manual annotation workflow  
-  COCO & YOLO format conversion  
-  Training from scratch  
-  ONNX export for deployment  
-  Real-time inference pipeline  
-  Object tracking for product counting  
-  Performance comparison across models  

---

## Models Overview

| Model        | Type        | Speed | Accuracy | Use Case |
|--------------|------------|-------|----------|----------|
| Faster R-CNN | Two-stage  | Slow  | High     | Precision tasks |
| SSD-MobileNet| One-stage  | Fast  | Medium   | Edge AI |
| RetinaNet    | One-stage  | Medium| High     | Balanced detection |
| YOLOv8n      | One-stage  | Very Fast | Good | Real-time systems |

---

## Hardware Tested

- GPU: **NVIDIA GTX 1650M**
- Frameworks: PyTorch, ONNX Runtime, OpenCV

---

