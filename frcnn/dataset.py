import torch
import json
import cv2
import numpy as np

from torch.utils.data import Dataset

class FRCNNDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transforms=None):
        self.image_dir = image_dir
        self.transforms = transforms

        with open(annotation_file) as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        self.ann_map = {}
        for ann in self.annotations:
            self.ann_map.setdefault(ann["image_id"], []).append(ann)
            
        cat_ids = sorted({ann["category_id"] for ann in self.annotations})
        self.cat_map = {v: i+1 for i, v in enumerate(cat_ids)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        
        img_info = self.images[idx]
        img_path = f"{self.image_dir}/{img_info['file_name']}"

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        anns = self.ann_map.get(img_info["id"], [])

        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x+w, y+h])
            labels.append(self.cat_map[ann["category_id"]])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_info["id"]])
        }

        image = torch.from_numpy(image).permute(2, 0, 1)

        return image, target