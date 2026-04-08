import torch
import torchvision
import onnx
from functools import partial
from torchvision.models.detection import _utils as det_utils

class ONNXWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model([x])[0]

        return (
            outputs["boxes"],
            outputs["scores"],
            outputs["labels"],
        )
        
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator

def load_model(num_classes, device, model_path=None):

    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    if model_path:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
    
    return model.to(device)

def to_onnx(model, dummy_input, device, model_path="model.onnx", opset_version=12):
    model.eval()
    onnx_model = ONNXWrapper(model).to(device)
    
    torch.onnx.export(
        onnx_model,
        dummy_input,
        model_path,
        opset_version=opset_version,
        input_names=["images"],
        output_names=["boxes", "scores", "labels"],
        dynamic_axes={
            "images": {0: "batch"},
            "boxes": {0: "num_dets"},
            "scores": {0: "num_dets"},
            "labels": {0: "num_dets"},
        }
    )
    
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    print("ONNX model is valid")
    
    
if __name__ == "__main__":
    model = load_model(num_classes=2, device="cuda")