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
        
def load_model(num_classes, device, model_path=None):
    
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
    
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
    
    norm_layer = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
    
    model.head.classification_head = torchvision.models.detection.ssdlite.SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer
    )

    model.head.regression_head = torchvision.models.detection.ssdlite.SSDLiteRegressionHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        norm_layer=norm_layer
    )
    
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