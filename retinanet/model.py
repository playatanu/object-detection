from optimum import onnx
import torch
import torchvision
import onnx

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
    
    model = torchvision.models.detection.retinanet_resnet50_fpn(
    weights=None,
    weights_backbone="DEFAULT",
    num_classes=num_classes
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