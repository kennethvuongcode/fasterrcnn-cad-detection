import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class DetectionModel(torch.nn.Module):
    def __init__(self, num_classes: int = 4, freeze_backbone: bool = False):
        super().__init__()
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.05)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        if freeze_backbone:
            for p in model.backbone.parameters():
                p.requires_grad = False
        self.model = model

    def forward(self, images, targets=None):
        return self.model(images, targets)
