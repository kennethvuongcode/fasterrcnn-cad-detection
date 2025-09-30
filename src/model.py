import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from custom_roi_heads import RoIHeadsWithContainment



class DetectionModel(torch.nn.Module):
    def __init__(self, num_classes: int = 4, freeze_backbone: bool = False,containment_weight: float = 0.25, note_label: int | None = None):
        super().__init__()
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.05)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        if freeze_backbone:
            for p in model.backbone.parameters():
                p.requires_grad = False
        rh = model.roi_heads
        
        batch_size_per_image = getattr(rh, "batch_size_per_image",
                                       getattr(rh.fg_bg_sampler, "batch_size_per_image"))
        positive_fraction   = getattr(rh, "positive_fraction",
                                       getattr(rh.fg_bg_sampler, "positive_fraction"))

        
        model.roi_heads = RoIHeadsWithContainment(
            rh.box_roi_pool,
            rh.box_head,
            rh.box_predictor,
            rh.proposal_matcher.high_threshold,
            rh.proposal_matcher.low_threshold,
            batch_size_per_image,
            positive_fraction,
            bbox_reg_weights=rh.box_coder.weights,
            score_thresh=getattr(rh, "score_thresh", 0.05),
            nms_thresh=getattr(rh, "nms_thresh", 0.5),
            detections_per_img=getattr(rh, "detections_per_img", 100),
            containment_weight=containment_weight,
            apply_to_label=note_label
        )
        
        self.model = model
        

    def forward(self, images, targets=None):
        return self.model(images, targets)
