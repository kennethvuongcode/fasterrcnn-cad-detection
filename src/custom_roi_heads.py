# src/custom_roi_heads.py
import torch
from torch import nn, Tensor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection._utils import BoxCoder
from torchvision.models.detection.roi_heads import fastrcnn_loss as tv_fastrcnn_loss

class RoIHeadsWithContainment(RoIHeads):
    def __init__(self, *args,
                 containment_weight: float = 0.25,
                 apply_to_label: int | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        # match torchvision default coder weights 
        self._box_coder_for_decode = BoxCoder(weights=self.box_coder.weights)
        self.containment_weight = containment_weight
        self.apply_to_label = apply_to_label  

    @staticmethod
    def _containment_loss(pred_xyxy: Tensor, gt_xyxy: Tensor) -> Tensor:
        # penalize only when pred fails to fully cover GT (no penalty for overshoot)
        left   = (pred_xyxy[:, 0] - gt_xyxy[:, 0]).clamp(min=0)
        top    = (pred_xyxy[:, 1] - gt_xyxy[:, 1]).clamp(min=0)
        right  = (gt_xyxy[:, 2] - pred_xyxy[:, 2]).clamp(min=0)
        bottom = (gt_xyxy[:, 3] - pred_xyxy[:, 3]).clamp(min=0)
        return (left + top + right + bottom).mean() if pred_xyxy.numel() else pred_xyxy.sum()

    def _decode_pos_boxes(self, box_regression: Tensor, labels: list[Tensor], proposals_per_img: list[Tensor]) -> tuple[Tensor, Tensor]:
        """
        Return (pred_boxes_xyxy, gt_boxes_xyxy) for all positive samples across the batch,
        aligned row-by-row, so we can compute a containment term.
        """
        M_per_img = [l.shape[0] for l in labels]
        cls_logits_count = sum(M_per_img)
        num_classes = box_regression.shape[1] // 4
        box_reg_split = box_regression.split(M_per_img, dim=0)

        pred_boxes_all = []
        gt_boxes_all   = []

        for lbls_i, regs_i, props_i in zip(labels, box_reg_split, proposals_per_img):
            # positives only
            pos = torch.where(lbls_i > 0)[0]
            if pos.numel() == 0:
                continue

            pos_cls = lbls_i[pos]  # class index per positive
            # gather the 4 deltas of the predicted class for each positive
            # regs_i: (Mi, num_classes*4) -> (Pi,4)
            base = (pos_cls * 4).unsqueeze(1) + torch.tensor([0,1,2,3], device=regs_i.device)
            deltas_pos = regs_i[pos].gather(1, base).view(-1, 4)

            # proposals for the same rows
            props_pos = props_i[pos]  # (Pi,4) xyxy

            # decode predicted boxes relative to proposals
            pred_boxes = self._box_coder_for_decode.decode(deltas_pos, [props_pos])[0]  # (Pi,4)

            # reconstruct GT boxes by decoding regression_targets (encode^-1)
            gt_deltas = self._saved_regression_targets.pop(0)  # (Mi,4) encoded; order matches lbls_i
            gt_deltas_pos = gt_deltas[pos]  # (Pi,4)
            gt_boxes = self._box_coder_for_decode.decode(gt_deltas_pos, [props_pos])[0]

            if self.apply_to_label is not None:
                keep = (pos_cls == self.apply_to_label)
                if keep.any():
                    pred_boxes_all.append(pred_boxes[keep])
                    gt_boxes_all.append(gt_boxes[keep])
            else:
                pred_boxes_all.append(pred_boxes)
                gt_boxes_all.append(gt_boxes)

        if len(pred_boxes_all) == 0:
            return (torch.empty((0,4), device=box_regression.device),
                    torch.empty((0,4), device=box_regression.device))
        return torch.cat(pred_boxes_all, dim=0), torch.cat(gt_boxes_all, dim=0)

    def forward(self, features, proposals, image_shapes, targets=None):
        """
        Mirrors RoIHeads.forward(), but caches proposals & regression_targets to
        compute a containment term after the stock fastrcnn losses.
        """
        if targets is not None:
            proposals, matched_idxs, labels, regression_targets = self.select_training_samples(proposals, targets)
            self._saved_regression_targets = [rt.detach() for rt in regression_targets]
        else:
            labels = None
            regression_targets = None

        box_features = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(box_features)
        class_logits, box_regression = self.box_predictor(box_features)

        result, losses = [], {}
        if self.training:
            # stock losses
            loss_classifier, loss_box_reg = tv_fastrcnn_loss(
                class_logits, box_regression, labels, regression_targets
            )
            losses = {
                "loss_classifier": loss_classifier,
                "loss_box_reg": loss_box_reg,
            }


            pred_boxes_pos, gt_boxes_pos = self._decode_pos_boxes(box_regression, labels, proposals)
            L_contain = self._containment_loss(pred_boxes_pos, gt_boxes_pos)
            losses["loss_box_reg"] = losses["loss_box_reg"] + self.containment_weight * L_contain

        else:
            out = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes)

            result = []
            if isinstance(out, (tuple, list)) and len(out) == 3 and \
            all(isinstance(x, list) for x in out):
                boxes_list, scores_list, labels_list = out
                for b, s, l in zip(boxes_list, scores_list, labels_list):
                    result.append({"boxes": b, "scores": s, "labels": l})
            else:
                result = out

            losses = {}

        return result, losses


