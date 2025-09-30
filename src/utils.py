from custom_types import BBox
from typing import Tuple, List
import torch


def calc_iou(pred_box: BBox, gt_box: BBox) -> float:
    x1p, y1p, x2p, y2p = pred_box["x1"], pred_box["y1"], pred_box["x2"], pred_box["y2"]
    x1g, y1g, x2g, y2g = gt_box["x1"], gt_box["y1"], gt_box["x2"], gt_box["y2"]

    # Calculate the intersection area
    inter_x1 = max(x1p, x1g)
    inter_y1 = max(y1p, y1g)
    inter_x2 = min(x2p, x2g)
    inter_y2 = min(y2p, y2g)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    pred_area = (x2p - x1p) * (y2p - y1p)
    gt_area = (x2g - x1g) * (y2g - y1g)

    if pred_area + gt_area - inter_area == 0:  # degenerate case
        return 0.0
    else:
        iou = inter_area / (pred_area + gt_area - inter_area)
    return iou


def greedy_match_iou(
    preds: torch.Tensor, gts: torch.Tensor, iou_thresh: float
) -> Tuple[int, int, int, List[float]]:
    P, G = len(preds), len(gts)

    # handle edge cases
    if P == 0 and G == 0:
        return 0, 0, 0, []
    if P == 0:
        return 0, 0, G, []
    if G == 0:
        return 0, P, 0, []

    flat: List[Tuple[float, int, int]] = []
    for pi in range(P):
        px1, py1, px2, py2 = preds[pi].tolist()
        for gi in range(G):
            gx1, gy1, gx2, gy2 = gts[gi].tolist()

            iou = calc_iou(
                {"x1": px1, "y1": py1, "x2": px2, "y2": py2},
                {"x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2},
            )
            flat.append((iou, pi, gi))

    # greedy match by highest IoU first
    flat.sort(reverse=True, key=lambda x: x[0])
    
    tp = 0
    used_p = set()
    used_g = set()

    matched_ious: List[float] = []

    for iou, pi, gi in flat:
        if iou < iou_thresh:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        tp += 1
        matched_ious.append(iou)

    fp = P - tp
    fn = G - tp

    return tp, fp, fn, matched_ious
