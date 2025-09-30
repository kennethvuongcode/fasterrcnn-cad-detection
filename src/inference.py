from typing import Dict, Any
import os
import json
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import DetectionDataset, collate_fn
from model import DetectionModel


@torch.no_grad()
def run_inference_val(cfg_path: str, ckpt_path: str, conf_thresh: float = 0.05):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    val_dir: str = cfg["val_path"]
    num_classes: int = int(cfg.get("num_classes", 4))
    out_dir: str = os.path.join(cfg.get("model_output_path", "./outputs"), "preds_json")
    os.makedirs(out_dir, exist_ok=True)

    # mapping
    idx2label = {
        0: "background",
        1: "TitleBlock",
        2: "Note",
        3: "View",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Inference device: {device}")

    model = DetectionModel(num_classes=num_classes, freeze_backbone=False).to(device)

    # load checkpoint
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt.get("model_state", ckpt))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model.eval()

    # validation loader
    val_ds = DetectionDataset(val_dir, "val")
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
        collate_fn=collate_fn,
    )

    # run inference
    print(f"Running inference on {len(val_ds)} validation images...")
    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            sample_id = tgt["sample_id"]

            boxes = out["boxes"].cpu()
            scores = out["scores"].cpu()
            labels = out["labels"].cpu()

            keep = scores >= conf_thresh
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            pred = []
            for box, label, score in zip(boxes, labels, scores):
                pred.append(
                    {
                        "class": idx2label.get(int(label), "unknown"),
                        "bbox": box.tolist(),
                        "score": float(score),
                    }
                )

            json_path = os.path.join(out_dir, f"{sample_id}.json")
            with open(json_path, "w") as f:
                json.dump(pred, f, indent=2)

    print(f"Predictions saved to: {out_dir}")


if __name__ == "__main__":
    config_path = "src/config.yaml"
    with open(config_path, "r") as f:
        config: Dict[str, Any] = yaml.safe_load(f)

    ckpt_path = config["model_output_path"] + "/model_final.pth"
    conf_thresh = config.get("conf_thresh", 0.05)

    run_inference_val(config_path, ckpt_path, conf_thresh)
