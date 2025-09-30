from typing import Any, Dict
import os
import json
import time
import yaml
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision.ops import nms

from dataset import DetectionDataset, collate_fn
from model import DetectionModel
from utils import greedy_match_iou


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.05,
    nms_iou: float = 0.5,
) -> Dict[str, Any]:
    """
    Runs evaluation to compute precision, recall, F1, etc. for each class.
    """
    model.eval()
    classes = ["background", "TitleBlock", "Note", "View"]
    name2idx = {c: i for i, c in enumerate(classes)}
    idx2name = {i: c for i, c in enumerate(classes)}

    per_class_counts = {
        c: {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0, "matches":0}
        for c in name2idx.values()
        if idx2name[c] != "background"
    }

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            boxes = out["boxes"].cpu()
            scores = out["scores"].cpu()
            labels = out["labels"].cpu()

            for class_id in per_class_counts.keys():
                # filter predictions by class and confidence
                mask = (labels == class_id) & (scores >= conf_thresh)
                b = boxes[mask]
                s = scores[mask]
                if len(b) > 0:
                    keep = nms(b, s, nms_iou)
                    b = b[keep]

                # ground-truth
                gt_mask = tgt["labels"] == class_id
                gtb = tgt["boxes"][gt_mask].cpu()

                # IoU comparison
                tp, fp, fn, matched_ious = greedy_match_iou(b, gtb, iou_thresh)
                per_class_counts[class_id]["tp"] += tp
                per_class_counts[class_id]["fp"] += fp
                per_class_counts[class_id]["fn"] += fn
                per_class_counts[class_id]["iou_sum"] += float(sum(matched_ious))
                per_class_counts[class_id]["matches"] += len(matched_ious)
                

    # calculate metrics
    metrics: Dict[str, Any] = {}
    for class_id, counts in per_class_counts.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        avg_iou = counts["iou_sum"] / counts["matches"] if counts["matches"] > 0 else 0.0

        metrics[idx2name[class_id]] = {
            "avg_iou": avg_iou,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    model.train()
    return metrics


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
        out_dir: str,
    ):
        self.model = model
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.out_dir = out_dir

        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

        os.makedirs(self.out_dir, exist_ok=True)

    def train_one_epoch(self, dataloader: DataLoader, print_every: int = 10) -> float:
        self.model.train()
        running_loss: float = 0.0

        for i, (images, targets) in enumerate(
            tqdm(dataloader, total=len(dataloader), desc="Training")
        ):
            images = [img.to(self.device) for img in images]
            targets = [
                {
                    k: (v.to(self.device) if torch.is_tensor(v) else v)
                    for k, v in t.items()
                }
                for t in targets
            ]

            loss_dict = self.model(images, targets)
            loss = sum(loss_dict.values())

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

            if (i + 1) % print_every == 0:
                avg = running_loss / (i + 1)
                print(f"  batch {i + 1}/{len(dataloader)} | running_loss={avg:.4f}")

        avg_loss = running_loss / max(1, len(dataloader))
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate(self, dataloader: DataLoader) -> float:
        self.model.train()  # FasterRCNN must be in train mode to return loss dict
        val_running_loss: float = 0.0

        with torch.no_grad():
            for images, targets in dataloader:
                images = [img.to(self.device) for img in images]
                targets = [
                    {
                        k: (v.to(self.device) if torch.is_tensor(v) else v)
                        for k, v in t.items()
                    }
                    for t in targets
                ]
                loss_dict = self.model(images, targets)
                val_running_loss += sum(loss_dict.values()).item()

        avg_val_loss = val_running_loss / max(1, len(dataloader))
        self.val_losses.append(avg_val_loss)
        return avg_val_loss

    def save_checkpoint(self, epoch: int) -> None:
        ckpt_path = os.path.join(self.out_dir, f"model_epoch_{epoch}.pth")
        torch.save(
            {"epoch": epoch, "model_state": self.model.state_dict()},
            ckpt_path,
        )
        print(f"Checkpoint saved: {ckpt_path}")

    def plot_losses(self) -> None:
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label="Training Loss", color="blue")
        plt.plot(self.val_losses, label="Validation Loss", color="orange")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(True)

        loss_plot_path = os.path.join(self.out_dir, "loss_curve.png")
        plt.savefig(loss_plot_path, dpi=150)
        plt.close()
        print(f"Loss curve saved to: {loss_plot_path}")


def train(config: Dict[str, Any]):
    # config
    print("Reading config file...")
    train_dir: str = config["train_path"]
    val_dir: str = config["val_path"]
    out_dir: str = config["model_output_path"]
    os.makedirs(out_dir, exist_ok=True)

    batch_size: int = int(config.get("batch_size", 2))
    lr: float = float(config.get("lr", 5e-4))
    weight_decay: float = float(config.get("weight_decay", 1e-4))
    num_workers: int = int(config.get("num_workers", 4))
    num_classes: int = int(config.get("num_classes", 4))
    freeze_backbone: bool = bool(config.get("freeze_backbone", False))
    epochs: int = int(config.get("epochs", 10))

    sched_cfg: Dict[str, Any] = config.get("scheduler", {})

    iou_thresh: float = float(config.get("iou_thresh", 0.5))
    conf_thresh: float = float(config.get("conf_thresh", 0.05))
    nms_iou: float = float(config.get("nms_iou", 0.5))

    """
    Define the model class and instantiate it

    """
    # model
    print("Initializing model...")
    model = DetectionModel(num_classes=num_classes, freeze_backbone=freeze_backbone)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    # datasets
    print("Loading datasets...")
    train_dataset = DetectionDataset(base_dir=train_dir, split="train")
    val_dataset = DetectionDataset(base_dir=val_dir, split="val")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    # optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=sched_cfg.get("mode", "max"),
        factor=float(sched_cfg.get("gamma", 0.5)),
        patience=int(sched_cfg.get("patience", 2)),
        min_lr=float(sched_cfg.get("min_lr", 1e-6)),
    )

    """
    Create a trainer class that will be used to train the model
    
    """
    trainer = Trainer(model, device, optimizer, scheduler, out_dir)

    # training loop
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        start = time.time()

        train_loss = trainer.train_one_epoch(train_dataloader)
        val_loss = trainer.validate(val_dataloader)

        # run evaluation for metrics
        metrics = evaluate(
            model, val_dataloader, device, iou_thresh, conf_thresh, nms_iou
        )

        # scheduler step based on F1
        class_keys = [k for k in metrics.keys() if k != "background"]
        macro_f1 = sum(metrics[k]["f1"] for k in class_keys) / max(1, len(class_keys))
        scheduler.step(macro_f1)

        with open(os.path.join(out_dir, "val_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        elapsed = time.time() - start
        print(f"Epoch {epoch} Summary:")
        print(
            f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {elapsed:.2f}s"
        )
        print(f"  Val Metrics: {metrics}")

        # OPTIONAL: save checkpoint
        # trainer.save_checkpoint(epoch)

    # final save
    torch.save(model.state_dict(), os.path.join(out_dir, "model_final.pth"))

    # plot loss curves
    trainer.plot_losses()


if __name__ == "__main__":
    config_path = "src/config.yaml"
    with open(config_path, "r") as f:
        config: Dict[str, Any] = yaml.safe_load(f)

    train(config)
