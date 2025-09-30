import json
import os
from typing import Dict, Literal, Tuple

import torch
import torchvision
from PIL import Image
from torch.utils.data.dataset import Dataset


class DetectionDataset(Dataset):
    def __init__(self, base_dir: str, split: Literal["train", "val"]):
        self.base_dir = base_dir
        self.sample_ids = list([i.split(".")[0] for i in os.listdir(base_dir)])
        self.split = split
        classes = ["background", "TitleBlock", "Note", "View"]
        self.label2idx = {classes[idx]: idx for idx in range(len(classes))}
        self.idx2label = {idx: classes[idx] for idx in range(len(classes))}

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(
        self, index
    ) -> Tuple[torch.Tensor, Dict[Literal["boxes", "labels"], torch.Tensor]]:
        sid = self.sample_ids[index]

        sample_im_path = os.path.join(
            self.base_dir, self.sample_ids[index], self.sample_ids[index] + ".png"
        )
        sample_json_path = os.path.join(
            self.base_dir, self.sample_ids[index], self.sample_ids[index] + ".json"
        )

        im = Image.open(sample_im_path).convert("RGB")
        with open(sample_json_path, "r") as f:
            sample_json = json.load(f)

        im_tensor = torchvision.transforms.ToTensor()(im)

        targets: Dict[Literal["boxes", "labels"], torch.Tensor] = {}

        targets["boxes"] = torch.as_tensor(
            [entity["bbox"] for entity in sample_json]
        ).float()

        targets["labels"] = torch.as_tensor(
            [self.label2idx[entity["class"]] for entity in sample_json]
        ).long()

        targets["sample_id"] = sid

        return (
            im_tensor,
            targets,
        )


def collate_fn(batch):
    images, targets = list(zip(*batch))
    return list(images), list(targets)
