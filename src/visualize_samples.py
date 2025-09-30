from typing import Dict, Any
import json
import os
import yaml

from PIL import Image

from visualize import visualize_outputs_on_page

if __name__ == "__main__":
    config_path = "src/config.yaml"
    with open(config_path, "r") as f:
        config: Dict[str, Any] = yaml.safe_load(f)

    data_dir = config["val_path"]
    pred_dir = config["model_output_path"] + "/preds_json"

    for sample_id in os.listdir(data_dir):
        sample_im_path = os.path.join(data_dir, sample_id, sample_id + ".png")
        sample_json_path = os.path.join(pred_dir, sample_id + ".json")

        im = Image.open(sample_im_path).convert("RGB")
        with open(sample_json_path, "r") as f:
            sample_json = json.load(f)

        visualize_outputs_on_page(im, sample_json)
        input("press enter to continue")
