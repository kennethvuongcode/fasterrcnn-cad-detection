# Faster R-CNN CAD Drawing Object Detector - Kenneth Vuong

This repo accomplishes a complete training + evaluation pipeline for an object detection model for CAD drawings using
`torchvision`'s Faster R-CNN (ResNet50-FPN) model pretrained on the COCO dataset. It utilizes the
`AdamW` optimizer and a dynamic `lr_scheduler`. It is designed to detect key components in engineering or CAD drawings, such as `TitleBlock`, `Note`, and `View`.

The model detects the following entities of a synthetically generated CAD dataset:

    -   Title Block: the box in the bottom right of a drawing that details information about a part
    -   Drawing Views: the 2D projections of the 3D CAD model
    -   Note Block: a block of text listing global specifications for the model

### Data Format:

-   Each sample contains an RGB image of the drawing along with a json containing the bounding box data for each of the entities in the drawing
-   The json file contains data in the following format:
-   The data is split into a 90/10 train/val mix

```
[
    {
        "class": Literal["TitleBlock","View","Note"]
        "classId": Literal[0,1,2], # (x1,y1,x2,y2)
        "bbox": ( # in absolute coordinate
            int,
            int,
            int,
            int,
        ),
    },
    {...},
    ...
]
```

I selected the Faster R-CNN with an FPN (Feature Pyramid Network) for the following reasons:
1. Balanced accuracy and efficiency – Faster R-CNN provides high detection accuracy while maintaining reasonable inference speed.
2. Multi-scale detection via FPN – The FPN helps detect objects of varying sizes, which is crucial for technical drawings where elements like notes or text are much smaller than larger layout blocks.
3. Transfer learning benefits – Pretraining on COCO allows the model to:
    - Learn general visual features like edges, corners, and shapes.
    - Require less data and compute to fine-tune on specialized datasets.
    - Achieve faster convergence and better performance, even with a limited number of CAD drawing samples.

## Setup
All files should be run from the root directory.

1. Unzip the compressed data file into the `data` folder, it will dump the training and validation sets into the `data` folder. Ensure your dataset lives under `data/train` and `data/val` with the expected layout:

```
data/
  train/
    00001/
      00001.png
      00001.json   # [{ "class": "TitleBlock"|"Note"|"View", "bbox": [x1,y1,x2,y2] }, ...]
    00002/
      ...
  val/
    10001/
      10001.png
      10001.json
```

2. Adjust paths / hyperparameters in `src/config.yaml`. An typical config file may look like the following.
```yaml
# paths
train_path: 'data/train'
val_path: 'data/val'
model_output_path: './outputs/config1'

# training hyperparameters
epochs: 1
batch_size: 2
lr: 0.0005
weight_decay: 0.0001
num_workers: 4

# model options
num_classes: 4   # background, TitleBlock, Note, View
freeze_backbone: false

# scheduler
scheduler:
  gamma: 0.3        
  patience: 2       
  mode: "max"       
  min_lr: 1.0e-6    

# evaluation options
iou_thresh: 0.5
conf_thresh: 0.15
nms_iou: 0.4
```
Adjust `train_path` and `val_path` to point to different datasets, and adjust `model_output_path` to save results in a different directory. 

3. Install deps (Python 3.11.x):
```
poetry install
```

4. Train: train the model, generate F1 metrics, and save model weights
```
python src/train.py
```

5. Inference: evaluation on the latest/best checkpoint
```
python src/inference.py
```

6. Visualization: visualize model bounding box overlayed on drawings
```
python src/visualize_samples.py
```

## Outputs
`model_final.pth`, `val_metrics.json`, and `loss_curve.png` will be written to `./outputs` by default.

- `model_final.pth`: saved model weights after training.
- `val_metrics.json`: F1 metrics (precision, recall)
- `loss_curve.png`: Training vs. Validation loss curves used to identify over/underfitting.

---

## Reported Metrics 

Detections are sorted by confidence and greedily matched to ground-truth boxes by IoU. Each ground-truth box can match at most one detection. For each class `TitleBlock`, `Note`, and `View`, we report:
- **Average IoU** - Average IoU of detected bounding boxes when compared to ground truth labels per class. 
- **Precision** – Proportion of predicted boxes that are correct.  
  `Precision = TP / (TP + FP)`

- **Recall** – Proportion of ground-truth boxes that were successfully detected.  
  `Recall = TP / (TP + FN)`

- **F1 Score** – Harmonic mean of precision and recall, giving a balanced measure of both.  
  `F1 = 2 * (Precision * Recall) / (Precision + Recall)`

- **True Positives (TP)** – Correct detections that match a ground-truth object (IoU ≥ threshold).

- **False Positives (FP)** – Predicted boxes that **do not** match any ground-truth object.

- **False Negatives (FN)** – Ground-truth objects that were **missed** by the model.
---

## **Evaluation Results**
The table below summarizes the model's performance on the validation set for each class for `outputs/config6`. Similar results can be seen in `config3`, `config4`, and `config5`. See the data below:

| Class       | Avg IoU | Precision | Recall | F1 Score | TP   | FP  | FN  |
|-------------|---------|-----------|--------|----------|------|-----|-----|
| `TitleBlock`| 0.9878  | 1.0000    | 1.0000 | 1.0000   | 200  | 0   | 0   |
| `Note`      | 0.9772  | 1.0000    | 1.0000 | 1.0000   | 200  | 0   | 0   |
| `View`      | 0.9435  | 0.9058    | 0.9825 | 0.9426   | 673  | 70  | 12  |

---

### **Overall Interpretation**
We interpret each class metric individually.

1. **TitleBlock**
   - **Average IoU:** 0.9878  
     - Bounding boxes overlap with the ground truth.
   - **Precision:** 100%  
     - No false positives — every predicted `TitleBlock` was correct.
   - **Recall:** 100%  
     - Every ground-truth `TitleBlock` was successfully detected.
   - **F1 Score:** 1
     - The model made no mistakes in identifying positive instances and correctly captured every actual positive case.
   - **Interpretation:**  
     - For this configuration, this model is has no errors on this class.

2. **Note**
   - **Average IoU:** 0.9772  
     - Bounding boxes overlap with the ground truth.
   - **Precision:** 100%  
     - No false positives — every predicted `Note` was correct.
   - **Recall:** 100%  
     - No false negatives — the model found every single `Note` in the dataset.
   - **F1 Score:** 1.000 
     - The model made no mistakes in identifying positive instances and correctly captured every actual positive case.
   - **Interpretation:**  
     - The model is accurate at identifying `Note`s. It not only detects all true instances but also avoids introducing false positives.  

3. **View**
   - **Average IoU:** 0.9435  
     - Slightly less precise compared to `TitleBlock` and `Note`.
   - **Precision:** 90.58%  
     - **70 false positives** - the model occasionally predicts extra bounding boxes where no `View` exists.
   - **Recall:** 98.25%  
     - **12 false negatives** - almost all true `View`s were detected, but a few were missed.
   - **F1 Score:** 0.9426  
     - Noticeably lower than the other classes due to the higher false positive count.
   - **Interpretation:**  
     - The model is sensitive to `View`s, successfully detecting almost all `View`s. However, it's slightly over-predicting, leading to extra detections and reduced precision.
     - There may be:
       - Ambiguous features in the dataset causing confusion.
       - A need for better non-maximum suppression (NMS) tuning.
       - Potential adjustments to `conf_thresh` to filter low-confidence predictions.

### **Summary**
- **TitleBlock and Note classes are near 100%**, showing that the model generalizes well to these components.
- **View detection has room for improvement**, particularly in reducing false positives.
---

## Loss Curve
<p align="center">
  <img src=".\outputs\config5\loss_curve.png" alt="Demo" style="max-width:600px; width:100%;">
</p>

The training and validation loss curves show a strong downward trend in the early epochs, indicating that the model quickly learned effective features and generalized well to unseen data. Around epoch 4, there is a brief spike in both losses, suggesting noise or overfitting. From epoch 6 onward, training loss steadily decreases while validation loss stabilizes, with a small gap forming between the two by epoch 15. This pattern suggests the model has largely converged, with slight overfitting. However, the F1 metrics still show strong performance of the model on the validation set. To strengthen our model, we can train for less epochs or incorporate dropout.

### **Note**
`config1` and `config2` show a lower precision across each class, particularly with the `View` class. This is due to a tighter confidence threshold `conf_thresh: 0.05` and a larger `nms_iou: 0.5`. Changing these values yielded the current results.


## **Next Steps**

1. **Fine-tune Confidence Threshold (`conf_thresh`)**  
   - Increasing the confidence threshold slightly may help reduce false positives for the `View` class.

2. **Improve Non-Maximum Suppression (`nms_iou`)**  
   - Adjust NMS to merge overlapping detections more effectively, especially if multiple predictions are being generated for the same View.

3. **Class-weighted Loss Adjustments**  
   - Introduce higher penalties for false positives in the `View` class to encourage the model to be more conservative.

4. **Epoch Tuning and Dropout**
   - Training for fewer epochs or incorporating dropout might help with model overfitting. 
---

## **Conclusion**
I utilized the Faster R-CNN model with a ResNet50-FPN backbone pretrained on COCO, optimized with AdamW and a dynamic lr_scheduler. I originally had poor results in earlier configurations due to suboptimal threshold and NMS settings, which led to a high number of false positives, especially in the `View` class. After iterating on the hyperparameters, tuning the conf_thresh and nms_iou values, and refining the dataset preprocessing, the model’s performance improved significantly, achieving near-perfect detection for `TitleBlock` and `Note`. While `View` detection still produces some extra bounding boxes, the strong recall shows the model has learned to identify nearly all true `View`s. With additional data augmentation, more aggressive regularization, and further hyperparameter tuning, the model has the potential to close this final performance gap and deliver consistently high precision across all classes.