# 06 Medical imaging projects

**Purpose.** Three small PyTorch projects on real medical images, to connect the earlier NumPy notebooks with classification and segmentation. They are learning projects, not clinically validated systems.

| Notebook | What it shows | Key result (test set, 3 seeds) |
|---|---|---|
| [01 Brain MRI: small CNN and ResNet18](01_brain_mri_small_cnn_vs_transfer_learning.ipynb) | A small CNN, ResNet18 and a NumPy network on 253 MRI slices (51 in the test set) | AUC 0.779 (small CNN), 0.895 and 0.901 (two ResNet18 runs), 0.791 (NumPy network) |
| [02 Chest X-ray lung segmentation with a U-Net](02_chest_xray_lung_segmentation_unet.ipynb) | A U-Net on 138 Montgomery X-rays (38 in the test set) | Mean Dice 0.977 raw, 0.979 after clean-up |
| [03 Breast ultrasound: ResNet18, Grad-CAM and masking](03_breast_ultrasound_transfer_learning_gradcam.ipynb) | Benign against malignant on 647 BUSI images (129 in the test set), with Grad-CAM and a masking check | AUC 0.903, sensitivity 0.722, specificity 0.931 |

**Important notes.**

- In notebooks 01 and 03 the pretrained ResNet18 weights could not be downloaded, so those runs started from random weights. The "pretrained" row in notebook 01 is not a transfer-learning result.
- The MRI and BUSI datasets have no patient IDs, so patient overlap between splits cannot be ruled out and the scores may be too good. The chest X-ray test set has only 38 images.
- In notebook 03 the lesion-only masking check gave an AUC of 0.311, below chance. I treat the Grad-CAM and masking results only as hints.

**How to run.** No data are included. The notebooks were written for Kaggle: add the dataset as an input (brain MRI, Montgomery chest X-ray masks, BUSI), check `DATA_ROOT` near the start, and use a GPU if you have one. The saved outputs show `device: cpu`. You also need `torch` and `torchvision`, which are not in the root `requirements.txt`. To try real pretrained weights, switch Internet on in the Kaggle notebook settings and check the printed message.
