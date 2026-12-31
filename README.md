# Deep Learning Exercises: From a Single Neuron to Medical Image Models

These are my practice notebooks on deep learning, from one artificial neuron up to convolutional networks, sequence models and attention, plus three small medical-imaging projects in PyTorch. Most of the code is written from scratch in NumPy, and I check every backward pass against a numerical gradient before I train anything. I am a final-year radiography student, so I wanted to understand what happens inside these models rather than only call a library. This is learning work, and it is not a medical device.

> **Short version.** There are 18 notebooks in six folders. In the NumPy notebooks every hand-written gradient matched a numerical check (relative difference around 1e-5 or smaller), and several things I expected to help did not: data augmentation made a small digit classifier slightly worse (0.881 against 0.905 with 100 training images), and extra depth did not improve digit classification. In the three medical-imaging notebooks, a U-Net segmented lungs on 38 test X-rays with a mean Dice of 0.977 (raw) and 0.979 (after clean-up), and a small ResNet18 reached an AUC of about 0.90 on both brain MRI (51 test slices) and breast ultrasound (129 test images). In both classification notebooks the pretrained weights could not be downloaded, so those runs started from random weights. The data are small and the labels may share patients across splits, so these scores are probably too good.

---

## Contents

1. [What I did and why](#what-i-did-and-why)
2. [Repository layout](#repository-layout)
3. [Data and licences](#data-and-licences)
4. [The notebooks](#the-notebooks)
5. [How to run it](#how-to-run-it)
6. [Results: the three medical-imaging notebooks](#results-the-three-medical-imaging-notebooks)
7. [Limitations](#limitations)
8. [Reproducibility](#reproducibility)
9. [Citing, licence and contact](#citing-licence-and-contact)
10. [References](#references)

---

## What I did and why

Deep learning is entering radiology, and I wanted to be able to judge it rather than take it on trust. The topics follow the order of a five-course deep learning specialisation [1], but the code, the experiments and the write-ups are my own. My plan for each topic was:

1. Write the key pieces myself (a neuron, a deep network, batch normalisation, a convolution layer, an RNN and LSTM cell, attention) in NumPy.
2. Check the backward pass against a numerical gradient, so I know the maths is right before I look at any result.
3. Run small experiments on data that is quick to train on (8x8 digits, simulated data, a few photographs), and write down what the numbers show and what they do not.
4. Move to PyTorch and real medical images for three projects: brain MRI, chest X-ray and breast ultrasound.

Each notebook ends with a short "what I take from this" section, and I kept results that did not go my way (for example that augmentation did not help).

---

## Repository layout

```
.
├── README.md
├── requirements.txt                       packages the notebooks import (not pinned; see How to run it)
├── LICENSE
├── .gitignore
├── 01-neural-networks-and-deep-learning/
│   ├── README.md
│   ├── 01_logistic_regression_as_a_neuron.ipynb
│   ├── 02_shallow_network_planar_data.ipynb
│   └── 03_deep_network_from_scratch.ipynb
├── 02-improving-deep-networks/
│   ├── README.md
│   ├── 01_initialisation.ipynb
│   ├── 02_regularisation_l2_and_dropout.ipynb
│   ├── 03_optimisers.ipynb
│   └── 04_batch_normalisation.ipynb
├── 03-structuring-ml-projects/
│   ├── README.md
│   └── 01_bias_variance_error_analysis_and_dataset_shift.ipynb
├── 04-convolutional-neural-networks/
│   ├── README.md
│   ├── 01_convolution_pooling_and_a_small_cnn_from_scratch.ipynb
│   ├── 02_residual_connections_and_vanishing_gradients.ipynb
│   ├── 03_iou_anchor_boxes_and_non_max_suppression.ipynb
│   └── 04_data_augmentation_on_a_small_image_dataset.ipynb
├── 05-sequence-models/
│   ├── README.md
│   ├── 01_rnn_and_lstm_cells_from_scratch.ipynb
│   ├── 02_character_level_language_model.ipynb
│   ├── 03_attention_and_the_transformer_encoder_from_scratch.ipynb
│   └── data/
│       └── shakespeare_sonnets.txt        text used by notebook 02 (94 KB)
└── 06-medical-imaging-projects/
    ├── README.md
    ├── 01_brain_mri_small_cnn_vs_transfer_learning.ipynb
    ├── 02_chest_xray_lung_segmentation_unet.ipynb
    └── 03_breast_ultrasound_transfer_learning_gradcam.ipynb
```

The notebooks are saved with their outputs, so you can read the results without running anything. Each folder has its own short README.

---

## Data and licences

**No medical images are included in this repository.** The only data file is the text of Shakespeare's *Sonnets*.

| Folders | Data | Where it comes from |
|---|---|---|
| 01 to 04 | 8x8 handwritten digits, and breast cancer measurements (folder 03) | Built into scikit-learn (`load_digits`, `load_breast_cancer`). Not medical images. |
| 01, 02, 04, 05 | Simulated data: a two-dimensional "flower", two moons, a heartbeat-like signal, a toy attention task, simulated lesion boxes and a simulated scanner change | Generated by the notebooks. They are there to test code where I know the right answer. |
| 04 | A photograph of coins, and a patch of a retina photograph | Example images that come with scikit-image |
| 05 | Shakespeare's *Sonnets* | `05-sequence-models/data/shakespeare_sonnets.txt`. The notebook describes the text as public domain. |
| 06 | Brain MRI: Kaggle dataset *Brain MRI Images for Brain Tumor Detection* (253 slices) | Not included. Add it as a Kaggle input. |
| 06 | Chest X-ray: Montgomery County set (138 X-rays with lung masks), Kaggle dataset *Chest Xray Masks and Labels* | Not included. Add it as a Kaggle input. [2] |
| 06 | Breast ultrasound: BUSI, Kaggle *Breast Ultrasound Images Dataset* (benign and malignant images with lesion masks) | Not included. Add it as a Kaggle input. [3] |

I have not restated any dataset terms here. I am not a lawyer, so please check the current terms on each dataset's own page before you download, use or share it.

---

## The notebooks

The "key result" column comes from the outputs saved in each notebook. Test sets are small (often 360 images or fewer), so one image can move a score by a fraction of a percentage point.

| Folder | Notebook | What it shows | Key result |
|---|---|---|---|
| 01 | `01_logistic_regression_as_a_neuron` | A single neuron (logistic regression) written from scratch on digits 3 against 8, with loops against vectorised code | 99.07% test accuracy (1 mistake in 108), the same as scikit-learn |
| 01 | `02_shallow_network_planar_data` | One hidden layer can bend a boundary that a straight line cannot | Logistic regression 54% on test; the network 96.5% with 3 hidden units |
| 01 | `03_deep_network_from_scratch` | A network with any number of ReLU layers and a softmax output on the ten digits | 97.5% test accuracy (360 images); the 8-layer network only trained once I lowered the learning rate |
| 02 | `01_initialisation` | How the starting weights decide whether a deep network trains at all | He start 96.7% validation; zeros and small starts stuck at about 10% |
| 02 | `02_regularisation_l2_and_dropout` | Overfitting on 100 noisy points and two ways to reduce it | L2 better on 8 of 8 new datasets, +3.1 points on average; dropout mixed |
| 02 | `03_optimisers` | Gradient descent, momentum, RMSprop and Adam, on a ravine and on digits | All four within 97.1% to 97.5% validation after 30 epochs; Adam reached 91.1% after one epoch against 76.7% for plain gradient descent |
| 02 | `04_batch_normalisation` | Batch norm written by hand, with its gradient check | Trained at learning rates 1.0 and 3.0 where the plain network failed; best validation 97.6% against 96.5% |
| 03 | `01_bias_variance_error_analysis_and_dataset_shift` | Train and dev error, learning curves, error analysis, a simulated scanner change and a recall-constrained threshold | Simulated shift: accuracy fell from 0.975 to 0.764, and 180 new-condition images brought it back to 0.961 |
| 04 | `01_convolution_pooling_and_a_small_cnn_from_scratch` | Padding, a vectorised convolution layer, max pooling and a small CNN | CNN test accuracy 0.964, no better than a 64-unit MLP (0.969) or logistic regression (0.964) |
| 04 | `02_residual_connections_and_vanishing_gradients` | Plain against residual networks at 5, 20 and 30 layers | Plain 30-layer network 0.848 validation against 0.959 at 5 layers; residual networks only worked once the branch weights were scaled (0.957 at 30 layers) |
| 04 | `03_iou_anchor_boxes_and_non_max_suppression` | The clean-up steps of an object detector, on simulated lesion boxes and a coin photograph | My non-max suppression kept the same boxes as OpenCV's in 200 of 200 simulated images |
| 04 | `04_data_augmentation_on_a_small_image_dataset` | Six image transformations and whether they help a small classifier | They did not: 0.905 without against 0.881 with, for 100 training images |
| 05 | `01_rnn_and_lstm_cells_from_scratch` | RNN and LSTM cells with backpropagation through time, on a simulated heartbeat | LSTM test MSE 0.229 against 0.312 for an RNN of the same width (3 seeds) |
| 05 | `02_character_level_language_model` | A plain RNN that predicts the next character of the *Sonnets* | 2.687 bits per character on held-out text, close to a 3-character count model (2.723) |
| 05 | `03_attention_and_the_transformer_encoder_from_scratch` | Positional encoding, masks, multi-head attention and an encoder block, then a small attention layer on a toy task | 100% accuracy with positional encoding, about 33% without |
| 06 | `01_brain_mri_small_cnn_vs_transfer_learning` | A small CNN, ResNet18 and my NumPy network on brain MRI slices | Test AUC 0.779 (small CNN), 0.895 and 0.901 (two ResNet18 runs, both from random weights), 0.791 (NumPy network) |
| 06 | `02_chest_xray_lung_segmentation_unet` | A U-Net that outlines the lungs on chest X-rays | Mean test Dice 0.977, IoU about 0.95 to 0.96 (38 X-rays, 3 seeds) |
| 06 | `03_breast_ultrasound_transfer_learning_gradcam` | ResNet18 on benign against malignant ultrasound, with Grad-CAM and a masking check | Test AUC 0.903, sensitivity 0.722 (129 images, 3 seeds) |

---

## How to run it

```bash
pip install -r requirements.txt
jupyter lab
```

- **Folders 01 to 05** need no GPU and no downloads, apart from the text file already in `05-sequence-models/data/`. I did not record run times for every notebook; the sequence-model README notes about two minutes for the slowest one in folder 05 on a small CPU machine. Open each notebook from its own folder, because notebook 02 in folder 05 reads `data/shakespeare_sonnets.txt` with a relative path.
- **Folder 06** needs PyTorch and torchvision, and the datasets listed above. `requirements.txt` does not list `torch` or `torchvision`, so install them yourself (`pip install torch torchvision`) if you run it outside Kaggle. The notebooks were written for Kaggle: add the dataset as an input, check `DATA_ROOT` near the start of the notebook, and turn on a GPU if you have one. The saved outputs show `device: cpu`, so the numbers below came from a CPU run. A GPU would make them faster.
- Notebooks 01 and 03 in folder 06 try to download ResNet18 weights from the internet. If the download fails, they say so and train from random weights instead (see the next section).

---

## Results: the three medical-imaging notebooks

All numbers come from the outputs saved in the notebooks, on test sets of images the model did not train on. Where I give a spread, it is the mean and standard deviation over three random seeds.

### Brain MRI (253 slices: 155 with a tumour, 98 without)

Split into 151 training, 51 validation and 51 test slices.

| Model | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| Small CNN (60,929 weights) | 0.771 ± 0.033 | 0.860 ± 0.061 | 0.633 ± 0.024 | 0.779 ± 0.022 |
| ResNet18, random start | 0.830 ± 0.061 | 0.968 ± 0.026 | 0.617 ± 0.189 | 0.895 ± 0.034 |
| ResNet18, "pretrained" | 0.843 ± 0.042 | 0.925 ± 0.055 | 0.717 ± 0.047 | 0.901 ± 0.015 |
| Fully connected network (my NumPy code) | 0.771 ± 0.024 | 0.806 ± 0.026 | 0.717 ± 0.024 | 0.791 ± 0.011 |

The "pretrained" row is **not** a transfer-learning result. The saved output shows that the weights could not be downloaded in all three runs, so that row is a second random-start ResNet18 with a different learning rate. The two ResNet18 rows differ only by chance and by that setting. The NumPy network's backward pass matched the numerical gradient (worst relative error 1.2e-07).

### Chest X-ray lung segmentation (Montgomery set, 138 X-rays)

Split into 80 training, 20 validation and 38 test X-rays, shrunk to 128 x 128. The U-Net has 1,943,761 weights.

| Seed | Dice (raw) | IoU (raw) | Dice (after clean-up) | IoU (after clean-up) |
|---|---|---|---|---|
| 0 | 0.975 | 0.953 | 0.978 | 0.957 |
| 1 | 0.976 | 0.954 | 0.978 | 0.957 |
| 2 | 0.978 | 0.958 | 0.980 | 0.961 |

Mean Dice over seeds was 0.977 ± 0.001 raw and 0.979 ± 0.001 after keeping the two largest regions and filling holes. The test set has only 38 images, and the Montgomery X-rays are a clean, fairly easy set, so I would not expect the same overlap on other scanners or on X-rays with disease or devices.

### Breast ultrasound (BUSI: 437 benign, 210 malignant)

Split into 388 training, 130 validation and 129 test images (87 benign and 42 malignant in the test set).

| Measure | Value (3 seeds) |
|---|---|
| Accuracy | 0.863 ± 0.029 |
| Sensitivity (malignant caught) | 0.722 ± 0.062 |
| Specificity | 0.931 ± 0.034 |
| AUC | 0.903 ± 0.012 |

Again the weights could not be downloaded, so this ResNet18 was trained from random weights. Always answering "benign" would give an accuracy of 0.674, so the accuracy is better than that, but the sensitivity of 0.72 means about a quarter of the malignant lesions were missed.

**Grad-CAM** (seed 0 model): on malignant test images, 0.11 of the heat fell inside the lesion, where the lesion covers 0.12 of the image on average, so the heat was not concentrated on the lesion. On benign images only 0.01 fell inside the lesion (the lesion covers 0.07). **Masking check:** with only the lesion visible, the AUC fell to 0.311, below chance level (0.5). With the lesion blacked out, it was 0.734. The network was never trained on cut-out images, so part of this is the shock of an odd picture, and I did not try to explain the below-chance value further. Both checks are only hints about what the network uses.

---

## Limitations

- These are learning exercises. The datasets are small, most of the experiments use 8x8 digits or simulated data, and I did not tune most settings, so none of this says how well these methods would work in a hospital.
- The MRI and ultrasound datasets have no patient IDs, so images from the same patient may be on both sides of the split. The scores are probably too good. For the chest X-rays I believe each X-ray is from a different patient, but I cannot check that from the files.
- I did not do any external validation. Every score is from one dataset and one split design, with three seeds.
- Test sets are small: 38 X-rays, 51 MRI slices, 129 ultrasound images and 360 digits. Differences of a point or two are inside the noise.
- The simulated data (heartbeat, "flower", scanner change, attention toy task) test my code. They say nothing about real patients, real ECGs or real language.
- In the MRI notebook the markdown text says the small CNN has about 100 thousand weights, but the saved output counts 60,929. I trust the printed count.
- This is **not a medical device** and must not be used for clinical decisions.

---

## Reproducibility

- The notebooks fix their random seeds. The three-seed experiments use seeds 0, 1 and 2, and the saved outputs are what I got. A few timings (for example loops against vectorised code) change from run to run.
- The package versions and the exact Python version are not recorded in the notebooks, so I have not listed them, and `requirements.txt` is not pinned. [check: record versions with `pip freeze` when you re-run]
- The saved outputs for folder 06 show `device: cpu`. Results on a GPU may differ slightly.
- The exact Kaggle dataset versions I used are not recorded in the notebooks. The notebooks find the files by searching under `/kaggle/input`.

---

## Citing, licence and contact

If you use this work, please cite it as:

> [IBEH PAULINE CHIOMA]. (2026). *Deep Learning Exercises: From a Single Neuron to Medical Image Models*. [[GitHub repository URL](https://github.com/paulineibehchioma-boop/DEEP-LEARNING-FROM-SCRATCH-AND-MEDICAL-APPLICATION/)].

The code is released under the MIT licence, as in `LICENSE`. That licence covers my code only. The datasets keep their own terms.

**Contact:** [IBEH PAULINE CHIOMA], [paulineibehchioma@gmail.com]

---

## References

1. DeepLearning.AI. *Deep Learning Specialization* (five courses). The order of topics in this repository follows it. <https://www.deeplearning.ai/>
2. Jaeger S, Candemir S, Antani S, et al. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quantitative Imaging in Medicine and Surgery*. 2014;4(6):475-477. (Montgomery County set)
3. Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief*. 2020;28:104863. (BUSI)
4. Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI*. 2015.
5. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*. 2016. (ResNet)
6. Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*. 2017.
