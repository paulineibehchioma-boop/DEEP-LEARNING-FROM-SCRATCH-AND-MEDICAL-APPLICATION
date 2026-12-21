# Medical Imaging Projects

This section brings together three practical projects in medical-image analysis. I use these notebooks to connect deep-learning concepts with image classification and segmentation tasks.

## Projects

1. **Brain MRI classification** — compares a small CNN, ResNet18 and a fully connected neural network implemented in NumPy for tumour classification.
2. **Chest X-ray lung segmentation** — trains a U-Net to predict lung masks and evaluates the predictions with Dice and Intersection over Union (IoU).
3. **Breast ultrasound analysis** — studies benign/malignant classification, Grad-CAM visualisations and a lesion/background masking experiment.

## How I approach these projects

I document the data preparation, model design, training procedure, evaluation and limitations in each notebook. I also include first-person reflections based on the actual outputs so that the notebooks explain what I tried, what I observed and what I would improve next.

## Important experimental notes

- The MRI and breast-ultrasound runs in the included notebook outputs could not download the pretrained ResNet18 weights. The code therefore fell back to random initialisation. Those particular runs should not be described as successful transfer-learning experiments.
- The MRI and BUSI datasets do not provide patient identifiers in the files used here. Patient-level overlap between splits cannot be ruled out, so reported test metrics may be optimistic.
- The chest X-ray test set contains 38 images. Its high overlap scores should be interpreted in light of this relatively small test sample.
- These are educational research projects, not clinically validated diagnostic systems.

## Running the notebooks

The notebooks were prepared for a Kaggle-style environment. Add the relevant dataset as an input, check the dataset path near the beginning of the notebook, and select a GPU when available. The required Python packages are listed in the repository-level `requirements.txt`.

For the ResNet18 experiments, provide the pretrained weights locally or enable internet access if you want to run a genuine pretrained-weight experiment. Check the notebook output to confirm whether the weights loaded successfully.
