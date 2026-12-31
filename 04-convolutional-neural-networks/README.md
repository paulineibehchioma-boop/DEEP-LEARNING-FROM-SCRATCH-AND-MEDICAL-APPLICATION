# 04 Convolutional neural networks

**Purpose.** Understanding how the parts of a convolutional network work, written in NumPy, SciPy and scikit-learn so every step is visible. The datasets are small and not medical (8x8 digits, a photograph of coins, a patch of a retina photograph), and each notebook says what that means for the results.

| Notebook | What it shows | Key result |
|---|---|---|
| [01 Convolution, pooling and a small CNN](01_convolution_pooling_and_a_small_cnn_from_scratch.ipynb) | Padding, a vectorised convolution layer with its backward pass, max pooling, a gradient check, a CNN on digits | CNN test accuracy 0.964, no better than an MLP (0.969) or logistic regression (0.964) |
| [02 Residual connections and vanishing gradients](02_residual_connections_and_vanishing_gradients.ipynb) | Plain and residual networks at 5, 20 and 30 layers | Plain: 0.959, 0.926, 0.848 validation. Residual with scaled branches: 0.956, 0.956, 0.957. Residual with He init failed at 20 and 30 layers |
| [03 IoU, anchor boxes and non-max suppression](03_iou_anchor_boxes_and_non_max_suppression.ipynb) | Detector post-processing from scratch, on simulated lesion boxes and a coin photograph | My NMS matched OpenCV's in 200 of 200 simulated images; the coin detector found all 10 test coins |
| [04 Data augmentation on a small dataset](04_data_augmentation_on_a_small_image_dataset.ipynb) | Shifts, rotations, elastic distortion, brightness, noise and flips | Augmentation did not help: 0.905 without, 0.881 with, for 100 training images |

For CNNs on real medical images, see `06-medical-imaging-projects`.

**How to run.** `pip install -r requirements.txt`, then `jupyter lab` and open a notebook from this folder. Notebook 03 uses OpenCV and scikit-image, which are in `requirements.txt`. No GPU is needed. The notebooks are saved with their outputs.
