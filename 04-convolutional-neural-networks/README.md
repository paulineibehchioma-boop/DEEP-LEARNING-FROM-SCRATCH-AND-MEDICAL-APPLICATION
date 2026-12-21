# Convolutional neural networks

Four notebooks, written in NumPy, SciPy and scikit-learn, so every step is visible. They are about understanding how the parts work. The datasets are small and not medical (8x8 digits, a photograph of coins, a patch of a retina photograph), and the notebooks say what that means for the results. The notebooks are saved with their outputs.

| Notebook | What it does |
|---|---|
| [01 Convolution, pooling and a small CNN from scratch](01_convolution_pooling_and_a_small_cnn_from_scratch.ipynb) | padding, a vectorised convolution layer with its backward pass, max pooling, a gradient check, a small CNN trained on digits and compared with an MLP and logistic regression |
| [02 Residual connections and vanishing gradients](02_residual_connections_and_vanishing_gradients.ipynb) | plain and residual networks at 5, 20 and 30 layers: gradient sizes per layer, training curves, and why the initialisation has to change |
| [03 IoU, anchor boxes and non-max suppression](03_iou_anchor_boxes_and_non_max_suppression.ipynb) | the post-processing of an object detector from scratch, tested on simulated lesion boxes and on a small sliding-window detector for coins |
| [04 Data augmentation on a small image dataset](04_data_augmentation_on_a_small_image_dataset.ipynb) | shifts, rotations, elastic distortion, brightness, noise and flips, and whether they help (in this experiment they did not) |

For CNNs on real medical images (brain MRI, chest X-ray, breast ultrasound), see the notebooks in `06-medical-imaging-projects`, which are run on Kaggle.
