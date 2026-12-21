# 02 Improving deep networks

My notebooks on the things that decide whether a deep network trains well: the starting weights, regularisation, the optimiser and batch normalisation. They are written from scratch in NumPy and use small, non-medical data (digit images and simulated two-moons points), so that I can run many settings and look at them properly.

1. [Initialisation](01_initialisation.ipynb): zeros, small, large, He and Xavier starts on a five-hidden-layer network. The signal size at step zero predicts which ones train. With ReLU, He reaches about 96% on validation, and zero, small and large starts do not train at all.
2. [Regularisation: L2 and dropout](02_regularisation_l2_and_dropout.ipynb): a deliberately oversized network on 100 points. L2 helped on all 8 fresh datasets (+3.1 points of test accuracy on average), and dropout gave small, mixed gains.
3. [Optimisers](03_optimisers.ipynb): gradient descent, momentum, RMSprop and Adam, first on a narrow ravine and then on digits, plus mini-batch sizes and learning rate decay. All four optimisers end up in about the same place, and Adam and momentum get there faster.
4. [Batch normalisation](04_batch_normalisation.ipynb): forward and backward pass written by hand and gradient-checked. It allowed learning rates (1.0 and 3.0) where the plain network diverged, and it rescued a bad start. The final accuracy was only about one point better.

The notebooks are saved with their outputs. In each one I write what I take from the numbers and what the limits are.
