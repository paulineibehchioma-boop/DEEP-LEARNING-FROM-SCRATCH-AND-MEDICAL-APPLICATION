# 01 Neural networks and deep learning

My notebooks for the first course of the deep learning material. Everything is written from scratch in NumPy, and every gradient is checked numerically before I train anything. The data are small and not medical: the 8×8 handwritten digits from scikit-learn, and a simulated "flower" in two dimensions.

1. [Logistic regression as a one-neuron network](01_logistic_regression_as_a_neuron.ipynb): loops against vectorised code, the sigmoid, 3s against 8s, and the effect of the learning rate. It matches scikit-learn on the test images (99.1%).
2. [A shallow network on planar data](02_shallow_network_planar_data.ipynb): one hidden layer on data that a straight line cannot separate. Logistic regression gets 54% on test and the network about 96.5% with three or more hidden units.
3. [A deep network from scratch](03_deep_network_from_scratch.ipynb): any number of ReLU layers and a softmax output on the ten digits. About 97% on test. Extra depth did not help, and an 8-layer network only trained once I lowered the learning rate.

The notebooks are saved with their outputs. Timings in the first notebook change a little from run to run.
