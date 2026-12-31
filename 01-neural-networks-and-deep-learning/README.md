# 01 Neural networks and deep learning

**Purpose.** I build the smallest neural networks from scratch in NumPy, check every gradient numerically, and only then train. The data are small and not medical: the 8x8 handwritten digits from scikit-learn, and a simulated two-dimensional "flower".

| Notebook | What it shows | Key result |
|---|---|---|
| [01 Logistic regression as a neuron](01_logistic_regression_as_a_neuron.ipynb) | Loops against vectorised code, the sigmoid, digits 3 against 8, the learning rate | 99.07% test accuracy (1 mistake in 108), the same as scikit-learn |
| [02 A shallow network on planar data](02_shallow_network_planar_data.ipynb) | One hidden layer on data a straight line cannot separate | Logistic regression 54% on test; the network 96.5% with 3 hidden units |
| [03 A deep network from scratch](03_deep_network_from_scratch.ipynb) | Any number of ReLU layers and a softmax output on ten digits | 97.5% test accuracy (360 images); extra depth did not help, and the 8-layer network only trained once the learning rate went from 0.5 to 0.1 |

**Gradient checks.** Worst relative differences were about 1e-8 to 1e-10 in all three notebooks.

**How to run.** `pip install -r requirements.txt`, then `jupyter lab` and open a notebook from this folder. No GPU and no downloads are needed. The notebooks are saved with their outputs. Timings in notebook 01 change a little from run to run.
