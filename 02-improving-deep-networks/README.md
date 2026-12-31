# 02 Improving deep networks

**Purpose.** The things that decide whether a deep network trains well: starting weights, regularisation, the optimiser and batch normalisation. Everything is written from scratch in NumPy on small non-medical data (digit images and simulated two-moons points), so I can run many settings and look at them properly.

| Notebook | What it shows | Key result |
|---|---|---|
| [01 Initialisation](01_initialisation.ipynb) | Zeros, small, large, He and Xavier starts on a five-hidden-layer network | He start 96.7% validation; zero and small starts stuck at about 10%; the large start ended in `nan` |
| [02 Regularisation: L2 and dropout](02_regularisation_l2_and_dropout.ipynb) | An oversized network on 100 noisy points | L2 better on 8 of 8 new datasets (+3.1 points of test accuracy on average); dropout gave small, mixed gains |
| [03 Optimisers](03_optimisers.ipynb) | Gradient descent, momentum, RMSprop and Adam, on a ravine and on digits, plus mini-batches and learning rate decay | All four ended within 97.1% to 97.5% validation; Adam reached 91.1% after one epoch, plain gradient descent 76.7% |
| [04 Batch normalisation](04_batch_normalisation.ipynb) | Forward and backward pass written by hand and gradient-checked | Trained at learning rates 1.0 and 3.0 where the plain network failed; best validation 97.6% against 96.5% |

**How to run.** `pip install -r requirements.txt`, then `jupyter lab` and open a notebook from this folder. No GPU and no downloads are needed. The notebooks are saved with their outputs, and each one says what I take from the numbers and what the limits are.
