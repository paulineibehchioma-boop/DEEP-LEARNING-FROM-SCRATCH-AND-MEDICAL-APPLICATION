# Deep Learning

My notes and code on deep learning, from the basics of a single neuron up to convolutional networks, sequence models and attention. I worked through the five courses of the DeepLearning.AI Deep Learning Specialization, and this repository is what I built from it. I did not copy the course assignments into it. Everything here is my own code and my own write-up.

Most notebooks are written from scratch in NumPy, and every backward pass is checked against a numerical gradient before I train anything. The numbers in the notes come from the outputs saved in each notebook. The data are small and mostly not medical (the 8×8 digits and simulated data), except in the last folder, which uses real medical images.

| Folder | What is in it |
|---|---|
| [01 Neural networks and deep learning](01-neural-networks-and-deep-learning) | logistic regression as one neuron, a shallow network, a deep network from scratch |
| [02 Improving deep networks](02-improving-deep-networks) | initialisation, L2 and dropout, optimisers (momentum, RMSprop, Adam), batch normalisation |
| [03 Structuring machine learning projects](03-structuring-ml-projects) | bias and variance, error analysis, dataset shift, choosing metrics |
| [04 Convolutional neural networks](04-convolutional-neural-networks) | convolution and a small CNN from scratch, residual connections, IoU and non-max suppression, data augmentation |
| [05 Sequence models](05-sequence-models) | RNN and LSTM cells, a character-level language model, attention and the transformer encoder |
| [06 Medical imaging projects](06-medical-imaging-projects) | PyTorch notebooks for Kaggle: brain MRI classification, chest X-ray lung segmentation with a U-Net, breast ultrasound with Grad-CAM |

## Some results from the notebooks

- Vectorised logistic regression was over a hundred times faster than loops, and it matched scikit-learn on the test images.
- A plain 30-layer network trained worse than a 5-layer one (validation accuracy 0.848 against 0.959), and residual connections only fixed that once I scaled the residual branches.
- An LSTM beat an RNN of the same size on a simulated heartbeat signal (test MSE 0.229 against 0.312), and the larger RNN did not catch up.
- Several things did not help, and I kept them in: data augmentation made a small classifier slightly worse (0.881 against 0.905), and extra depth did not improve digit classification.

## Running the notebooks

Folders 01 to 05 run on an ordinary laptop in a few minutes each, with no downloads.

```
pip install -r requirements.txt
jupyter lab
```

The notebooks in folder 06 need a GPU and the datasets, so I run them on Kaggle. The folder's README says which dataset to add to each one.

## Notes on honesty

- The simulated data (the heartbeat, the planar "flower", the simulated scanner change) are there to test code where I know the right answer. They say nothing about real patients.
- The medical notebooks in folder 06 use public datasets without patient IDs, so their scores may be a little too good. Each notebook says so.
- This is learning and research code. It is not a medical device and must not be used for clinical decisions.

## Licence

MIT, see [`LICENSE`](LICENSE).
