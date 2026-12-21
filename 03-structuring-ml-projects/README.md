# Structuring machine learning projects

One notebook on the part of a project that is not the model: splitting the data, diagnosing bias and variance, looking at the mistakes, and what happens when the test images are not like the training images.

| Notebook | What it does |
|---|---|
| [01 Bias, variance, error analysis and dataset shift](01_bias_variance_error_analysis_and_dataset_shift.ipynb) | train and dev error, learning curves, error analysis on the digits, a simulated change of scanner, and a threshold chosen with a recall constraint on breast cancer measurements |

It uses the 8x8 digits and the breast cancer measurements that come with scikit-learn. The change of scanner is simulated, and the notebook says so wherever it matters. The notebook is saved with its outputs.
