# 03 Structuring machine learning projects

**Purpose.** The part of a project that is not the model: splitting the data, diagnosing bias and variance, looking at the mistakes, and what happens when the test images are not like the training images.

| Notebook | What it shows | Key result |
|---|---|---|
| [01 Bias, variance, error analysis and dataset shift](01_bias_variance_error_analysis_and_dataset_shift.ipynb) | Train and dev error, learning curves, error analysis on digits, a simulated change of scanner, and a threshold chosen with a recall constraint on breast cancer measurements | Strongly regularised logistic regression: train 0.171, dev 0.175 (bias). 64-unit network: train 0.000, dev 0.025 (variance). Simulated shift: accuracy 0.975 to 0.764; 180 new-condition images brought it to 0.961. Threshold 0.55 chosen on validation gave 3 missed cancers and 4 false alarms on 171 test cases |

**Data.** The 8x8 digits and the breast cancer measurements that come with scikit-learn. The change of scanner is simulated, and the notebook says so wherever it matters. The human error rate used for avoidable bias (1%) is an assumption, not a measurement.

**How to run.** `pip install -r requirements.txt`, then `jupyter lab` and open the notebook. No GPU and no downloads are needed. It is saved with its outputs.
