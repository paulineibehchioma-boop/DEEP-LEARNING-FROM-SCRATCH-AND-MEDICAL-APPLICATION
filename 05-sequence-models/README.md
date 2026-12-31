# 05 Sequence models

**Purpose.** Recurrent networks, a language model and attention, written in NumPy with every gradient checked against a numerical one.

| Notebook | What it shows | Key result |
|---|---|---|
| [01 RNN and LSTM cells from scratch](01_rnn_and_lstm_cells_from_scratch.ipynb) | Both cells with backpropagation through time, gradient clipping, a **simulated** heartbeat signal | LSTM test MSE 0.229 ± 0.009, against 0.312 ± 0.062 for an RNN of the same width and 0.318 ± 0.030 for an RNN with the same number of weights (3 seeds each) |
| [02 Character-level language model](02_character_level_language_model.ipynb) | A plain RNN that predicts the next character of Shakespeare's *Sonnets*, sampled at three temperatures | 2.687 bits per character on held-out text, close to a 3-character count model (2.723). It overfits quickly, so I keep the best validation epoch |
| [03 Attention and the transformer encoder](03_attention_and_the_transformer_encoder_from_scratch.ipynb) | Positional encoding, masks, multi-head attention, an encoder block, and a small attention layer on a **simulated** toy task | 100% test accuracy with positional encoding, 33.3% to 33.8% without it |

**Notes.**

- The heartbeat and the toy task are simulated, to test code where I know the right answer. They say nothing about real ECGs or real language.
- Notebook 02 reads `data/shakespeare_sonnets.txt` (described in the notebook as public domain) with a relative path, so open it from this folder and keep the folder structure.
- Run times on a small CPU machine are short: notebook 02 about two minutes, notebook 01 about a minute and a quarter, notebook 03 less. Seeds are fixed, so the numbers should match the saved outputs closely.

**How to run.** `pip install -r requirements.txt`, then `jupyter lab`. No GPU is needed.
