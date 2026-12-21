# 05 Sequence models

Three notebooks on models for sequences: recurrent networks, a language model and attention. Everything is written in NumPy, with the gradients checked against numerical ones, and the notebooks are saved with their outputs.

| Notebook | What it does | Main result |
|---|---|---|
| [01 RNN and LSTM cells from scratch](01_rnn_and_lstm_cells_from_scratch.ipynb) | RNN and LSTM cells with backpropagation through time, gradient clipping, and a prediction task on a **simulated** heartbeat signal | LSTM test MSE 0.229 ± 0.009 against 0.312 ± 0.062 for an RNN of the same width and 0.318 ± 0.030 for an RNN with the same number of weights (3 seeds each) |
| [02 Character-level language model](02_character_level_language_model.ipynb) | A plain RNN that predicts the next character of Shakespeare's *Sonnets*, with sampling at different temperatures | 2.69 bits per character on held-out text, about level with a 3-character count model (2.72). It overfits quickly, so I keep the model with the best validation score |
| [03 Attention and the transformer encoder](03_attention_and_the_transformer_encoder_from_scratch.ipynb) | Positional encoding, masks, scaled dot-product and multi-head attention, an encoder block, and a small attention layer trained on a **simulated** toy task | 100% accuracy with positional encoding, 33% without it (the same as guessing the most common digit) |

## Notes

- The heartbeat in notebook 01 and the toy task in notebook 03 are simulated. They are there to test the code on a problem where I know the right answer. They say nothing about real ECG or real language.
- Notebook 02 needs the text file in `data/shakespeare_sonnets.txt` (Shakespeare's *Sonnets*, public domain). Keep the folder structure as it is, because the notebook reads the file with a relative path.
- Run times are short: notebook 02 takes about two minutes on a small CPU machine, notebook 01 about a minute and a quarter, and notebook 03 much less.
- Random seeds are fixed, so the numbers should match the saved outputs closely.
