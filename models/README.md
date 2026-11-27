# Trained model

Put the final model files here (they are produced by `src/train.py`):

- `best.pt`: weights of the final model (R2, richer features, 40 epochs; about 30 MB)
- `sp.model`: SentencePiece tokenizer
- `config.json`: model settings (width 256, 3 layers, time compression 2, hand-shape and motion features, no face points, input size 352)

`src/live_translator.py --run models/final` and `src/check_gap.py --run models/final` read these three files.
