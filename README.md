# BBC News Text Classifier

**Classifying news articles into five categories with recurrent neural networks — SimpleRNN vs LSTM in Keras, plus a Streamlit prediction UI.**

[Project page](https://meligy45002.github.io/BBC-News-Text-Classifier/) · [Notebook](RNN.ipynb) · [App](app.py)

## Results (notebook outputs)

| Model | Test accuracy | Notes |
| --- | --- | --- |
| SimpleRNN (64 units) | **35.3%** | Struggles to capture long-range context in 200-token articles |
| **LSTM (64 units)** | **80.9%** | Best model; validation accuracy 0.798 after 10 epochs |

Both models share the same pipeline: lowercase the text, factorise the five labels, tokenise with a 10,000-word vocabulary and pad/truncate sequences to 200 tokens. The LSTM has ~49k parameters in its recurrent layer; the SimpleRNN has ~12k.

## Dataset

**BBC News** text dataset (`bbc-text.csv`, 2,225 articles, 5 categories: business, entertainment, politics, sport, tech). The notebook reads a local copy named `bbc-text (1) (1).csv`; download the dataset from Kaggle (<https://www.kaggle.com/datasets/cjavad/bbc-news>) or any mirror and rename it accordingly.

## Repository contents

```text
RNN.ipynb    End-to-end notebook: data loading, tokenisation, SimpleRNN & LSTM training,
             evaluation, confusion matrices (10 epochs, 80/20 train/test split)
app.py       Streamlit UI that loads bbc_lstm_model.keras, tokenizer.pkl and label_encoder.pkl
```

## Run the Streamlit app

The app is a thin UI over the trained LSTM. **The three artefacts it loads are not stored in this repository** (they exceed what was committed), so first train the LSTM in `RNN.ipynb` and export them next to `app.py`:

```python
# after training in RNN.ipynb
lstm_model.save("bbc_lstm_model.keras")
import pickle
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
```

Then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

When an artefact is missing the app stops with a file-not-found error — that is expected until the three files above exist.

## How the notebook works

1. **Preprocess** — lowercase text, factorise labels into integers, build a Keras `Tokenizer` (10,000 words) and pad sequences to length 200.
2. **Split** — 80/20 train/test with a fixed seed.
3. **SimpleRNN** — `Embedding → SimpleRNN(64) → Dropout → Dense(5, softmax)`; test accuracy 35.3%.
4. **LSTM** — `Embedding → LSTM(64) → Dropout → Dense(5, softmax)`; validation accuracy 0.798, test accuracy 80.9%.
5. **Evaluate** — per-class classification reports and confusion matrices for both models.

## Possible improvements

- Start from a pretrained text-embedding or transformer baseline instead of learning embeddings from 1,780 training articles.
- Add early stopping and a validation split for hyperparameter selection.
- Save the trained LSTM, tokenizer and label encoder (or attach a release) so `app.py` runs out of the box.

## Tech stack

`Python` · `TensorFlow / Keras` · `pandas` · `NumPy` · `scikit-learn` · `NLTK` · `Matplotlib` · `Streamlit` · Jupyter

## License

[MIT](LICENSE)
