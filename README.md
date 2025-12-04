# Mean-Girls Twitter Sentiment Classification

Predict whether a tweet originally contained a positive :) or negative :( smiley, using only the remaining text.

This project is part of the EPFL CS-433 Machine Learning course.  
Authors: Lilian Noé, Esther Barriol, Sophie Urrea.

The LaTex report is available [here](https://www.overleaf.com/read/svrxwchfssjf#0ccd5f).

[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/UcP9Py08)

## Method

Build a vocabulary of frequent words, compute a word co-occurrence matrix, and train GloVe embeddings from it.
Represent each tweet by the average of its word embeddings, then train a logistic regression classifier on these tweet-level vectors.

## Installation

Clone the repository:

```bash
git clone https://github.com/CS-433/project-2-mean_girls.git
cd project-2-mean_girls.git
```

Install dependecies using [**Poetry**](docs/Poetry.md) from the **project root**:
```bash
poetry config virtualenvs.in-project true
poetry install
```

## Dataset

Download the dataset from AIcrowd:  
https://www.aicrowd.com/challenges/epfl-ml-text-classification/dataset_files

Extract all files into `data/raw/twitter-datasets/`.

The directory must contain:
- `sample_submission.csv`
- `train_pos_full.txt`
- `train_pos.txt`
- `train_neg_full.txt`
- `train_neg.txt`
- `test_data.txt`

Tweets are preprocessed so that each word is separated by a whitespace and labels have been removed.

## Preprocessing

### 1. Build the vocabulary

Generate vocabulary files:
```bash
poetry run python -m tsc.preprocess.vocab.build_vocab
poetry run python -m tsc.preprocess.vocab.cut_vocab
poetry run python -m tsc.preprocess.vocab.pickle_vocab
```
Vocabulary artifacts are created in `data/intermediate/` and `data/processed/`.

### 2. Build the co-occurrence matrix

```bash
poetry run python -m tsc.preprocess.cooc
```
This produces cooc.pkl in `data/processed/`.

### 3. Train GloVe embeddings

```bash
poetry run python -m tsc.nlp.glove_solution
```
Embeddings are saved in `data/processed/`.

## Training

Train the linear classifier on average word embeddings:
```bash
poetry run python -m tsc.train
```
This script outputs:  
- `results/weights.npy`
- `results/bias.npy`

## Prediction

Generate predictions for `test_data.txt`:
```bash
poetry run python -m tsc.predict
```

This produces a `.csv` file in the `results/` folder, matching the AIcrowd submission format.


## Project Structure

```text
project-2-mean_girls/
├── README.md
├── .gitignore
├── poetry.lock
├── pyproject.toml
│
├── data/
│   ├── intermediate/
│   └── processed/
│   └── raw/
│
├── docs/
│   ├── DeBERTa.md
│   └── Poetry.md
│
├── results/
│
├── src/
│   └── tsc/
│       ├── __init__.py
│       ├── predict.py
│       ├── train.py
│       │
│       ├── methods/
│       │   ├── __init__.py
│       │   ├── classification.py
│       │   └── regression.py
│       │
│       ├── models/
│       │   └── deberta/
│       │       ├── __init__.py
│       │       ├── predict_deberta.py
│       │       └── train_deberta.py
│       │
│       ├── nlp/
│       │   ├── __init__.py
│       │   ├── awe.py
│       │   ├── glove_solution.py
│       │   └── glove_template.py
│       │
│       ├── preprocess/
│       │   ├── __init__.py
│       │   ├── cooc.py
│       │   ├── pipeline.py
│       │   ├── split_dataset.py
│       │   ├── utils.py
│       │   ├── validation_split.py
│       │   │
│       │   └── vocab/
│       │       ├── __init__.py
│       │       ├── build_vocab.py
│       │       ├── cut_vocab.py
│       │       └── pickle_vocab.py
│       │
│       │
│       └── utils/
│           ├── __init__.py
│           ├── helpers.py
│           ├── methods.py
│           ├── metrics.py
│           ├── paths.py
│           ├── split_dataset.py
│           └── validation_split.py
```

