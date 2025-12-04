# DeBERTa

DeBERTa is a modern NLP model used to understand and analyze human language.
It reads text by breaking it into pieces (tokens) and learning how words relate to each other in context, which helps it “understand” meaning. Unlike older models, DeBERTa separates the meaning of a word from its position in a sentence, allowing it to capture subtle nuances more accurately. Thanks to this architecture, it performs extremely well on tasks like sentiment analysis, question answering, or text classification.


## Preprocessing

Split the original dataset into training and validation sets:
```bash
poetry run python -m tsc.preprocess.split_dataset
```
Train and validation sets are created in `data/intermediate/`.


## Training

Tokenize the datasets and fine-tune the DeBERTa transformer:
```bash
poetry run python -m tsc.models.train_deberta
```

This script creates a new folder:  
- `data/processed/deberta_model/`

This folder contains all the files needed to reload the fine-tuned model:
```text
project-2-mean_girls/
├── ...
│
├── data/
│   ├── ...
│   └── processed/
│       ├── ...
│       └── deberta_model/
│           ├── config.json
│           ├── pytorch_model.bin
│           ├── tokenizer.json
│           ├── tokenizer_config.json
│           └── spm.model
```

## Prediction

Generate predictions for `test_data.txt` with the fine-tuned DeBERTa model:
```bash
poetry run python -m tsc.models.predict_deberta
```

This produces a `predictions_deberta.csv` file in the `results/` folder, matching the AIcrowd submission format.