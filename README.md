[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/UcP9Py08)


[LaTex Report](https://www.overleaf.com/project/68d55148d4da193b9416346f)

This project aims to predict if a tweet message used to contain a positive :) or negative :( smiley, by considering only the remaining text.


## Installation

Clone the repository:

```bash
git clone https://github.com/CS-433/project-2-mean_girls.git
cd project-2-mean_girls.git
```

This project uses **Poetry** files to manage Python dependencies.  
Detailed instructions for Poetry installation can be found in this [documentation](docs/Poetry.md).

From the **project root**, create a virtual environment and install the required packages by running:
```bash
poetry config virtualenvs.in-project true
poetry install
```

You can enter the virtual environment by running: 
```bash
poetry shell
```
Or run the commands in the virtual environment without entering the shell:
```bash
poetry run python ...
```
## Dataset

The dataset must be downloaded from the AIcrowd project page:  
https://www.aicrowd.com/challenges/epfl-ml-text-classification/dataset_files

Once downloaded, extract the files into `data/raw/twitter-datasets/`.

The directory should contain:
- `sample_submission.csv`
- `train_pos_full.txt`
- `train_pos.txt`
- `train_neg_full.txt`
- `train_neg.txt`
- `test_data.txt`

There are both full datasets and suitable subsets to use depending on RAM requirements.

The file `sample_submission.csv` is used to show an example of the expected submission format.

The datasets contain one tweet per line. All tweets in `train_pos.txt`and `train_pos_full.txt` used to contain positive smileys, those of `train_neg.txt` and `train_neg_full.txt` a negative smiley.  
Additionally, `test_data.txt` contains 10’000 tweets without any labels, each line numbered by the tweet-id.

All tweets have already been **pre-processed** so that all words (*tokens*) are separated by a single whitespace. Also, the smileys (*labels*) have been removed.



## Project Structure

```text
project-2-mean_girls/
├── README.md
├── pyproject.toml
├── poetry.lock
├── .gitignore
│
├── data/
│   ├── intermediate/
│   └── processed/
│   └── raw/
│
├── docs/
│   └── Poetry.md
│
├── scripts/
│   ├── build_vocab.sh
│   └── cut_vocab.sh
│
├── src/
│   └── tsc/
│       ├── __init__.py
│       ├── run.py
│       ├── train.py
│       │
│       ├── methods/
│       │   ├── __init__.py
│       │   ├── classification.py
│       │   └── regression.py
│       │
│       ├── preprocess/
│       │   ├── __init__.py
│       │   ├── pipeline.py
│       │   └── utils.py
│       │
│       ├── nlp/
│       │   ├── __init__.py
│       │   └── ...
│       │
│       └── utils/
│           ├── __init__.py
│           ├── helpers.py
│           ├── methods.py
│           ├── metrics.py
│           ├── paths.py
│           └── validation_split.py
```

