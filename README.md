# BAF Fraud Analysis and Detection

In this project, we look at bank account opening fraud using the BAF (Bank Account Fraud) dataset. Our goal is to predict whether an application is fraudulent (`fraud_bool = 1`) or legitimate (`fraud_bool = 0`) using supervised and unsupervised machine learning methods.

## Folder Structure

```text
baf-fraud-detection/
├── data/        # Base.csv (not uploaded, see Data section)
├── notebook/    # our Jupyter notebooks
├── reports/     # proposal and final reports and presentations
├── results/     # CSV files with our model results
└── README.md
```

## Data

`Base.csv` has around one million rows and 32 columns, which is too big for GitHub, so it isn't in this repo. It can be downloaded from the BAF dataset suite on Kaggle. Put it in the `data/` folder, since the notebooks read it from `../data/Base.csv`.

Fraud cases make up only a small share of the applications. Because of this, accuracy alone doesn't tell us much, and we mainly compare models on:

- **PR-AUC** (average precision)
- **Recall**, i.e. how much of the fraud gets caught
- **False-positive rate (FPR)**, i.e. how many legitimate applications get flagged

## Notebooks

| Notebook | What it covers |
|---|---|
| `01_dataset_exploration.ipynb` | First look at the data: column types, categorical vs. numerical features, and the class imbalance in `fraud_bool` |
| `BAF Data prep and Logistic Regression.ipynb` | Data cleaning, preprocessing pipeline, and logistic regression models with threshold tuning |
| Model comparison notebook | Side-by-side comparison of all the models we trained |

## Our Approach

**Splitting by month.** The data was split by `month` so that models are always trained on earlier months and tested on later ones, which is closer to how fraud detection works in practice.

| Set | Months |
|---|---|
| Training | 0–3 |
| Validation | 4–5 |
| Test | 6–7 |

**Preprocessing.** Some columns use `-1` to mean a missing value. These were treated as missing and filled with the median from the training data. Categorical columns were one-hot encoded and numerical columns were standardized. Everything was fitted on the training data only, so no information leaks from the validation or test sets.

**Logistic regression.** We started with a basic logistic regression, then tried standardized features and `class_weight="balanced"` to give more weight to fraud cases. The regularization value `C` was tuned on validation PR-AUC, and the decision threshold was picked to get the highest recall while keeping FPR at or below 5%.

**Other models.** Further supervised and unsupervised models are compared in the model comparison notebook.

## How to Run

We used Python 3.10+ with these packages:

```bash
pip install pandas numpy matplotlib "scikit-learn>=1.2" jupyter
```

Open the notebooks from the `notebook/` folder and run the cells from top to bottom. If `Base.csv` isn't found, make sure the notebook is running from inside the `notebook/` folder.

## Results

To be added once the final models are done. Result tables are saved as CSV files in `results/`.

## Contributors

- Abirami Sivakumar ([@abiramikrs](https://github.com/abiramikrs))
- Cylia ([@cyliay](https://github.com/cyliay))
