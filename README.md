# BAF Fraud Analysis and Detection

In this project, we look at bank account opening fraud using the Bank Account Fraud (BAF) dataset from NeurIPS 2022. Our research question is: **can unsupervised methods compete with supervised models at detecting fraud?** To answer it, we compare two supervised models (logistic regression and random forest) with two unsupervised ones (PCA and GMM).

**Team:** Abirami Sivakumar ([@abiramikrs](https://github.com/abiramikrs)) and Cylia Yacoub ([@cyliay](https://github.com/cyliay))

## Folder Structure

```text
baf-fraud-detection/
├── notebook/        # Jupyter notebooks
├── reports/         # proposal and final reports and presentations
├── results/         # CSV files with the results of every run
│   └── figures/     # charts saved from the notebooks
└── README.md
```

## Data

We use the `Base.csv` file from the [BAF dataset suite on Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). It has 1,000,000 applications and 32 columns, and only 1.1% of them are fraud. The file is too big for GitHub, so it isn't stored here. The notebooks download it automatically with `kagglehub` the first time they run (or use `Base.csv` if it's placed in the `notebook/` folder).

## Notebooks

| Notebook | What it covers |
|---|---|
| `BAF_Data_prep_and_Logistic_Regression.ipynb` | Data exploration and cleaning, preprocessing, and the logistic regression model |
| `BAF_Random_Forest.ipynb` | Random forest, tuned on month 5 to limit overfitting |
| `BAF_PCA.ipynb` | PCA fitted on legitimate applications only, with the rebuild error used as the fraud score |
| `BAF_Model_Comparison.ipynb` | Loads the results of every model and compares them side by side (no training) |

The GMM notebook will be added once it's finished. The comparison notebook picks it up automatically from `results/gmm_all_runs.csv`.

## Our Approach

**Cleaning.** Missing values in this dataset are stored as negative numbers (for example -1), so these were turned into real missing values and later filled with the training median plus a "was missing" flag. `device_fraud_count` is 0 in every row and was dropped. After one-hot encoding the five text columns, each model gets 56 input columns.

**Measuring the models.** Because fraud is so rare, accuracy isn't useful. We use:
- **Recall at 5% FPR:** the share of fraud caught when only 5% of honest applicants are flagged. This is the main measure in the BAF paper.
- **PR-AUC:** how well fraud is ranked above legitimate applications overall. Random guessing scores the fraud rate (about 0.014), so we also report it as "times better than random".

**The 11 runs.** Every model goes through the same runs, so the results can be compared directly:

| Experiment | Runs | Why |
|---|---|---|
| Paper setup | train months 0–5, test months 6–7 | main result, same split as the BAF paper |
| Text columns | drop some or all of the 5 text columns | check whether all of them are needed |
| Rolling test | train on all earlier months, test on each month from 3 to 7 | check that results hold over time |
| Recent vs all | train months 3–5 only | check whether older months still help |
| Random split | random 80/20 | contrast only, to show how ignoring time affects the scores |

## Machine Learning Pipeline

```mermaid
graph TD
    A[BAF Dataset] --> B[Data Cleaning]
    B --> C[Train / Test Split]
    C --> D[Preprocessing]
    D --> E[Supervised Learning]
    D --> F[Unsupervised Learning]
    E --> G[Logistic Regression]
    E --> H[Random Forest]
    F --> I[PCA]
    F --> J[GMM]
    G --> K[Model Evaluation]
    H --> K
    I --> K
    J --> K
    K --> L[Results Comparison]

    style A fill:#334155,color:#fff
    style E fill:#2563eb,color:#fff
    style F fill:#d97706,color:#fff
    style L fill:#059669,color:#fff
```



## How to Run

We used Python 3.10+ with these packages:

```bash
pip install pandas numpy matplotlib "scikit-learn>=1.2" jupyter kagglehub
```

Open the model notebooks from the `notebook/` folder and run them top to bottom. Each one saves its results to `results/`. Run `BAF_Model_Comparison.ipynb` last. The random forest notebook is the slowest; setting `RUN_TUNING = False` skips the tuning and uses the settings picked before.

## Results

Paper setup (train months 0–5, test months 6–7, 2,878 fraud cases in the test months):

| Model | Type | Recall at 5% FPR | Fraud caught | PR-AUC | Times better than random |
|---|---|---|---|---|---|
| Random forest | supervised | 51.4% | 1,479 | 0.168 | 11.9 |
| Logistic regression | supervised | 50.7% | 1,459 | 0.164 | 11.7 |
| PCA | unsupervised | 8.6% | 246 | 0.017 | 1.2 |
| Random guessing | – | about 5% | – | 0.014 | 1.0 |

![Recall at 5% FPR, paper setup](results/figures/comparison_recall_paper_setup.png)

![Recall and PR-AUC by test month](results/figures/comparison_rolling_test.png)

Main findings so far:
- **Supervised models do far better.** PCA is only a little better than random guessing, and this gap holds in all 11 runs. Most fraud in this data looks like a normal application, so a method that only looks for unusual applications misses it.
- **Random forest and logistic regression are effectively tied.** The forest is 20 cases ahead in the paper setup, but logistic regression is ahead in test months 3–6.
- **Only two text columns are needed.** Keeping just `housing_status` and `device_os` gives the same results as all five. Dropping every text column costs the supervised models 186–248 fraud cases.
- **Results are stable over time.** Supervised recall stays around 50–54% in every test month.
- **Older months don't help.** Training on months 3–5 only works as well as using months 0–5.
- **A random split slightly overstates the scores** (about 1 point higher recall), so the time split is the fairer test.

GMM results will be added when that notebook is done. Full results for every run are in `results/`, and the charts for each model (precision-recall curves, top attributes, PCA error histogram) are in `results/figures/`.
