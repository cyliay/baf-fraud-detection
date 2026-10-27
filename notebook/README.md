# BAF Fraud Analysis and Detection

This folder contains the BAF dataset exploration notebook and its logistic-regression classification experiments.

## 1. Folder Structure

```text
baf-fraud-detection/
├── data/
│   └── Base.csv
└── notebook/
    ├── 01_dataset_exploration.ipynb
    └── README.md
```

Keep `Base.csv` in `data/`. The notebook loads it using the relative path `../data/Base.csv`.

## 2. Objective

The notebook explores a bank-application dataset and trains models to predict `fraud_bool`:

- `0`: legitimate application;
- `1`: fraudulent application.

Fraud is rare in this dataset, so the notebook focuses on metrics such as average precision (PR-AUC), recall, and false-positive rate (FPR). It uses `month` for chronological data splits to reduce information leakage between training and validation.

## 3. Prerequisites

- Python 3.10 or later;
- Jupyter Notebook or JupyterLab, or Visual Studio Code with the Python and Jupyter extensions;
- the file `data/Base.csv`.

The notebook uses `pandas`, `numpy`, `matplotlib`, and `scikit-learn`. It uses `OneHotEncoder(sparse_output=False)`, which is available in scikit-learn 1.2 and later.

## 4. Installation on Windows

Open PowerShell in the `baf-fraud-detection` folder, then create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib "scikit-learn>=1.2" jupyter ipykernel
```

If PowerShell prevents environment activation, select `.venv` directly as the Python interpreter and Jupyter kernel in Visual Studio Code. Install packages into the same environment used by the selected kernel.

## 5. Open and Run the Notebook

1. Open the `baf-fraud-detection` folder in Visual Studio Code.
2. Open `notebook/01_dataset_exploration.ipynb`.
3. Use the kernel selector in the upper-right corner to choose the Python environment where you installed the dependencies.
4. Confirm that `data/Base.csv` is present.
5. Run the cells in order, from top to bottom. The first cell reads `../data/Base.csv` relative to the kernel's working directory. If the file is not found, set the working directory to `baf-fraud-detection/notebook`, then rerun the notebook.
6. After restarting the kernel, rerun all cells from the beginning. DataFrames, encoders, and models exist only in memory.

To launch Jupyter from PowerShell with the expected working directory:

```powershell
Set-Location .\notebook
jupyter lab 01_dataset_exploration.ipynb
```

## 6. Notebook Walkthrough

### Step 1 — Load and Inspect the Data

The notebook reads the CSV into `df`, prints its dimensions, displays a preview, and shows column types with `df.info()`. The dataset inspected contains about one million rows and 32 columns, including the target `fraud_bool`.

### Step 2 — Identify Variables

The columns are inspected to distinguish categorical, binary, and numerical variables. `fraud_bool` is the target and should not be treated as an input feature for the model.

### Step 3 — Examine Class Imbalance

The notebook calculates counts and proportions for both values of `fraud_bool`, then plots the distribution. A large difference between the classes is expected, so accuracy alone would not adequately evaluate the detector.

### Step 4 — Create a Basic Chronological Split

The first experiment creates `train_df` from months `0` through `5` and `test_df` from month `6` onward. This split is used for the initial preprocessing and baseline model.

### Step 5 — Handle Missing-Value Codes

Some columns use `-1` to represent a missing value. The notebook identifies these columns, calculates medians on the training data, and replaces `-1` in both the training and test data with those medians. Negative values in `intended_balcon_amount` are also replaced with a median calculated from non-negative training values.

Calculating these statistics on the training data only avoids using test data during preprocessing.

### Step 6 — Encode Categories and Train a Baseline Model

`OneHotEncoder` learns categories from `train_df` only. The `handle_unknown="ignore"` option allows the test data to contain categories not seen during training. The encoded columns are then combined with the numerical columns.

The notebook separates features (`X_train`, `X_test`) from the target (`y_train`, `y_test`), trains an initial logistic regression model, then standardizes the features and trains another version. Standardization helps the optimizer converge when features have different scales.

### Step 7 — Inspect Predictions and Thresholds

The model produces fraud probabilities. The notebook compares multiple thresholds and calculates metrics including recall, precision, and false-positive rate. It also displays plots and a confusion matrix. Choose a decision threshold based on the trade-off between detected fraud and false alarms, rather than overall accuracy alone.

A variation uses `class_weight="balanced"` to give the fraud class more weight during training.

### Step 8 — Prepare a Chronological Validation Split for Tuning

The second experiment starts again from the raw data so preprocessing can be kept in a single pipeline:

- training: months `0` through `3`;
- validation: months `4` and `5`;
- prepared final test set: months `6` and `7`.

This split respects temporal order. The `fraud_bool` and `month` columns are excluded from the features used to train the classifier.

### Step 9 — Build the Preprocessing Pipeline

The pipeline converts missing-value codes to `NaN`, then applies these transformations:

- numerical features: median imputation and standardization;
- categorical features: most-frequent-value imputation and one-hot encoding;
- new categories: ignored by the encoder instead of raising an error.

The pipeline is fitted on the training data and reused on the validation data.

### Step 10 — Tune and Evaluate Logistic Regression

The notebook compares regularization values `C = [0.01, 0.1, 1, 10, 100]` using validation PR-AUC. The final cell trains a configuration with `C=0.01`, calculates the ROC curve, and selects the threshold that maximizes recall while keeping FPR at or below 5%.

The month `6` and `7` test set is prepared in `X_tune_test` and `y_tune_test`, but the current final section does not yet calculate final metrics on this test set. To estimate final performance, train the selected configuration using the permitted training data, then evaluate it once on the test set. Do not use the test set to choose hyperparameters or the threshold.

## 7. Results to Record

When running the notebook, record at least:

- the sizes of the training, validation, and test partitions;
- the fraud rate in each partition;
- validation PR-AUC for each value of `C`;
- recall when FPR is at or below 5%;
- the selected threshold and its corresponding confusion matrix.

Outputs stored in the notebook may come from an earlier run. Rerun the cells to generate results from the current environment and data.

## 8. Troubleshooting

### `FileNotFoundError` for `Base.csv`

The path `../data/Base.csv` depends on the kernel's current working directory. Confirm that the file is at `baf-fraud-detection/data/Base.csv` and run the notebook with `baf-fraud-detection/notebook` as the working directory, or update the path in the loading cell.

### `ModuleNotFoundError: No module named 'sklearn'`

Install scikit-learn in the selected kernel:

```powershell
python -m pip install "scikit-learn>=1.2"
```

### `ModuleNotFoundError: No module named 'matplotlib'`

Install Matplotlib in the same environment:

```powershell
python -m pip install matplotlib
```

If an installation restarts the kernel, rerun the notebook cells from the beginning.

### Logistic Regression Convergence Warning

The first logistic regression may reach its iteration limit. The notebook includes a later experiment using standardized features. Review warnings and metrics before interpreting the results.

### pandas Warning About Text Columns

Depending on the pandas version, selecting `object` columns may produce a warning related to the `str` dtype. The chronological preprocessing section explicitly includes `str` in its selection. This warning alone does not mean model training failed.
