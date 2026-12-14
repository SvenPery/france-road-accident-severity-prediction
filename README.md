# Predicting the Severity of Road Accidents in France

Supervised binary classification of road accident severity from the French national injury-accident database (BAAC), 2005–2016, with a focus on the year 2005.

> The notebook (code comments, markdown and plots) is written in **French**.

## Objective

Given the documented circumstances of an injury accident (weather, lighting, road layout, vehicles and road users involved), estimate whether the accident is **severe**, meaning that at least one person was killed or hospitalised.

| Target `target_grave` | Definition | Share (2005) |
|---|---|---|
| `0`: minor | every road user is unharmed or slightly injured (`grav` ∈ {1, 4}) | 56.05 % |
| `1`: severe | at least one road user is killed or hospitalised (`grav` ∈ {2, 3}) | 43.95 % |

The prediction is made **per accident** rather than per road user. Severity is aggregated as the worst outcome among everyone involved.

## Results

Test set: 17,346 accidents (20 %, stratified, held out until the final evaluation).

| Model | AUC (CV, train) | AUC (test) |
|---|---|---|
| Baseline: `DummyClassifier(strategy="prior")` | 0.500 | n/a |
| HistGradientBoosting, region only | 0.750 ± 0.008 | n/a |
| HistGradientBoosting, region + département | 0.771 ± 0.006 | n/a |
| **HistGradientBoosting, tuned + tuned threshold** | **0.775 ± 0.006** | **0.778** |

At the decision threshold that maximises F1 on the severe class (**0.322**, selected by cross-validation on the training set only):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Minor (0) | 0.814 | 0.544 | 0.652 |
| Severe (1) | 0.591 | **0.842** | **0.694** |

On the severe class, F1 is 0.694 with the tuned threshold and 0.658 with the default 0.5 threshold. Overall accuracy is 0.675. The notebook also plots the confusion matrix, the ROC curve and the permutation importance of the top 15 features.

## Dataset

**Source:** [Accidents in France from 2005 to 2016](https://www.kaggle.com/datasets/ahmedlahlou/accidents-in-france-from-2005-to-2016) (Kaggle, Ahmed Lahlou). It is derived from the **BAAC** files that police and gendarmerie fill in and the **ONISR** (Observatoire national interministériel de la sécurité routière) publishes.

The dataset covers **injury accidents only**. Accidents with material damage only are not recorded.

| File | Granularity | Rows | Content |
|---|---|---|---|
| `caracteristics.csv` | 1 row / accident | 839,985 | date, time, lighting, weather, collision type, location |
| `places.csv` | 1 row / accident | 839,985 | road category, layout, slope, surface, infrastructure |
| `vehicles.csv` | 1 row / vehicle | 1,433,389 | vehicle category, obstacle hit, impact point, manoeuvre |
| `users.csv` | 1 row / road user | 1,876,005 | role, sex, birth year, safety equipment, **severity `grav`** |
| `holidays.csv` | 1 row / public holiday | 132 | French public holidays |

## Pipeline

The notebook is organised in seven steps.

0. **Loading.** Read the 5 CSV files. `caracteristics.csv` is encoded in `latin-1` and the other files in `utf-8`.
1. **Column removal.** Drop 16 columns that are unusable: mostly missing (GPS, `v2`, `pr`), free text (`adr`), high-cardinality identifiers (`com`, `voie`) or full of impossible values (`larrout`, `lartpc`). Every exclusion is justified in a table.
2. **Data-quality audit, 2005–2016.** Measure the effective missing-value rate per table and year. The BAAC code `0` often hides a "not filled in", so it is analysed explicitly. The audit also tracks the target distribution and yearly volumes. **2005** is selected because it has the most accidents (87,026), its data quality is comparable to other years, and its target distribution is stable.
3. **Target construction.** The user-level `grav` is aggregated into the accident-level binary `target_grave`. The classes are close to balanced (56/44), so no resampling is applied.
4. **Feature engineering (one row per accident).**
   - 1–1 joins (`caracteristics` + `places`) use `validate="one_to_one"`.
   - Day type (`ferie` / `week_end` / `jour_ordinaire`) and time of day (night, morning, afternoon, evening).
   - Age class of the youngest person involved, and a flag for anyone not wearing an available seat belt or helmet.
   - Vehicle counts per type, from 8 groups built out of the `catv` codes.
   - Vehicles and users are **aggregated** rather than joined row by row. This avoids duplicating accidents and leaking data between train and test.
5. **Enrichment.** Grouped binary indicators are built for obstacles (`obs`, `obsm`), impact point (`choc`), manoeuvre (`manv`), trip purpose (`trajet`) and pedestrian location and action (`locp`, `actp`). Users are also counted by sex and the number of pedestrians is added. The result has 87,026 accidents × 75 columns.
6. **Outliers and regions.** Rows with values outside the data dictionary are removed (297 rows). The 100 départements are mapped to 13 metropolitan regions plus `outre_mer`.
7. **Modelling (scikit-learn).**
   - Stratified 80/20 train/test split, `random_state=42`.
   - `Pipeline` = `ColumnTransformer(OrdinalEncoder)` → `HistGradientBoostingClassifier` with native categorical support for the 18 categorical features.
   - Stratified 10-fold CV with AUC is used to choose between region only and region + département. Département is kept.
   - `RandomizedSearchCV` runs 30 iterations with early stopping over `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` and `max_features`. It takes about 15 minutes on a laptop.
   - `TunedThresholdClassifierCV` picks the decision threshold that maximises F1.
   - The final evaluation is run on the held-out test set, followed by permutation importance.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Get the data

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ahmedlahlou/accidents-in-france-from-2005-to-2016). Then put the 5 CSV files in a `datasets/` folder next to the notebook:

```
.
├── AAA_Accidents_en_France.ipynb
├── datasets/
│   ├── caracteristics.csv
│   ├── places.csv
│   ├── vehicles.csv
│   ├── users.csv
│   └── holidays.csv
├── README.md
└── .gitignore
```

The `datasets/` folder is excluded by `.gitignore` because the raw files are large.

With the Kaggle CLI:

```bash
kaggle datasets download -d ahmedlahlou/accidents-in-france-from-2005-to-2016 -p datasets --unzip
```

### 3. Install the dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib scipy scikit-learn jupyter
```

| Package | Minimum version | Reason |
|---|---|---|
| Python | 3.10+ | developed with 3.14 |
| scikit-learn | **1.5** | `TunedThresholdClassifierCV` |
| pandas | 2.x / 3.x | developed with pandas 3 |

### 4. Run

```bash
jupyter notebook AAA_Accidents_en_France.ipynb
```

Run the cells in order. The hyperparameter search in section 7.3 is the slowest part, at about 15 minutes.

## Limitations

- **Single year (2005).** The models are trained on 20-year-old data. Vehicles, regulations and road infrastructure have changed since then, so performance on recent years has not been checked.
- **Codes specific to 2005–2008.** `place` and `secu` are coded differently before 2009.
- **Post-event variables.** Some features, such as impact point, obstacle hit and pedestrian action, describe the accident itself. The model therefore **estimates the severity of an accident that has already happened**. It cannot predict accident risk beforehand.
- **Approximate age.** Age is computed as `2005 − birth year` because the month of birth is not available.
- **Missing safety-equipment data.** When `secu` is unknown or undeterminable, the person is not counted as unprotected, which may slightly underestimate that feature.

## Possible next steps

- Train on a recent year, or validate across years (train on 2005, test on 2015–2016).
- Compare with logistic regression or random forests, and with LightGBM or CatBoost.
- Use SHAP values for per-accident explanations.
- Calibrate the predicted probabilities.

## Acknowledgements

- Data: ONISR / BAAC, distributed on Kaggle by Ahmed Lahlou.
