# Used-Car Price Prediction

An educational project to predict used car prices from vehicle specifications and listing information. The project uses the Kaggle **Vehicle Dataset from CarDekho** and explores data cleaning, missing-value handling, feature engineering, regression pipelines, and model comparison .

> **Current best result:** tuned Support Vector Regression (SVR) with an RBF kernel — test MAE **312,088**, RMSE **1,079,574**, and R² **0.8325**.which are the best results observed so far on the current holdout split, the test set has been used for several model comparisons for exploration.

## Project and dataset

- **Dataset:** [Kaggle — Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- **Original size:** 2,059 rows × 20 columns
- **Target:** `Price`
- **Environment:** Python 3.12, VS Code, pandas, NumPy, scikit-learn, KaggleHub
- **Task:** regression, with a separate classification step to fill missing drivetrain labels

The original fields include make, model, price, year, mileage (`Kilometer`), fuel type, transmission, location, color, owner, seller type, engine and performance specifications, drivetrain, vehicle dimensions, seating capacity, and fuel tank capacity. Price units/currency should be confirmed from the dataset documentation before interpreting or converting monetary values.

## Data inspection and cleaning

The initial exploration used pandas operations such as `head()`, `shape`, `info()`, `describe()`, `dtypes`, `value_counts()`, and missing-value summaries. A `pathlib.Path` object was used to combine the KaggleHub download directory and CSV filename safely, avoiding a missing path separator error.

The original missing-value counts included:

| Column | Missing |
|---|---:|
| Drivetrain | 136 |
| Fuel Tank Capacity | 113 |
| Engine | 80 |
| Max Power | 80 |
| Max Torque | 80 |
| Length, Width, Height, Seating Capacity | 64 each |

Missingness was not entirely independent. All 80 rows with missing engine specifications had `Engine`, `Max Power`, and `Max Torque` missing together. All 64 rows with missing dimension/seating information had `Length`, `Width`, `Height`, and `Seating Capacity` missing together. Sixteen of the 80 engine-specification rows had dimensions available; the other 64 had both groups missing. The affected vehicles appeared somewhat older and had higher mileage at the median, so the rows were retained rather than dropped automatically.

### Parsing specifications into numeric columns

The original `Engine`, `Max Power`, and `Max Torque` fields contained text and units, so they were retained and parsed into separate numeric columns:

| Derived column | Meaning | Original field |
|---|---|---|
| `Engine_cc` | Engine capacity in cc | `Engine` |
| `Max_Power_bhp` | Maximum power in bhp | `Max Power` |
| `Power_RPM` | RPM at maximum power | `Max Power` |
| `Max_Torque_Nm` | Maximum torque in Nm | `Max Torque` |
| `Torque_RPM` | RPM at maximum torque | `Max Torque` |

Power/torque values and RPM were extracted independently. This preserved valid power or torque values when the RPM was missing. In particular, four power records had a valid power number but no RPM. The extracted columns had 80 missing values each, except `Power_RPM`, which had 84.

Original raw text columns were kept for traceability. The modelling feature lists use the parsed numeric replacements instead of the original text versions.

## Drivetrain classification and imputation

There were 1,923 known drivetrain labels and 136 missing labels. The known classes were:

| Drivetrain | Known rows |
|---|---:|
| FWD | 1,330 |
| RWD | 321 |
| AWD | 272 |

A `RandomForestClassifier` was trained in a scikit-learn pipeline. The classifier used make, model, fuel type, and transmission as categorical inputs, together with year, engine/power/torque measurements, dimensions, seating capacity, and fuel tank capacity as numerical inputs. The pipeline used:

- `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(handle_unknown="ignore")` for categorical inputs.
- `StandardScaler` followed by `KNNImputer(n_neighbors=5, weights="distance")` for numerical inputs.
- `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)` for classification.

A stratified 75/25 split of rows with known labels produced **98.75% accuracy** and **97.35% balanced accuracy**. Most errors were confusion between AWD and RWD. The classifier was then used to populate a separate `Drivetrain_filled` column for all 136 missing rows, leaving the original `Drivetrain` column unchanged. The resulting filled column had no missing values.

A confidence-threshold analysis was also explored, but no threshold was adopted because the goal was to fill all missing drivetrain values. The classifier's test performance is evidence about predictions on held-out known examples, it cannot verify the true drivetrain of the 136 originally missing cases. Its classification score also does not directly measure the accuracy of the numerical KNN imputer.

**Leakage precaution for price modelling:** the price split was be made before fitting the drivetrain imputation classifier.For a leakage safe price evaluation, the drivetrain classifier was fitted using known drivetrain labels in the price training partition only, then that fitted classifier was used to fill missing drivetrain values in both the training and test partitions.a globally fitted drivetrain imputer that has already learned from price-test rows wasn't used.

## Price exploration, split, and feature engineering

Price was strongly right-skewed:

- Mean: approximately 1,702,992
- Median: 825,000
- 75th percentile: 1,925,000
- Maximum: 35,000,000
- Skewness: approximately **4.965**
- Skewness after `log1p(Price)`: approximately **0.486**

The price-regression data was split into **80% training and 20% testing**, using `random_state=42`. To keep the target distribution reasonably similar in both partitions, `Price` was divided into ten quantile-based bins with `pd.qcut()` and the bins were passed to `train_test_split(..., stratify=price_bins)`. This stratifies by price range; it does not guarantee that every input feature has the same distribution in both sets.

Two engineered input features were investigated and added to both partitions using the same formulas:

```python
train_df["area"] = train_df["Width"] * train_df["Length"]
test_df["area"]  = test_df["Width"] * test_df["Length"]

train_df["Max"] = train_df["Max_Power_bhp"] * train_df["Max_Torque_Nm"]
test_df["Max"]  = test_df["Max_Power_bhp"] * test_df["Max_Torque_Nm"]
```

`area` is a vehicle-footprint proxy, not the car's true surface area or volume. `Max` is an exploratory combined power/torque feature, not a standard physical performance measure. An additional candidate, `Engine_capacity = Engine_cc * Fuel Tank Capacity`, was considered but not selected because its interpretation was less clear.

A training-set correlation check reported these Pearson correlations with Price:

| Feature | Correlation with Price |
|---|---:|
| `Max` | 0.788 |
| `Max_Power_bhp` | 0.779 |
| `Max_Torque_Nm` | 0.683 |
| `area` | 0.630 |
| `Engine_cc` | 0.629 |
| `Fuel Tank Capacity` | 0.617 |
| `Width` | 0.587 |
| `Length` | 0.580 |

These correlations motivated testing `area` and `Max`; they do not prove that either feature improves predictive performance. Both are derived from existing inputs and may introduce redundancy. Their value should be established by comparing otherwise identical models with and without them.

## Regression preprocessing

The price model used a `ColumnTransformer` with two preprocessing branches:

- **Numerical:** `StandardScaler` followed by `KNNImputer(n_neighbors=5, weights="distance")`.
- **Categorical:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

The numerical inputs included year, kilometer, parsed engine/power/torque measurements, vehicle dimensions, seating capacity, fuel-tank capacity, and the engineered features `area` and `Max`. Categorical inputs included make, model, fuel type, transmission, location, color, owner, seller type, and `Drivetrain_filled`.

Preprocessing was kept inside sklearn pipelines so that imputers, scalers, and encoders are fitted on training data and then applied to test data. Scaling is especially relevant to KNN imputation and SVR, since both use distances. Random Forest itself does not require standardized inputs, but the shared preprocessing pipeline also contained KNN imputation.

## Models and results

All reported test metrics below are on the original Price scale. MAE and RMSE are in the dataset's price units; lower is better. Higher R² is better.

| Model / experiment | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest — original Price | 322,898 | 1,173,314 | 0.8022 |
| Random Forest — log-transformed Price | 317,354 | 1,250,290 | 0.7754 |
| Linear Regression | 609,845 | 1,953,911 | 0.4514 |
| SVR (RBF) — initial settings | 410,454 | 1,780,975 | 0.5442 |
| Random Forest — GridSearchCV | 321,911 | 1,189,524 | 0.7967 |
| Random Forest — RandomizedSearchCV | 320,349 | 1,213,472 | 0.7884 |
| **SVR (RBF) — tuned** | **312,088** | **1,079,574** | **0.8325** |

### Experiment notes

- **Random Forest baseline:** 300 trees, `random_state=42`; the original-target model was the strongest baseline.
- **Log-transformed target:** `TransformedTargetRegressor` with `np.log1p` and `np.expm1` was used to train on log Price and return predictions to the original scale. It slightly reduced MAE but worsened RMSE and R², so it was not a clear overall improvement.
- **Linear Regression:** performed substantially worse than Random Forest and SVR, suggesting that a simple linear relationship did not capture as much of the structure in this dataset.
- **SVR:** used an RBF kernel and a `TransformedTargetRegressor` with `StandardScaler` for the target. This is **target standardization**, not log transformation. The initial settings were `C=1`, `epsilon=0.1`, and `gamma="scale"`.
- **SVR tuning:** `GridSearchCV` used 5-fold shuffled `KFold` cross-validation on the training partition, 36 parameter combinations (180 fits), and negative MAE scoring. The selected settings were `C=10`, `epsilon=0.05`, and `gamma=0.01`. The best cross-validation MAE was approximately **293,160**. The tuned model then achieved the best reported test metrics.
- **Random Forest tuning:** a 5-fold Grid Search tested 36 combinations (180 fits). A Randomized Search tested 40 sampled combinations across 5 folds (200 fits). Neither improved on the original Random Forest across all test metrics; their MAE was marginally lower, while RMSE and R² were worse.

## What was learned

1. An `object` column may contain numeric measurements mixed with units; inspect and parse it before treating it as categorical.
2. Extract related information independently. A missing RPM should not erase a known power or torque value.
3. Investigate missing-value patterns before dropping rows. Missing specifications occurred in structured groups and may identify a different subset of vehicles.
4. Use pipelines to keep imputation, scaling, encoding, and modelling consistent and reduce data leakage.
5. Scale numerical inputs before distance-based methods such as KNN imputation and RBF-SVR.
6. Stratifying a regression split requires converting a continuous target into ranges, for example with quantile bins from `pd.qcut()`.
7. Correlation is useful for exploration, but it is not proof that a feature improves a model.
8. Log-transforming the target changes the training objective toward relative differences; it does not guarantee better MAE or RMSE on the original price scale.
9. Cross-validation estimates performance across multiple training/validation folds. Grid Search tests every specified parameter combination; Randomized Search samples a fixed number of combinations from broader ranges.
10. More tuning does not guarantee better test performance. The original Random Forest remained competitive, while tuned SVR performed best in the current experiments.

## Current status and next steps

### Completed

- [x] Downloaded and loaded the Kaggle dataset.
- [x] Inspected the dataset structure, dtypes, distributions, and missing values.
- [x] Investigated grouped missingness in engine specifications and vehicle dimensions.
- [x] Parsed engine capacity, power, torque, and RPM into numeric features.
- [x] Built and evaluated a drivetrain classifier; created `Drivetrain_filled` for missing labels.
- [x] Explored Price skewness and created a quantile-stratified 80/20 price split.
- [x] Engineered and tested `area` and `Max` features.
- [x] Built numerical/categorical preprocessing pipelines.
- [x] Trained and compared Random Forest, log-target Random Forest, Linear Regression, and RBF-SVR.
- [x] Applied Grid Search and Randomized Search to SVR and Random Forest.

### Next

- [ ] Consider tuning Ridge Regression or other suitable tabular regression models.
- [ ] Avoid further model selection based on repeated test-set results. Use cross-validation within the training data and, for a final unbiased estimate, a fresh holdout set or nested cross-validation.

## Reproducibility notes

Use the same train/test partitions, feature definitions, and evaluation metrics when comparing models. Record the model parameters and random seeds for each experiment. Keep the original raw columns and original `Drivetrain` field; use derived columns such as `Engine_cc`, `Max_Power_bhp`, and `Drivetrain_filled` for modelling rather than overwriting source data.

The reported results describe the current notebook experiments, not a production-ready pricing system. The dataset is relatively small, some categories may be rare, the 136 imputed drivetrain labels are unverified, and the test set has been consulted during model comparison. A final model assessment should address these limitations before deployment or strong generalization claims.
