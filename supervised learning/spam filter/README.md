# Spam Email Classification with Scikit-Learn

A binary classification project that explores how to distinguish **spam** from **legitimate (ham)** emails using the Apache SpamAssassin public corpus.

The project follows an end-to-end machine-learning workflow: collecting and parsing raw emails, exploring the data, preparing text, engineering interpretable features, tuning three classifiers, and evaluating their performance across different classification thresholds.

This project was developed while studying the classification chapter of *Machine Learning with PyTorch and Scikit-Learn*. The focus was not only on getting a good score, but also on understanding the data, the features, the models, and the mistakes they make.

## Project at a glance

| Item | Details |
|---|---|
| Task | Binary email classification: spam vs. ham |
| Dataset | Apache SpamAssassin Public Corpus |
| Emails | 3,046 |
| Ham | 1,650 |
| Spam | 1,396 |
| Engineered input features | 10 |
| Models | Random Forest, SVM, Histogram-based Gradient Boosting |
| Model selection | 10-fold stratified cross-validation with GridSearchCV |
| Final test set | 610 emails (20%) |
| Best model | Random Forest |
| Best model test accuracy | **94.75%** |
| Best model test F1-score | **94.33%** |
| Best model test ROC-AUC | **0.9896** |

**Main notebook:** `classifier(1).ipynb`

## Dataset

The project uses three collections from the SpamAssassin public corpus:

| Corpus | Label | Emails |
|---|---|---:|
| `easy_ham_2` | Ham | 1,400 |
| `hard_ham` | Ham | 250 |
| `spam_2` | Spam | 1,396 |
| **Total** |  | **3,046** |

The dataset contains approximately **54.2% ham** and **45.8% spam**, so the two classes are reasonably balanced.

The notebook downloads the compressed archives when they are not already available, extracts them, and parses the email files. For each email, it records information such as the sender, subject, plain-text body, HTML body, and raw email content. 

### Handling email content

Real email data is not always stored as clean plain text. Messages can be multipart, HTML-only, contain attachments, or declare unusual character encodings.

The notebook handles these cases by:
- Extracting plain-text and HTML parts separately.
- Skipping attachments.
- Falling back to UTF-8 when an email declares an encoding Python does not recognize.
- Creating one `effective_text` field, preferring the plain-text body and extracting readable text from HTML when plain text is unavailable.

After this process, **3,031 emails had readable body text and 15 did not**. All 15 emails without readable body text were spam.they were kept in the dataset because their subjects were still available and could contribute to subject-based features.

## Workflow

The notebook follows these main steps:

1. **Collect and parse the emails** – download and extract the three SpamAssassin collections, then parse their content and headers.
2. **Inspect the dataset** – check the class distribution, corpus sizes, email content, and messages without readable bodies.
3. **Prepare text** – create a consistent body-text field using plain text when available and HTML text as a fallback.
4. **Explore vocabulary** – tokenize messages and compare common words in spam and ham.
5. **Split the data** – create an 80/20 train-test split, stratified by corpus, with `random_state=42`.
6. **Select a spam-associated vocabulary** – rank words using the training split and select 50 words for the word-based features.
7. **Engineer numerical features** – describe each email through ten values based on its subject, body, HTML structure, punctuation, and headers.
8. **Explore the features** – inspect missing values, compare distributions, and calculate correlations with the target.
9. **Train and tune models** – use 10-fold stratified cross-validation and grid search to compare three classifiers.
10. **Evaluate the best model** – assess the selected model on the held-out test set and inspect its mistakes.
11. **Compare classification thresholds** – plot ROC and Precision–Recall curves for all three models using their test-set probabilities.

## Feature engineering

Rather than using only raw text, the project creates ten interpretable numerical features.

| Feature | What it measures |
|---|---|
| `top50_body_ratio` | Proportion of body tokens that belong to the 50 selected spam-associated words |
| `top50_subj_ratio` | Proportion of subject tokens that belong to the same selected vocabulary |
| `is_html_only` | Whether the email has an HTML part but no plain-text body |
| `html_tag_ratio` | Number of HTML opening tags relative to the number of body tokens |
| `link_ratio` | Number of detected HTML links and plain-text URLs relative to body-token count |
| `uppercase_ratio` | Proportion of uppercase letters among all alphabetic body characters |
| `exclamation_ratio` | Number of `!` characters relative to the total number of body characters |
| `dollar_ratio` | Number of `$` characters relative to the total number of body characters |
| `received_hops` | Number of `Received` headers in the raw email |
| `reply_to_same_domain` | Whether the `Reply-To` domain matches the sender's domain; a missing `Reply-To` is treated as a match |

The exclamation-mark and dollar-sign ratios are separate features.they may represent different email patterns, so the project measures them independently.

for an email with no readable body, body-based ratios are set to zero. The subject is processed separately, so an empty body does not prevent the subject from contributing to the classification.

### Vocabulary selection

The notebook ranks words by their average share of tokens in spam and ham emails. It first considers the 200 strongest candidates for each class, then prioritizes spam-associated words and selects the top 50.

The selected vocabulary is learned from the **training split**, not the held-out test set. Some examples from the selected vocabulary include `click`, `font`, `remove`, `credit`, `receive`, `unsubscribe`, `money`, `offer`, and `online`.

## Feature exploration

The ten features were checked for missing values before model training. The training feature set contained **zero missing values**.

A few differences in the training data were especially noticeable:

- The mean `top50_body_ratio` was **0.0800 for spam** and **0.0138 for ham**.
- **45.79% of spam** emails were marked HTML-only, compared with **7.58% of ham** emails.
- The mean `exclamation_ratio` was **0.0033 for spam** and **0.0005 for ham**.
- The mean `uppercase_ratio` was **0.1258 for spam** and **0.0611 for ham**.
- Spam emails had fewer `Received` headers on average in this dataset: **4.24**, compared with **6.29** for ham.

The strongest positive correlations with the spam label in the training data were:
- `top50_body_ratio`: **0.6248**
- `is_html_only`: **0.4392**
- `exclamation_ratio`: **0.4275**
- `uppercase_ratio`: **0.3478**
- `top50_subj_ratio`: **0.3244**

`received_hops` had a negative correlation of **-0.4245** with the spam label. These are associations in this dataset, not proof that any individual feature causes an email to be spam.

## Models and hyperparameter tuning

All three models use the same ten engineered features and the same training/test split. Hyperparameters are selected using **10-fold StratifiedKFold cross-validation** with F1-score as the grid-search scoring metric.

### 1. Random Forest

An ensemble of decision trees. The grid search tests:
- `n_estimators`: 100 or 200
- `max_depth`: `None`, 10, or 20
- `min_samples_split`: 2 or 5
- `min_samples_leaf`: 1 or 2

**Best cross-validation F1-score: 0.9472**

Best parameters:
```python
{
    "max_depth": None,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "n_estimators": 200
}
```

### 2. Support Vector Machine (SVM)

A margin-based classifier. The model compares linear and RBF kernels, several values of `C`, and (for the RBF kernel) different values of `gamma`.

A `StandardScaler` is included in the SVM pipeline because SVM is sensitive to differences in feature scales.

**Best cross-validation F1-score: 0.9286**

Best configuration: RBF kernel, `C=10`, `gamma="scale"`.

### 3. Histogram-based Gradient Boosting

An ensemble that builds decision trees sequentially. The grid search tests:
- `learning_rate`: 0.05 or 0.1
- `max_leaf_nodes`: 15 or 31
- `min_samples_leaf`: 10 or 20

**Best cross-validation F1-score: 0.9458**

Best configuration: `learning_rate=0.1`, `max_leaf_nodes=31`, `min_samples_leaf=10`.

### Cross-validation comparison

| Model | Best cross-validation F1 |
|---|---:|
| Random Forest | **0.9472** |
| Histogram-based Gradient Boosting | 0.9458 |
| SVM | 0.9286 |

Random Forest achieved the highest cross-validation F1-score, with Histogram-based Gradient Boosting very close behind.

## Final test-set results

The best cross-validation model, Random Forest, was evaluated on the held-out test set of **610 emails** (330 ham and 280 spam).

| Metric | Test score |
|---|---:|
| Accuracy | **0.9475** |
| Precision (spam) | **0.9366** |
| Recall (spam) | **0.9500** |
| F1-score (spam) | **0.9433** |
| ROC-AUC | **0.9896** |

The classification report also showed:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Ham | 0.9571 | 0.9455 | 0.9512 | 330 |
| Spam | 0.9366 | 0.9500 | 0.9433 | 280 |

### Confusion matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 312 | 18 |
| Spam | 14 | 266 |

In other words:
- **312 ham emails** were correctly classified as ham.
- **18 ham emails** were incorrectly flagged as spam.
- **266 spam emails** were correctly detected.
- **14 spam emails** were missed and classified as ham.

## Looking more closely at `hard_ham`

in the notebook i also break down Random Forest's test predictions by original corpus. This is useful because `hard_ham` contains legitimate emails that can be more difficult to distinguish from spam.

| Corpus | Test emails | False positives | Missed spam |
|---|---:|---:|---:|
| `easy_ham_2` | 280 | 6 | 0 |
| `hard_ham` | 50 | 12 | 0 |
| `spam_2` | 280 | 0 | 14 |

The model correctly identified **274 of 280 `easy_ham_2` emails**, but only **38 of 50 `hard_ham` emails**. This shows that most false positives came from the hard-ham subset.

which shows that the overall score is strong, but the corpus breakdown reveals where the classifier struggles.

## ROC and Precision–Recall curves

The notebook generates both curves for **all three models**, using their predicted spam probabilities on the same held-out test set.

The plotted results are:

| Model | ROC-AUC (curve) | Average Precision (curve) |
|---|---:|---:|
| Random Forest | **0.990** | **0.988** |
| SVM | 0.976 | 0.973 |
| Histogram-based Gradient Boosting | 0.989 | **0.988** |

The curve legend values are displayed to three decimal places.

- **ROC curve:** plots true-positive rate against false-positive rate at different classification thresholds. Curves closer to the top-left are generally better.
- **Precision–Recall curve:** shows how precision changes as recall changes at different thresholds. This is especially useful when false positives (legitimate emails incorrectly marked as spam) matter.

The curves show that Random Forest and Histogram-based Gradient Boosting are very close in their overall ranking performance, while SVM is somewhat behind on this test set.

Changing the classification threshold changes the balance between catching spam and avoiding false positives:
- Lower thresholds generally classify more emails as spam, often increasing recall while reducing precision.
- Higher thresholds generally make spam predictions more conservative, often increasing precision while reducing recall.

The notebook compares the full curves; it does not claim that one particular threshold is optimal for every spam-filtering use case.

## What I learned

- **Real-world data needs careful handling.** Emails can be multipart, HTML-only, contain attachments, or use unusual character encodings.
- **Text preprocessing matters.** Creating one readable body-text field makes later analysis much easier.
- **Subjects still matter when bodies are empty.** The 15 emails without readable body text were retained, and their subjects could still contribute to the model.
- **Feature engineering makes email patterns measurable.** Word ratios, HTML structure, links, punctuation, and email headers provide different kinds of information.
- **Models need different preparation.** SVM uses scaling, while the tree-based models do not require it.
- **Cross-validation is useful for model selection.** It gives a more reliable comparison than relying on a single training/validation split.
- **Accuracy alone is not enough.** Precision, recall, F1-score, ROC-AUC, the confusion matrix, and per corpus errors each tell a different part of the story.
- **Thresholds matter.** A probability score can be converted into a class prediction at different thresholds, changing the precision–recall trade-off.

## Running the project

### Requirements

The notebook uses Python and these main libraries:
- pandas
- Matplotlib
- scikit-learn

Email parsing, archive handling, URL downloading, regular expressions, and HTML parsing use Python's standard library.

Install the main dependencies with:

```bash
pip install pandas matplotlib scikit-learn jupyter
```

### Run the notebook

1. Clone or download the repository.
2. Open `classifier.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
3. Run the cells from top to bottom.
4. The notebook downloads and extracts the SpamAssassin archives if they are not already present.
5. Review the exploration, feature analysis, model comparison, evaluation metrics, and plots.

The first run requires an internet connection to download the dataset archives. The notebook stores the downloaded archives and extracted files locally.

## Limitations and future improvements

- **Hand-engineered features:** The ten features are interpretable, but they do not capture every detail of email language and context.
- **Cross-validation feature-selection caveat:** The top 50 vocabulary is selected from the full training split before the 10 fold grid search. The held out test set is kept separate, but the cross-validation scores may be mildly optimistic because each validation fold's text contributed to the vocabulary selection. A stricter next step would put vocabulary selection and feature extraction inside a scikit-learn pipeline so each fold learns them only from its own training portion.
- **Threshold selection:** The ROC and Precision–Recall curves are useful for comparing models. A final operating threshold should be selected using validation or out-of-fold predictions, rather than repeatedly tuning against the held-out test set.

## Dataset and learning reference

- Dataset: [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- Learning reference: *Machine Learning with PyTorch and Scikit-Learn*
