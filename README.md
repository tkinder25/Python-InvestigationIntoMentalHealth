Investigation into a [Mental Health dataset from Kaggle](https://www.kaggle.com/datasets/sumansharmadataworld/depression-surveydataset-for-analysis). The goal of the investigation is to predict the likelihood of depression in subjects.

# Overview 
The challenge on Kaggle was to predict depression in subjects from a simulated dataset. The dataset consists of 20 features, with the TARGET variable being "Depression". The simulated dataset was of size (237,056, 20). After examining the original dataset, I determined that it would be unsuitable for this project due to the extreme artifacting and uncleanliness. However, it would be fantastic to continue this project on the simulated dataset in the future. Luckily, the Kaggle challenge contained a link to the original dataset, which is what the majority of this project covers. The first step was to visualize the data, before and after manual imputation, in order to get a feel for what variables should be removed or focused on. XGBoost was then used to predict if the subject had depression or not. The tuned XGBoost model achieved 97.7% accuracy and 89.5% recall on the held-out test split. Compared to the leaderboard of the simulated dataset (The original dataset did not offer a leaderboard), the average accuracy of their models was 94.17%, with their best XGBoost model having an accuracy of 94.03%.

# Data
The simulated dataset (237,056, 20) had extreme amounts of data artifacts, primarily feature entries in the wrong columns, and tons of missing values. Due to the extremely poor quality of the data, I elected to use the [original Dataset](https://www.kaggle.com/datasets/sumansharmadataworld/depression-surveydataset-for-analysis) for this investigation. The original dataset was of size (2,556, 19) and contained all the simulated dataset's features excluding the ID feature. Depression has 455 "Yes" values and 2,101 "No" values.

### Data dictionary

| Column | Data type | Role |
|---|---|---|
| Name | Identifier (text) | Excluded from model features |
| Gender | Categorical | Feature |
| Age | Numeric | Feature |
| City | Categorical | Feature |
| Working Professional or Student | Categorical | Feature |
| Profession | Categorical | Feature |
| Academic Pressure | Ordinal | Feature |
| Work Pressure | Ordinal | Feature |
| CGPA | Numeric | Feature |
| Study Satisfaction | Ordinal | Feature |
| Job Satisfaction | Ordinal | Feature |
| Sleep Duration | Categorical | Feature |
| Dietary Habits | Categorical | Feature |
| Degree | Categorical | Feature |
| Have you ever had suicidal thoughts? | Categorical (yes/no) | Feature |
| Work/Study Hours | Numeric | Feature |
| Financial Stress | Ordinal | Feature |
| Family History of Mental Illness | Categorical (yes/no) | Feature |
| Depression | Binary categorical (yes/no) | Target |

# Visualization Notes and Preprocessing

## Visualization Findings

The numeric pairplot shows substantial overlap between depression labels for Age and CGPA. The plot alone does not establish a predictive relationship.

![Pairplot of Age, CGPA, and Work/Study Hours, colored by depression label](README_assets/numeric_pairplot.png)

The histograms show that the features do not all follow normal distributions. CGPA and some ordinal features have large spikes at zero; these include values introduced during earlier manual imputation and should not be interpreted as genuine measurements.

![Histograms of numeric and ordinal features](README_assets/feature_distributions.png)

The correlation heatmap shows moderate associations between Depression and Academic Pressure (0.50), Age (-0.49), and CGPA (0.41). Correlation describes association, not causation.

![Correlation heatmap for numeric and ordinal features](README_assets/correlation_heatmap.png)

## Preprocessing

The data was split into a stratified 75/25 train-test split and preprocessed with pipelines. Numeric missing values were imputed with the median, scaled with `StandardScaler`, and accompanied by missing-value indicators. Categorical missing values were imputed with `"Missing"` and one-hot encoded.

# Training and performance comparison
Three models were compared using the same held-out split: a majority-class dummy classifier, a baseline XGBoost model, and an XGBoost model tuned over regularization values, learning rates, tree depths, and number of estimators.

All three models were evaluated on the same test split (639 rows). Recall and F1 refer to the positive class (`Depression = Yes`).

| Model | Configuration | Test ROC-AUC | Test accuracy | Depression recall | Depression F1 |
|---|---|---:|---:|---:|---:|
| Dummy classifier | Always predicts the majority class | 0.500 | 0.822 | 0.000 | 0.000 |
| Baseline XGBoost | 100 trees, depth 6, learning rate 0.3 | 0.990 | 0.962 | 0.851 | 0.890 |
| Tuned XGBoost | 200 trees, depth 2, learning rate 0.3, `reg_alpha` 0.0032, `reg_lambda` 1.0 | 0.994 | 0.977 | 0.895 | 0.932 |

### Tuned XGBoost ROC Curve

![ROC curve for the tuned XGBoost model, with test ROC-AUC of 0.994](README_assets/roc_curve.png)

The test split has been used during several model comparisons, so treat these test scores as exploratory.

# Conclusion

The tuned XGBoost model performed best on the held-out split, reaching a ROC-AUC of 0.994, accuracy of 0.977, recall of 0.895, and F1 of 0.932. This is a strong result for distinguishing the dataset's depression labels, but the dataset is small, and the model has not been externally or clinically validated. Treat it as an exploratory analysis, not a diagnostic tool.

- The same test split was examined during multiple model comparisons, so it is no longer a fully independent final evaluation. The reported test scores may be optimistic; further testing on different splits may be a good idea.
- `Have you ever had suicidal thoughts ?` may be a proxy for depression or may have been recorded at the same time as, or after, the target. If this feature was not recorded at the same time or is confirmed to be a proxy for depression by the dataset provider, it would be a good idea to drop it. 
- What I would do next for this project is to figure out a method to clean the original dataset in a manner such that this model can be adapted to the original dataset. 

# Use of this project for yourself

To use this project repo for yourself, you must have a DATA folder inside your cloned repository that contains the original dataset. The initialExploration file contains the code that led to the decision to use the original dataset over the simulated one, so that file requires the [simulated dataset](https://www.kaggle.com/competitions/playground-series-s4e11/data). Simply running the PreProTraining notebook should reproduce my results if the file structure is correct. 

Requirements. txt contains all the required libraries for this project. (pip install -r requirements.txt)

- File Overview 

InitialExploration: Initial check of the simulated dataset that led to the conclusion that the original dataset would be used. 

Visualization: Visualizations of the dataset that led to decisions on how to preprocess the data.

PreProTraining: Contains the code for preprocessing the data, training, and testing the models. (Note: it took about 12 minutes for the file to run on a JupyterLab kernel)

helperFunctions: Contains helper functions used across the notebooks.

Results.csv: The results output by the model.

