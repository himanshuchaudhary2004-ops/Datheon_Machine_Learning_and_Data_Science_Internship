# Task 1 — Multi-Class Benchmark Classification Pipeline (Iris)

## Objective
Build and evaluate two supervised multi-class classification models on the Iris dataset: Logistic Regression and Decision Tree.

## Dataset
`iris_dataset.csv` contains 150 observations, four numeric features, and three target classes (`setosa`, `versicolor`, and `virginica`).

Features:
- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`

Target: `species`

## Workflow
1. Load the CSV with Pandas and inspect the data.
2. Explore feature distributions and class relationships using plots, including a Seaborn pairplot.
3. Split the data into training (80%) and testing (20%) subsets using a stratified split and `random_state=42`.
4. Standardise features with `StandardScaler` inside scikit-learn pipelines. The scaler is fitted on training data only to avoid data leakage.
5. Train Logistic Regression and Decision Tree classifiers.
6. Evaluate both models using accuracy, macro/weighted precision, recall, F1-score, classification reports, and confusion matrices.
7. Visualise decision boundaries using selected feature pairs.

## Results
On the fixed 30-observation test set (`random_state=42`), both models achieved:

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 93.33% | 93.33% |
| Macro precision | 93.33% | 93.33% |
| Macro recall | 93.33% | 93.33% |
| Macro F1-score | 93.33% | 93.33% |

Both models correctly classified 28 of the 30 test observations. These results describe this single stratified split and should not be interpreted as a guarantee of performance on every split or on new datasets.

## Files
- `Iris_Classification_Pipeline.ipynb` — complete executable notebook, including code, outputs, and visualisations.
- `iris_dataset.csv` — dataset used by the notebook.
- `model_comparison_metrics.csv` — aggregate metric comparison.
- `logistic_regression_classification_report.csv` — class-wise Logistic Regression report.
- `decision_tree_classification_report.csv` — class-wise Decision Tree report.
- `requirements.txt` — Python package dependencies.

## Run the project
1. Download or clone this repository.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open the notebook in Jupyter:

   ```bash
   jupyter notebook Iris_Classification_Pipeline.ipynb
   ```

4. Run all cells. Keep `iris_dataset.csv` in the same directory as the notebook.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.
