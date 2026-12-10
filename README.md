# Customer Churn & Predictive Analytics

![Banner](assets/banner.svg)

Independent case study using 5,000 synthetic subscription customers. Predict churn risk with logistic regression and a stratified holdout set.

## Run
```bash
pip install -r requirements.txt
python analysis.py
python -m unittest discover -s tests
```

Outputs: customer CSV, holdout scores and JSON metrics including ROC AUC, confusion matrix, precision, recall and majority baseline accuracy.

Architecture: synthetic data → stratified split → scaling and logistic regression → holdout evaluation → retention decision framework.

[Business case and limitations](docs/business-case.md). No actual client results or realized savings are claimed. Synthetic performance is not evidence of real-world model accuracy.
