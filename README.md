# Customer Churn Prediction using Logistic Regression
Author: SIYA SINGH

Registration Number: 23MIP10030

Application Number: IN26011506

Batch Number: 1A

Email ID: siya.23mip10030@vitbhopal.ac.in


## Objective
To build a Logistic Regression model that predicts whether a telecom customer is likely to churn (leave the company), based on demographic information, account details, and service usage.

## Dataset
Telco Customer Churn Dataset (Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset is **not included** in this repository. Download it from the Kaggle link above and place it as `churn.csv` in the project root before running the notebook.

## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn (`LogisticRegression`, `train_test_split`, `LabelEncoder`, `StandardScaler`, evaluation metrics)

## Methodology
1. **Data Understanding** — Loaded the dataset with Pandas, inspected the first five records, and identified numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`), categorical features (gender, contract type, service subscriptions, etc.), and the target variable (`Churn`). Dropped `customerID` as it's just an identifier.
2. **Data Preprocessing** — Converted `TotalCharges` to numeric (it was stored as text with some blanks), found and imputed missing values (new customers with 0 tenure had no charges yet, so filled with 0), label-encoded binary categorical columns, one-hot encoded multi-category columns, and split the data into 80% training and 20% testing sets (stratified to preserve the churn ratio). Numerical features were scaled with `StandardScaler`.
3. **Model Development** — Trained a `LogisticRegression` model on the training set using all available features, then generated churn predictions on the test set.
4. **Model Evaluation** — Evaluated the model with Accuracy, Precision, Recall, and F1-Score, and visualized performance with a Confusion Matrix.

## Results
| Metric | Value |
|---|---|
| Accuracy | 0.8062 |
| Precision | 0.6593 |
| Recall | 0.5588 |
| F1-Score | 0.6049 |

**Observations:**
1. The model favors precision over recall on the churn class — it correctly avoids false-flagging most loyal customers, but misses a meaningful share of actual churners, since churners are a minority class (~27% of the data).
2. Contract type and tenure are the strongest signals — month-to-month contracts and low tenure push predictions strongly toward churn, while long-term contracts and high tenure push toward retention.
3. Higher monthly charges are associated with increased churn likelihood, suggesting price sensitivity is a real driver, especially when combined with short tenure.

![Confusion Matrix](confusion_matrix.png)

## Conclusion
This project used Logistic Regression to predict customer churn for a telecommunications company based on demographic attributes, account information, and service usage. The model achieved solid overall accuracy (~81%), with contract type, tenure, and monthly charges emerging as the most influential factors — customers on month-to-month contracts with short tenure and higher charges were far more likely to be predicted as churners, while long-tenure customers on annual or two-year contracts were predicted to stay. These findings are consistent with typical telecom churn behavior, where contract flexibility and price sensitivity drive customer attrition.

A key limitation of Logistic Regression for this problem is that it assumes a linear relationship between the log-odds of churn and the input features, and struggles to capture complex, non-linear interactions between variables (for example, how the effect of tenure on churn might differ depending on contract type or service bundle). It also does not handle class imbalance particularly well by default, which can bias predictions toward the majority "No Churn" class and reduce recall on actual churners. Techniques such as class weighting, oversampling (SMOTE), or tree-based ensemble models could improve performance on this dataset.
