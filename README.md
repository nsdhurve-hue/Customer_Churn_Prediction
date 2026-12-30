# Customer Churn Prediction

Some customers leave. This project tries to spot them before they do, so someone has a chance to act.

It uses 7,043 telecom customers, of whom 1,869 (about 27%) left.

## What's here

| File | What it is |
|---|---|
| `Customer_Churn_Prediction.ipynb` | The original notebook: cleaning, charts and four first-pass models |
| `compare_models.py` | A like-for-like re-test of those models |
| `Customer Churn Report.pdf` | The findings, written for reading rather than running |

## The short answer

**Use Logistic Regression with `class_weight="balanced"`.** On customers it had never seen, it caught 298 of 374 leavers (80%). The catch: about half of the people it flags would have stayed anyway.

That suits a cheap follow-up such as an email or a check-in call. If the follow-up is expensive, such as a big discount, think twice.

## The data

The notebook reads `../Datasets/churn_data.csv`, with these columns:

`customerID`, `tenure`, `PhoneService`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn`

The same columns can be cut from IBM's public
[Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) file, which is what the re-test used.

## Running it

```bash
pip install pandas numpy seaborn matplotlib scikit-learn jupyter

jupyter notebook Customer_Churn_Prediction.ipynb
python compare_models.py path/to/churn_data.csv
```

The script also accepts IBM's full file; it only picks up the columns it needs.

## Things to know about the notebook

- **The saved Random Forest F1 (0.0) and confusion matrix are wrong.** Cells were run out of order, so they scored leftover SVC predictions. Use *Restart & Run All* before trusting any output.
- **SVC predicted "No" for everyone** in the saved run because the features weren't scaled.
- **Logistic Regression didn't converge**, for the same reason.
- **The train/test split has no `random_state`**, so scores change on every run.
- `Contract` and `PaymentMethod` are label-encoded, which invents an order. One-hot encoding avoids that.

`compare_models.py` handles the scaling, encoding, convergence and seed. It does not edit your notebook.
It also uses only the seven original features, not the engineered ones, which mostly repeat them.
