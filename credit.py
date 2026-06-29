
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import numpy as np

data=pd.read_csv('loan_data.csv')
data['debt_to_income'] = data['total_debt_outstanding'] / data['income']
data['payment_to_income'] = data['loan_amt_outstanding'] / data['income']
X = data.drop(columns=['default','customer_id'])
y = data['default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler=StandardScaler()
X_test_raw = X_test.copy() 
X_train_raw=X_train.copy()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model_lr = LogisticRegression().fit(X_train, y_train)
model_dt = DecisionTreeClassifier().fit(X_train_raw, y_train)  
model_xgb = XGBClassifier().fit(X_train_raw, y_train) 


for name, model, X_eval in [('Logistic', model_lr, X_test), 
                        ('Decision Tree', model_dt, X_test_raw),
                        ('XGBoost', model_xgb, X_test_raw)]:
    y_pred_proba = model.predict_proba(X_eval)
    y_pred = model.predict(X_eval)
    default_probabilities = y_pred_proba[:, 1]
    # print(name,default_probabilities)

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, default_probabilities)

    print(f"\n--- {name} Model ---")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
   

def expected_loss(credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score,model_choice='logistic'):
    debt_to_income = total_debt_outstanding / income
    payment_to_income = loan_amt_outstanding / income

    X_new = pd.DataFrame([[credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score,debt_to_income, payment_to_income]], columns=X.columns)
    if model_choice == 'logistic':
        use_model = model_lr
        X_input = scaler.transform(X_new)
    elif model_choice == 'decision_tree':
        use_model = model_dt
        X_input = X_new
    elif model_choice == 'xgb':
        use_model = model_xgb
        X_input = X_new
    else:
        print("Invalid model choice!")
        return None
    
    Y_new=use_model.predict_proba(X_input)
    y_pred_new=use_model.predict(X_input)
    default_probabilities_new = Y_new[:, 1]

    Expected_Loss = default_probabilities_new * 0.90 *loan_amt_outstanding
    print(f"\nModel: {model_choice}")
    print(f"Probability of Default: {default_probabilities_new[0]:.4f}")
    print(f"Expected Loss: ${Expected_Loss[0]:.2f}")
    return Expected_Loss



print("\n--- Expected Loss Calculator ---")
credit_lines_outstanding = float(input("Enter credit lines outstanding: "))
loan_amt_outstanding = float(input("Enter loan amount outstanding: "))
total_debt_outstanding = float(input("Enter total debt outstanding: "))
income = float(input("Enter income: "))
years_employed = float(input("Enter years employed: "))
fico_score = float(input("Enter FICO score: "))
model_choice = input("Enter model choice (logistic/decision_tree/xgb): ").strip()

expected_loss(credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score, model_choice=model_choice)

