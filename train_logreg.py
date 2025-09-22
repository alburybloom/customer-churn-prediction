import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv('data/synthetic/telco_churn.csv')
X = df.drop(columns=['Churn'])
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test,y_pred),3))
print('F1:', round(f1_score(y_test,y_pred),3))
print('ROC-AUC:', round(roc_auc_score(y_test, model.predict_proba(X_test)[:,1]),3))