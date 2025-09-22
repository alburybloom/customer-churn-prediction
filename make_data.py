import pandas as pd, numpy as np, os
os.makedirs('data/synthetic', exist_ok=True)
np.random.seed(42)
n=2000
df = pd.DataFrame({
    'tenure': np.random.randint(0,72,size=n),
    'monthly_charges': np.random.uniform(20,120,size=n),
    'contract_two_year': np.random.choice([0,1], size=n, p=[0.7,0.3]),
    'support_calls': np.random.poisson(2, size=n),
})
logit = -2.0 + 0.02*(72-df['tenure']) + 0.015*df['monthly_charges'] + 0.4*(1-df['contract_two_year']) + 0.2*df['support_calls']
p = 1/(1+np.exp(-logit))
df['Churn'] = (np.random.uniform(0,1,size=n) < p).astype(int)
df.to_csv('data/synthetic/telco_churn.csv', index=False)
print('Wrote data/synthetic/telco_churn.csv')