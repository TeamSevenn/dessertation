import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")
sns.set(style="whitegrid")


df = pd.read_csv("AIML Dataset.csv")

print(df.head())      
print(df.columns)  
df.columns = df.columns.str.strip()

print(df["isFraud"].value_counts())
print(df["isFlaggedFraud"].value_counts())
print(df.isnull().sum().sum())
print(type(df))     
print(df.shape)    
print(df.head())    
print(df["isFraud"].value_counts())
print(df.shape[0])
print(df["isFraud"].value_counts()[1]/df.shape[0]*100)
print(df["type"].value_counts().plot(kind="bar",title="Transaction Types", color="blue"))
print(plt.xlabel("Transaction Type"))
print(plt.ylabel("Count"))
print(plt.show())
import matplotlib.pyplot as plt

fraud_by_type = df.groupby("type")["isFraud"].mean().sort_values(ascending=False)

print(fraud_by_type)

fraud_by_type.plot(kind="bar", title="Fraud Rate by Type", color="salmon")

plt.ylabel("Fraud Rate")
plt.show()


df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
df.columns = df.columns.str.strip()

print(df["amount"].describe().astype(int))

print(sns.histplot(np.log1p(df["amount"]),bins=100, kde=True, color="red"))
print(plt.title("Transaction Amount Distribution (log scale)"))
print(plt.xlabel("Log(Amount + 1) "))
print(plt.show())
