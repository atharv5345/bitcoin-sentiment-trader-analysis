import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

fear = pd.read_csv("fear_greed_index.csv")
trades = pd.read_csv("historical_data.csv")

print("Fear & Greed Dataset Shape:", fear.shape)
print("Trader Dataset Shape:", trades.shape)



# Convert Fear & Greed date
fear['date'] = pd.to_datetime(fear['date'])

# Convert Trader Timestamp
trades['Timestamp IST'] = pd.to_datetime(
    trades['Timestamp IST'],
    errors='coerce',
    dayfirst=True
)


trades['date'] = trades['Timestamp IST'].dt.date
fear['date'] = fear['date'].dt.date

merged = trades.merge(
    fear[['date', 'classification', 'value']],
    on='date',
    how='left'
)

print("\nMerged Dataset Shape:", merged.shape)


merged['classification'] = merged['classification'].fillna('Unknown')
merged['value'] = merged['value'].fillna(0)


print("\nDataset Info")
print(merged.info())

print("\nMissing Values")
print(merged.isnull().sum())


print("\nAverage PnL by Sentiment")

avg_pnl = merged.groupby(
    'classification'
)['Closed PnL'].mean().sort_values(ascending=False)

print(avg_pnl)

print("\nTotal PnL by Sentiment")

total_pnl = merged.groupby(
    'classification'
)['Closed PnL'].sum().sort_values(ascending=False)

print(total_pnl)


merged['Win'] = merged['Closed PnL'] > 0

win_rate = merged.groupby(
    'classification'
)['Win'].mean() * 100

print("\nWin Rate (%)")

print(win_rate.sort_values(ascending=False))

if 'Size USD' in merged.columns:

    trade_size = merged.groupby(
        'classification'
    )['Size USD'].mean()

    print("\nAverage Trade Size")

    print(trade_size.sort_values(ascending=False))

print("\nTop 10 Coins by Profit")

coin_profit = merged.groupby(
    'Coin'
)['Closed PnL'].sum().sort_values(ascending=False)

print(coin_profit.head(10))


print("\nTop 10 Traders")

account_profit = merged.groupby(
    'Account'
)['Closed PnL'].sum().sort_values(ascending=False)

print(account_profit.head(10))

plt.figure(figsize=(10,5))

sns.barplot(
    x=avg_pnl.index,
    y=avg_pnl.values
)

plt.title("Average PnL by Sentiment")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,5))

sns.barplot(
    x=win_rate.index,
    y=win_rate.values
)

plt.title("Win Rate by Sentiment")
plt.ylabel("Win Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

if 'Size USD' in merged.columns:

    plt.figure(figsize=(10,5))

    sns.boxplot(
        x='classification',
        y='Size USD',
        data=merged
    )

    plt.title("Trade Size Distribution")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


numeric_cols = []

for col in merged.columns:

    if merged[col].dtype != 'object':

        numeric_cols.append(col)

corr = merged[numeric_cols].corr()

plt.figure(figsize=(12,8))

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nMachine Learning Model")

merged['target'] = (
    merged['Closed PnL'] > 0
).astype(int)

features = []

possible_features = [
    'Execution Price',
    'Size USD',
    'Fee',
    'value'
]

for col in possible_features:
    if col in merged.columns:
        features.append(col)

X = merged[features].fillna(0)

y = merged['target']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    pred
)

print("\nAccuracy:", accuracy)

print("\nClassification Report")

print(
    classification_report(
        y_test,
        pred
    )
)

importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance")

print(importance)

plt.figure(figsize=(8,5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")
plt.tight_layout()
plt.show()

print("\n==============================")
print("PROJECT SUMMARY")
print("==============================")

print("\nBest Sentiment by Avg Profit:")
print(avg_pnl.idxmax())

print("\nHighest Total Profit Sentiment:")
print(total_pnl.idxmax())

print("\nHighest Win Rate Sentiment:")
print(win_rate.idxmax())

print("\nMost Profitable Coin:")
print(coin_profit.idxmax())

print("\nMost Profitable Trader:")
print(account_profit.idxmax())

print("\nAnalysis Completed Successfully.")