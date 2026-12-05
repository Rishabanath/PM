
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
url = "https://raw.githubusercontent.com/Rishabanath/PM/main/Data/engine_data.csv"
df1 = pd.read_csv(url)

print("Dataset shape:", df1.shape)

# 2. Coolant temperature treatment

df1['Coolant temp'] = df1['Coolant temp'].clip(upper=96)

# 3. Separate features and target
X = df1.drop('Engine Condition', axis=1)
y = df1['Engine Condition']

# 4. Split training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Create processed data folder
os.makedirs('Data/Processed', exist_ok=True)

# 7. Convert scaled arrays into DataFrames
X_train_scaled_df = pd.DataFrame(
    X_train_scaled, columns=X_train.columns
)

X_test_scaled_df = pd.DataFrame(
    X_test_scaled, columns=X_test.columns
)

# 8. Save processed datasets
X_train_scaled_df.to_csv(
    'Data/Processed/X_train_scaled.csv', index=False
)
X_test_scaled_df.to_csv(
    'Data/Processed/X_test_scaled.csv', index=False
)
y_train.to_csv('Data/Processed/y_train.csv', index=False)
y_test.to_csv('Data/Processed/y_test.csv', index=False)

# 9. Save fitted scaler
joblib.dump(scaler, 'Data/Processed/scaler.pkl')

# 10. Display results
print("Data preparation completed successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training features:", X_train_scaled_df.shape)
print("Testing features:", X_test_scaled_df.shape)

