import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import missingno as msno 

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler 
from sklearn.feature_selection import SelectKBest, mutual_info_classif 
from sklearn.decomposition import PCA 
from imblearn.over_sampling import SMOTE 
from collections import Counter 


print(" PHASE 1: STARTING DATA EXPLORATION ")
try:
    df = pd.read_csv('Diabetes Missing Data.csv')
    print("Dataset loaded okay!")
except FileNotFoundError:
    print("Uh oh! Can't find 'Diabetes Missing Data.csv'. Check the file path.")
    exit()

print("\nFirst Few Rows")
print(df.head())

print("\n Quick Check of Data Types and Nulls ") 
df.info()

print("\n Summary Statistics ")
print(df.describe().T) 

cols_to_check_for_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("\n Counting the Impossible Zeros in Medical Features ")
for col in cols_to_check_for_zeros:
    zero_count = (df[col] == 0).sum()
    if zero_count > 0:
        print(f" '{col}' has {zero_count} zero values. We need to treat these as missing")
    else:
        print(f"'{col}' looks fine (no zero values found).")

plt.figure(figsize=(10, 5))
sns.boxplot(data=df[cols_to_check_for_zeros + ['Pregnancies', 'Age']], palette='viridis')
plt.title('Raw Data Boxplot: Check for Outliers Before Cleaning')
plt.xticks(rotation=45)
plt.show()


print("PHASE 2: CLEANING THE DATA (Fixing Zeros and Outliers)")

df_cleaned = df.copy() 
for col in cols_to_check_for_zeros:
    df_cleaned[col] = df_cleaned[col].replace(0, np.nan)

print("\nVisualizing Missing Data Patterns (After replacing 0s) ")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
msno.matrix(df_cleaned, ax=ax1, sparkline=False)
ax1.set_title('Missing Data Map')
msno.heatmap(df_cleaned, ax=ax2)
ax2.set_title('Missing Value Correlation')
plt.tight_layout()
plt.show()

print("\n Percent of Data Missing in Each Column ")
missing_pct = df_cleaned.isnull().mean() * 100
print(missing_pct[missing_pct > 0].sort_values(ascending=False))


print("\n Filling in Missing Values using the Median ")
imputer = SimpleImputer(strategy='median')
df_cleaned[cols_to_check_for_zeros] = imputer.fit_transform(df_cleaned[cols_to_check_for_zeros])
print("Missing values are all filled now. Total remaining NaN:", df_cleaned.isnull().sum().sum())


print("\n Removing Outliers using the 1.5*IQR Rule ")
Q1 = df_cleaned.quantile(0.25)
Q3 = df_cleaned.quantile(0.75)
IQR = Q3 - Q1

outlier_mask = ~((df_cleaned < Q1 - 1.5 * IQR) | (df_cleaned > Q3 + 1.5 * IQR)).any(axis=1)
df_no_outliers = df_cleaned[outlier_mask]

print(f"Starting Rows: {df_cleaned.shape[0]}")
rows_removed = df_cleaned.shape[0] - df_no_outliers.shape[0]
print(f"I removed {rows_removed} rows ({rows_removed/df_cleaned.shape[0]*100:.2f}%) because of outliers.")
print(f"New Cleaned Data Rows: {df_no_outliers.shape[0]}")


print("PHASE 3: FEATURE ENGINEERING AND SCALING PREP")


def create_age_group(age):
    if age < 25: return 'A_young'
    elif age < 35: return 'B_adult'
    elif age < 50: return 'C_middle'
    else: return 'D_senior'
df_no_outliers['Age_Group'] = df_no_outliers['Age'].apply(create_age_group)

def create_bmi_category(bmi):
    if bmi < 18.5: return 'B_underweight'
    elif bmi < 25.0: return 'C_normal'
    elif bmi < 30.0: return 'D_overweight'
    else: return 'E_obese'
df_no_outliers['BMI_Category'] = df_no_outliers['BMI'].apply(create_bmi_category)

def create_glucose_level(glucose):
    if glucose < 90: return 'X_low'
    elif glucose < 140: return 'Y_normal' 
    else: return 'Z_high'
df_no_outliers['Glucose_Level'] = df_no_outliers['Glucose'].apply(create_glucose_level)
print("New category columns (Age, BMI, Glucose) are done!")


categorical_cols = ['Age_Group', 'BMI_Category', 'Glucose_Level']
df_encoded = pd.get_dummies(df_no_outliers, columns=categorical_cols, drop_first=True)
print("\nData Shape after One-Hot Encoding (lots more columns now!):", df_encoded.shape)

df_encoded.rename(columns={'Outcome': 'Class'}, inplace=True)
target = 'Class'
numeric_cols = df_encoded.drop(columns=df_encoded.select_dtypes(include='uint8').columns).drop(columns=[target]).columns


print("\n Applying Standard and MinMax Scaling ")
scaler_std = StandardScaler()
scaler_minmax = MinMaxScaler()

df_std_scaled = df_encoded.copy()
df_minmax_scaled = df_encoded.copy()

df_std_scaled[numeric_cols] = scaler_std.fit_transform(df_std_scaled[numeric_cols])
print("Standard Scaler applied.")

df_minmax_scaled[numeric_cols] = scaler_minmax.fit_transform(df_minmax_scaled[numeric_cols])
print("MinMax Scaler applied.")

final_df_transformed = df_std_scaled.copy()

print("PHASE 4: CHECKING FOR REDUNDANT FEATURES")

X = final_df_transformed.drop(target, axis=1)
y = final_df_transformed[target]

print("\n Feature Selection: Finding the Top 5 Most Important Features ")
selector = SelectKBest(score_func=mutual_info_classif, k=5)
selector.fit(X, y)
selected_mask = selector.get_support()
selected_features = X.columns[selected_mask]
print("Based on Mutual Information, the 5 features we should keep are:")
print(f"-> {list(selected_features)}")

plt.figure(figsize=(10, 8))
sns.heatmap(final_df_transformed.corr(), cmap='coolwarm', annot=False, linewidths=.5)
plt.title('Correlation Heatmap (Checking for Multicollinearity)')
plt.show()

print("\n PCA Analysis: Can we use fewer variables? ")
pca = PCA()
pca.fit(X)
variance_explained = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(6, 4))
plt.plot(range(1, len(variance_explained) + 1), variance_explained, marker='o', linestyle='--')
plt.xlabel('Number of Principal Components')
plt.ylabel('Total Variance Captured (%)')
plt.title('PCA Cumulative Variance Plot')
plt.grid(True)
plt.show()

optimal_components = np.argmax(variance_explained >= 0.90) + 1
print(f"We only need {optimal_components} components to capture 90% of the information (data reduction possible!)")


print("PHASE 5: FIXING CLASS IMBALANCE (Using SMOTE)")

print(" How many of each class before SMOTE? ")
class_counts_before = Counter(y)
print(class_counts_before)

imbalance_ratio = class_counts_before[0] / class_counts_before[1]
print(f"Imbalance Check: Class 0 is {imbalance_ratio:.2f} times bigger than Class 1.")

plt.figure(figsize=(8, 4))
sns.countplot(x=y, palette='Set2')
plt.title('Class Counts Before Balancing')
plt.xticks([0, 1], ['Non-Diabetic (0)', 'Diabetic (1)'])
plt.show()

print("\n Applying SMOTE to make the classes equal ")
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)

class_counts_after = Counter(y_resampled)
print("Class Counts After SMOTE:", class_counts_after)

plt.figure(figsize=(8, 4))
sns.countplot(x=y_resampled, palette='Set1')
plt.title('Class Counts After SMOTE')
plt.xticks([0, 1], ['Non-Diabetic (0)', 'Diabetic (1)'])
plt.show()


print("FINAL STEP: EXPORTING THE CLEANED DATASET")

final_cleaned_df = pd.concat([X_resampled, y_resampled], axis=1)

final_cleaned_df.to_csv('Cleaned_Diabetes_Data_Final_Submission.csv', index=False)
print("Saved the final CSV file as 'Cleaned_Diabetes_Data_Final_Submission.csv'")
print(f"Final dataset total rows and columns: {final_cleaned_df.shape}")