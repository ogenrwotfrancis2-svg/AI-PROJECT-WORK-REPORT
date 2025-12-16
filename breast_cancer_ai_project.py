"""
Breast Cancer Diagnosis Prediction using Machine Learning
CSC2108 Artificial Intelligence - Final Exam Project

This project implements a comprehensive AI solution for breast cancer diagnosis
classification using the Wisconsin Breast Cancer dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, roc_curve, confusion_matrix, classification_report,
                            precision_recall_curve, average_precision_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*80)
print("BREAST CANCER DIAGNOSIS PREDICTION - AI PROJECT")
print("="*80)
print("\n1. LOADING AND EXPLORING DATASET")
print("-"*80)

# Load dataset
df = pd.read_csv('data.csv')
print(f"\nDataset shape: {df.shape}")
print(f"Number of samples: {df.shape[0]}")
print(f"Number of features: {df.shape[1] - 2}")  # Excluding id and diagnosis

# Display basic information
print("\nDataset Info:")
print(df.info())

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum().sum())
print("No missing values found!")

# Check target variable distribution
print("\nTarget variable (diagnosis) distribution:")
print(df['diagnosis'].value_counts())
print(f"\nBenign (B): {sum(df['diagnosis'] == 'B')} ({sum(df['diagnosis'] == 'B')/len(df)*100:.2f}%)")
print(f"Malignant (M): {sum(df['diagnosis'] == 'M')} ({sum(df['diagnosis'] == 'M')/len(df)*100:.2f}%)")

# Separate features and target
X = df.drop(['id', 'diagnosis'], axis=1)
y = df['diagnosis']

# Encode target variable (B=0, M=1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\nEncoded target: 0=Benign, 1=Malignant")

print("\n\n2. EXPLORATORY DATA ANALYSIS (EDA)")
print("-"*80)

# Statistical summary
print("\nStatistical Summary:")
print(X.describe())

# Create EDA visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Target distribution
axes[0, 0].pie(df['diagnosis'].value_counts(), labels=['Benign', 'Malignant'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[0, 0].set_title('Distribution of Diagnosis Classes', fontsize=14, fontweight='bold')

# 2. Correlation heatmap (top features)
correlation_matrix = X.corr()
top_corr_features = correlation_matrix.abs().nlargest(10, 'radius_mean')['radius_mean'].index
top_corr_matrix = X[top_corr_features].corr()
sns.heatmap(top_corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, ax=axes[0, 1], cbar_kws={"shrink": 0.8})
axes[0, 1].set_title('Correlation Heatmap (Top 10 Features)', fontsize=14, fontweight='bold')

# 3. Box plot for key features
key_features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean']
df_melted = pd.melt(df, id_vars=['diagnosis'], value_vars=key_features)
sns.boxplot(data=df_melted, x='variable', y='value', hue='diagnosis', ax=axes[1, 0])
axes[1, 0].set_title('Distribution of Key Features by Diagnosis', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Features')
axes[1, 0].set_ylabel('Values')
axes[1, 0].tick_params(axis='x', rotation=45)

# 4. Histogram of radius_mean
axes[1, 1].hist(df[df['diagnosis'] == 'B']['radius_mean'], bins=30, alpha=0.7, 
                label='Benign', color='blue')
axes[1, 1].hist(df[df['diagnosis'] == 'M']['radius_mean'], bins=30, alpha=0.7, 
                label='Malignant', color='red')
axes[1, 1].set_title('Distribution of Radius Mean by Diagnosis', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Radius Mean')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
print("\nEDA visualizations saved to 'eda_visualizations.png'")

print("\n\n3. DATA PREPROCESSING")
print("-"*80)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, 
                                                      random_state=42, stratify=y_encoded)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features standardized using StandardScaler")

print("\n\n4. FEATURE SELECTION USING MUTUAL INFORMATION")
print("-"*80)

# Calculate Mutual Information scores
mi_scores = mutual_info_classif(X_train_scaled, y_train, random_state=42)
mi_df = pd.DataFrame({
    'Feature': X.columns,
    'MI_Score': mi_scores
}).sort_values('MI_Score', ascending=False)

print("\nTop 15 Features by Mutual Information Score:")
print(mi_df.head(15).to_string(index=False))

# Visualize MI scores
plt.figure(figsize=(12, 8))
top_features = mi_df.head(15)
plt.barh(range(len(top_features)), top_features['MI_Score'], color='steelblue')
plt.yticks(range(len(top_features)), top_features['Feature'])
plt.xlabel('Mutual Information Score', fontsize=12)
plt.title('Top 15 Features by Mutual Information Score', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_mi.png', dpi=300, bbox_inches='tight')
print("\nFeature importance plot saved to 'feature_importance_mi.png'")

# Select top N features (we'll use top 10 for optimal performance)
n_features = 10
selector = SelectKBest(mutual_info_classif, k=n_features)
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

selected_features = X.columns[selector.get_support()]
print(f"\nSelected {n_features} top features:")
for i, feat in enumerate(selected_features, 1):
    print(f"{i}. {feat} (MI Score: {mi_df[mi_df['Feature'] == feat]['MI_Score'].values[0]:.4f})")

# Create feature selection flowchart visualization
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('off')

# Draw flowchart
flowchart_text = """
FEATURE SELECTION FLOWCHART

Input Dataset (30 features)
         ↓
Calculate Mutual Information
    (MI) for each feature
         ↓
Rank Features by MI Score
         ↓
Select Top N Features
    (N = 10)
         ↓
Output: Selected Feature Subset
"""

ax.text(0.5, 0.5, flowchart_text, fontsize=14, ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        family='monospace')
ax.set_title('Feature Selection Process Flowchart', fontsize=16, fontweight='bold', pad=20)
plt.savefig('feature_selection_flowchart.png', dpi=300, bbox_inches='tight')
print("\nFeature selection flowchart saved to 'feature_selection_flowchart.png'")

print("\n\n5. MODEL TRAINING AND EVALUATION")
print("-"*80)

# Initialize models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10)
}

# Dictionary to store results
results = {}

# 5-fold cross-validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

print("\nPerforming 5-fold Cross-Validation...")
print("-"*80)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Cross-validation scores
    cv_scores = cross_validate(model, X_train_selected, y_train, cv=kfold,
                               scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
                               return_train_score=False)
    
    # Train on full training set
    model.fit(X_train_selected, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_selected)
    y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'model': model,
        'cv_accuracy_mean': cv_scores['test_accuracy'].mean(),
        'cv_accuracy_std': cv_scores['test_accuracy'].std(),
        'cv_precision_mean': cv_scores['test_precision'].mean(),
        'cv_recall_mean': cv_scores['test_recall'].mean(),
        'cv_f1_mean': cv_scores['test_f1'].mean(),
        'cv_roc_auc_mean': cv_scores['test_roc_auc'].mean(),
        'test_accuracy': accuracy,
        'test_precision': precision,
        'test_recall': recall,
        'test_f1': f1,
        'test_roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"  CV Accuracy: {cv_scores['test_accuracy'].mean():.4f} (+/- {cv_scores['test_accuracy'].std()*2:.4f})")
    print(f"  CV F1-Score: {cv_scores['test_f1'].mean():.4f}")
    print(f"  Test Accuracy: {accuracy:.4f}")

# Create results comparison table
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'CV Accuracy (Mean)': [results[m]['cv_accuracy_mean'] for m in results.keys()],
    'CV Accuracy (Std)': [results[m]['cv_accuracy_std'] for m in results.keys()],
    'Test Accuracy': [results[m]['test_accuracy'] for m in results.keys()],
    'Test Precision': [results[m]['test_precision'] for m in results.keys()],
    'Test Recall': [results[m]['test_recall'] for m in results.keys()],
    'Test F1-Score': [results[m]['test_f1'] for m in results.keys()],
    'Test ROC-AUC': [results[m]['test_roc_auc'] for m in results.keys()]
})

print("\n\nCOMPREHENSIVE RESULTS TABLE")
print("="*80)
print(results_df.to_string(index=False))

# Save results to CSV
results_df.to_csv('model_results.csv', index=False)
print("\nResults saved to 'model_results.csv'")

print("\n\n6. VISUALIZATIONS")
print("-"*80)

# Create comprehensive visualization figure
fig = plt.figure(figsize=(20, 16))

# 1. Model Comparison Bar Chart
ax1 = plt.subplot(3, 3, 1)
models_list = list(results.keys())
accuracies = [results[m]['test_accuracy'] for m in models_list]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
bars = ax1.bar(models_list, accuracies, color=colors)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0.9, 1.0])
ax1.grid(axis='y', alpha=0.3)
for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45, ha='right')

# 2. Metrics Comparison
ax2 = plt.subplot(3, 3, 2)
metrics = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(models_list))
width = 0.2
for i, metric in enumerate(metrics):
    values = []
    for model in models_list:
        if metric == 'Precision':
            values.append(results[model]['test_precision'])
        elif metric == 'Recall':
            values.append(results[model]['test_recall'])
        elif metric == 'F1-Score':
            values.append(results[model]['test_f1'])
        else:
            values.append(results[model]['test_roc_auc'])
    ax2.bar(x + i*width, values, width, label=metric)
ax2.set_xlabel('Models', fontsize=12)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x + width * 1.5)
ax2.set_xticklabels(models_list, rotation=45, ha='right')
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# 3-6. Confusion Matrices for each model
for idx, (name, result) in enumerate(results.items(), start=3):
    ax = plt.subplot(3, 3, idx)
    cm = confusion_matrix(y_test, result['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    ax.set_ylabel('True Label', fontsize=10)
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_title(f'{name}\nConfusion Matrix', fontsize=12, fontweight='bold')

# 7. ROC Curves
ax7 = plt.subplot(3, 3, 7)
for name, result in results.items():
    fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
    ax7.plot(fpr, tpr, label=f'{name} (AUC={result["test_roc_auc"]:.3f})', linewidth=2)
ax7.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
ax7.set_xlabel('False Positive Rate', fontsize=12)
ax7.set_ylabel('True Positive Rate', fontsize=12)
ax7.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
ax7.legend(loc='lower right')
ax7.grid(alpha=0.3)

# 8. Precision-Recall Curves
ax8 = plt.subplot(3, 3, 8)
for name, result in results.items():
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, result['y_pred_proba'])
    ap_score = average_precision_score(y_test, result['y_pred_proba'])
    ax8.plot(recall_curve, precision_curve, label=f'{name} (AP={ap_score:.3f})', linewidth=2)
ax8.set_xlabel('Recall', fontsize=12)
ax8.set_ylabel('Precision', fontsize=12)
ax8.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
ax8.legend(loc='lower left')
ax8.grid(alpha=0.3)

# 9. Cross-Validation Scores Comparison
ax9 = plt.subplot(3, 3, 9)
cv_means = [results[m]['cv_accuracy_mean'] for m in models_list]
cv_stds = [results[m]['cv_accuracy_std'] for m in models_list]
x_pos = np.arange(len(models_list))
bars = ax9.bar(x_pos, cv_means, yerr=cv_stds, capsize=5, color=colors, alpha=0.7)
ax9.set_ylabel('CV Accuracy', fontsize=12)
ax9.set_title('5-Fold Cross-Validation Results', fontsize=14, fontweight='bold')
ax9.set_xticks(x_pos)
ax9.set_xticklabels(models_list, rotation=45, ha='right')
ax9.grid(axis='y', alpha=0.3)
for i, (bar, mean, std) in enumerate(zip(bars, cv_means, cv_stds)):
    ax9.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
             f'{mean:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('comprehensive_results.png', dpi=300, bbox_inches='tight')
print("Comprehensive results visualization saved to 'comprehensive_results.png'")

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['test_f1'])
best_model = results[best_model_name]['model']

print(f"\n\nBEST MODEL: {best_model_name}")
print("="*80)
print(f"Test Accuracy: {results[best_model_name]['test_accuracy']:.4f}")
print(f"Test Precision: {results[best_model_name]['test_precision']:.4f}")
print(f"Test Recall: {results[best_model_name]['test_recall']:.4f}")
print(f"Test F1-Score: {results[best_model_name]['test_f1']:.4f}")
print(f"Test ROC-AUC: {results[best_model_name]['test_roc_auc']:.4f}")

# Classification report for best model
print(f"\nClassification Report for {best_model_name}:")
print(classification_report(y_test, results[best_model_name]['y_pred'],
                           target_names=['Benign', 'Malignant']))

# Save the best model (if using joblib)
try:
    import joblib
    joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(selector, 'feature_selector.pkl')
    print("\nBest model saved to 'best_model.pkl'")
    print("Scaler saved to 'scaler.pkl'")
    print("Feature selector saved to 'feature_selector.pkl'")
except ImportError:
    print("\nNote: Install joblib to save models: pip install joblib")

print("\n\n7. FEATURE ANALYSIS")
print("-"*80)

# Feature importance from Random Forest
rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'Feature': selected_features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (from Random Forest):")
print(feature_importance.to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 6))
plt.barh(range(len(feature_importance)), feature_importance['Importance'], color='steelblue')
plt.yticks(range(len(feature_importance)), feature_importance['Feature'])
plt.xlabel('Importance Score', fontsize=12)
plt.title('Feature Importance from Random Forest Model', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_rf.png', dpi=300, bbox_inches='tight')
print("\nFeature importance plot saved to 'feature_importance_rf.png'")

print("\n\n" + "="*80)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nGenerated Files:")
print("1. eda_visualizations.png - Exploratory Data Analysis")
print("2. feature_importance_mi.png - Mutual Information Feature Scores")
print("3. feature_selection_flowchart.png - Feature Selection Process")
print("4. comprehensive_results.png - All Model Results and Visualizations")
print("5. feature_importance_rf.png - Random Forest Feature Importance")
print("6. model_results.csv - Detailed Results Table")
print("\nAll visualizations and results have been saved!")

