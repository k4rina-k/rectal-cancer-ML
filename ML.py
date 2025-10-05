"""
Rectal Cancer Recurrence Prediction - Classical Machine Learning Analysis
Complete implementation following your project requirements
"""

# 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Set the threshold for "too high" correlation
CORR_THRESHOLD = 0.7  # 0.7 is commonly used in biomedical ML literature

#==============================================================================
# STEP 1: FEATURE ANALYSIS - CORRELATION MAPS
#==============================================================================

def load_and_prepare_data(filepath):
    """Load data and perform initial preprocessing"""
    print("="*70)
    print("LOADING AND PREPARING DATA")
    print("="*70)
    
    df = pd.read_csv(filepath)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Display basic info
    print(f"\nTarget variable (recurrence) distribution:")
    print(df['recurrence'].value_counts())
    print(f"Class balance: {df['recurrence'].value_counts(normalize=True)}")
    
    if 'recurrence' not in df.columns:
        raise ValueError("Target column 'recurrence' not found in the dataset.")
    
    return df

def analyze_correlations(df, threshold=0.7):
    """
    Analyze feature correlations and identify multicollinearity issues.
    Any pairwise correlation above the threshold is flagged as "too high".
    VIF > 5 is flagged as problematic multicollinearity.
    """
    print("\n" + "="*70)
    print("STEP 1: CORRELATION ANALYSIS")
    print("="*70)
    
    # Select numerical features only (excluding ID and date columns)
    exclude_cols = ['Pseudo-ID', 'dob', 'recurrence']
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
    
    # Create subset for correlation analysis
    df_corr = df[numerical_cols + ['recurrence']].copy()
    
    # Handle missing values for correlation analysis
    imputer = SimpleImputer(strategy='median')
    df_corr_imputed = pd.DataFrame(
        imputer.fit_transform(df_corr),
        columns=df_corr.columns
    )
    
    # Calculate correlation matrix
    corr_matrix = df_corr_imputed.corr()
    
    # Visualization 1: Full correlation heatmap
    plt.figure(figsize=(16, 14))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix (All Numerical Features)', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap_full.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Identify high correlations (excluding diagonal and duplicate pairs)
    print(f"\n📊 CORRELATION THRESHOLD: {threshold}")
    print(f"   (Rationale: Values above {threshold} indicate strong multicollinearity)")
    print(f"   (This can destabilize linear models and inflate variance)")
    
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                high_corr_pairs.append({
                    'Feature 1': corr_matrix.columns[i],
                    'Feature 2': corr_matrix.columns[j],
                    'Correlation': corr_matrix.iloc[i, j]
                })
    
    if high_corr_pairs:
        print(f"\n⚠️  HIGH CORRELATIONS DETECTED (|r| > {threshold}):")
        high_corr_df = pd.DataFrame(high_corr_pairs)
        print(high_corr_df.to_string(index=False))
        
        print("\n💡 MULTICOLLINEARITY IMPLICATIONS:")
        print("   - Can lead to unstable coefficient estimates")
        print("   - May increase model variance")
        print("   - Feature importance can become unreliable")
        print("   - Consider removing one variable from each highly correlated pair")
    else:
        print(f"\n✅ No pairwise correlations exceed threshold of {threshold}")
    
    # Correlation with target variable
    target_corr = corr_matrix['recurrence'].drop('recurrence').sort_values(ascending=False)
    
    print(f"\n📈 CORRELATION WITH TARGET (recurrence):")
    print(target_corr.to_string())
    
    # Visualize target correlations
    plt.figure(figsize=(12, 8))
    colors = ['green' if x > 0 else 'red' for x in target_corr.values]
    plt.barh(range(len(target_corr)), target_corr.values, color=colors, alpha=0.7)
    plt.yticks(range(len(target_corr)), target_corr.index)
    plt.xlabel('Correlation with Recurrence')
    plt.title('Feature Correlations with Target Variable', fontsize=14, pad=20)
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('target_correlations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Check for multicollinearity (3+ variables)
    print("\n🔍 MULTICOLLINEARITY CHECK (3+ VARIABLES):")
    print("   Computing Variance Inflation Factors (VIF) for top features...")
    top_features = abs(target_corr).nlargest(10).index.tolist()

    vif_data = pd.DataFrame()
    vif_data["feature"] = top_features
    vif_data["VIF"] = [
        variance_inflation_factor(df_corr_imputed[top_features].values, i)
        for i in range(len(top_features))
    ]
    print(vif_data.to_string(index=False))

    high_vif = vif_data[vif_data["VIF"] > 5]
    if not high_vif.empty:
        print("\n⚠️  HIGH MULTICOLLINEARITY DETECTED (VIF > 5):")
        print(high_vif.to_string(index=False))
        print("   Consider removing or combining these features.")
    else:
        print("\n✅ No problematic multicollinearity detected (VIF <= 5 for all top features).")

    return df_corr_imputed, corr_matrix, target_corr, numerical_cols, high_corr_pairs


#==============================================================================
# STEP 2: BASELINE MODEL - RANDOM FOREST
#==============================================================================

def prepare_modeling_data(df, numerical_cols, target='recurrence'):
    """Prepare data for modeling"""
    print("\n" + "="*70)
    print("PREPARING DATA FOR MODELING")
    print("="*70)
    
    # Select features
    X = df[numerical_cols].copy()
    y = df[target].copy()
    
    # Handle missing values
    print(f"\nMissing values per feature:")
    missing = X.isnull().sum()
    print(missing[missing > 0])
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"\nTrain set size: {len(X_train)} samples")
    print(f"Test set size: {len(X_test)} samples")
    print(f"Train set recurrence rate: {y_train.mean():.3f}")
    print(f"Test set recurrence rate: {y_test.mean():.3f}")
    
    return X_train, X_test, y_train, y_test, X_imputed.columns.tolist()


def build_baseline_random_forest(X_train, y_train, X_test, y_test, feature_names):
    """
    Build baseline Random Forest with hyperparameter tuning using GridSearchCV
    """
    print("\n" + "="*70)
    print("STEP 2: BASELINE RANDOM FOREST MODEL")
    print("="*70)
    
    # Define hyperparameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None],
        'bootstrap': [True]
    }
    
    print("\n🔧 HYPERPARAMETER TUNING - GridSearchCV")
    print(f"Total combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
    print("This may take several minutes...\n")
    
    # Initialize base model with OOB score
    rf_base = RandomForestClassifier(random_state=42, oob_score=True, n_jobs=-1)
    
    # Grid search with cross-validation
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_rf = grid_search.best_estimator_
    
    print("\n✅ BEST HYPERPARAMETERS:")
    for param, value in grid_search.best_params_.items():
        print(f"   {param}: {value}")
    
    # Evaluate on training set
    y_train_pred = best_rf.predict(X_train)
    y_train_proba = best_rf.predict_proba(X_train)[:, 1]
    
    # Out-of-Bag (OOB) Score
    oob_score = best_rf.oob_score_
    
    # Evaluate on test set
    y_test_pred = best_rf.predict(X_test)
    y_test_proba = best_rf.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    train_auc = roc_auc_score(y_train, y_train_proba)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print(f"\n📊 MODEL PERFORMANCE:")
    print(f"   Training Accuracy: {train_acc:.4f}")
    print(f"   Training AUC: {train_auc:.4f}")
    print(f"   OOB Score: {oob_score:.4f} ⭐ (Unbiased estimate)")
    print(f"   Test Accuracy: {test_acc:.4f}")
    print(f"   Test AUC: {test_auc:.4f}")
    
    print(f"\n💡 OOB SCORE INTERPRETATION:")
    print(f"   The OOB score ({oob_score:.4f}) provides an unbiased estimate of")
    print(f"   generalization performance without needing a separate validation set.")
    print(f"   This is especially valuable with small datasets like yours (n={len(X_train)}).")
    
    # Classification report
    print(f"\n📋 TEST SET CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_test_pred, target_names=['No Recurrence', 'Recurrence']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Recurrence', 'Recurrence'],
                yticklabels=['No Recurrence', 'Recurrence'])
    plt.title('Random Forest - Confusion Matrix (Test Set)', fontsize=14)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('rf_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature importance (Mean Decrease in Impurity)
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🎯 FEATURE IMPORTANCE (Mean Decrease Impurity):")
    print(feature_importance.head(15).to_string(index=False))
    
    # Visualize feature importance
    plt.figure(figsize=(12, 8))
    top_15_features = feature_importance.head(15)
    plt.barh(range(len(top_15_features)), top_15_features['importance'], color='steelblue')
    plt.yticks(range(len(top_15_features)), top_15_features['feature'])
    plt.xlabel('Importance')
    plt.title('Random Forest - Top 15 Feature Importances (MDI)', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('rf_feature_importance_mdi.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return best_rf, grid_search, feature_importance


#==============================================================================
# STEP 3: GRADIENT BOOSTED TREES
#==============================================================================

def build_gradient_boosting_model(X_train, y_train, X_test, y_test, feature_names):
    """
    Build Gradient Boosting model with constrained parameters to prevent overfitting
    """
    print("\n" + "="*70)
    print("STEP 3: GRADIENT BOOSTED TREES")
    print("="*70)
    
    # Define constrained parameter grid to prevent overfitting
    param_distributions = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5],  # Constrained to prevent overfitting
        'min_samples_split': [5, 10, 20],
        'min_samples_leaf': [2, 4, 6],
        'subsample': [0.6, 0.8, 1.0],  # Subsampling to reduce overfitting
        'max_features': ['sqrt', 'log2', None]
    }
    
    print("\n🔧 HYPERPARAMETER TUNING - RandomizedSearchCV")
    print("Using constrained parameters to prevent overfitting:")
    print("  - Max depth limited to 3-5")
    print("  - Learning rate kept low (0.01-0.1)")
    print("  - Subsampling enabled (0.6-1.0)")
    print("\nSearching 50 random combinations...\n")
    
    # Initialize base model
    gb_base = GradientBoostingClassifier(random_state=42, subsample=0.8)
    
    # Randomized search (faster than grid search for large parameter spaces)
    random_search = RandomizedSearchCV(
        estimator=gb_base,
        param_distributions=param_distributions,
        n_iter=50,  # Number of random combinations to try
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        random_state=42,
        return_train_score=True
    )
    
    random_search.fit(X_train, y_train)
    
    # Best model
    best_gb = random_search.best_estimator_
    
    print("\n✅ BEST HYPERPARAMETERS:")
    for param, value in random_search.best_params_.items():
        print(f"   {param}: {value}")
    
    # Evaluate on training set
    y_train_pred = best_gb.predict(X_train)
    y_train_proba = best_gb.predict_proba(X_train)[:, 1]
    
    # OOB-like score using staged predictions
    final_train_loss = best_gb.train_score_[-1]
    
    # Evaluate on test set
    y_test_pred = best_gb.predict(X_test)
    y_test_proba = best_gb.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    train_auc = roc_auc_score(y_train, y_train_proba)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print(f"\n📊 MODEL PERFORMANCE:")
    print(f"   Training Accuracy: {train_acc:.4f}")
    print(f"   Training AUC: {train_auc:.4f}")
    print(f"   Training Score (final stage, lower is better): {final_train_loss:.4f}")
    print(f"   Test Accuracy: {test_acc:.4f}")
    print(f"   Test AUC: {test_auc:.4f}")
    
    # Check for overfitting
    overfit_gap = train_acc - test_acc
    print(f"\n⚠️  OVERFITTING CHECK:")
    print(f"   Training-Test Gap: {overfit_gap:.4f}")
    if overfit_gap > 0.1:
        print(f"   ⚠️  Significant overfitting detected! Consider further regularization.")
    else:
        print(f"   ✅ Acceptable generalization gap.")
    
    # Classification report
    print(f"\n📋 TEST SET CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_test_pred, target_names=['No Recurrence', 'Recurrence']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['No Recurrence', 'Recurrence'],
                yticklabels=['No Recurrence', 'Recurrence'])
    plt.title('Gradient Boosting - Confusion Matrix (Test Set)', fontsize=14)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('gb_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': best_gb.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🎯 FEATURE IMPORTANCE (Mean Decrease Impurity):")
    print(feature_importance.head(15).to_string(index=False))
    
    # Visualize feature importance
    plt.figure(figsize=(12, 8))
    top_15_features = feature_importance.head(15)
    plt.barh(range(len(top_15_features)), top_15_features['importance'], color='forestgreen')
    plt.yticks(range(len(top_15_features)), top_15_features['feature'])
    plt.xlabel('Importance')
    plt.title('Gradient Boosting - Top 15 Feature Importances (MDI)', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('gb_feature_importance_mdi.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Learning curve (staged predictions)
    print("\n📈 LEARNING CURVE ANALYSIS:")
    test_scores = []
    for i, y_pred_stage in enumerate(best_gb.staged_predict_proba(X_test)):
        test_scores.append(roc_auc_score(y_test, y_pred_stage[:, 1]))
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(test_scores) + 1), test_scores, label='Test AUC', color='green')
    plt.xlabel('Number of Boosting Iterations')
    plt.ylabel('AUC Score')
    plt.title('Gradient Boosting - Learning Curve (Staged Predictions)', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gb_learning_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    if hasattr(gb_model, "oob_improvement_"):
        print(f"Mean OOB improvement (GB): {np.mean(gb_model.oob_improvement_):.4f}")
    else:
        print("OOB improvement not available for this GB model (subsample=1.0).")
    
    return best_gb, random_search, feature_importance


#==============================================================================
# STEP 4: VALIDATION WITH OOB ESTIMATES
#==============================================================================

def comprehensive_validation(rf_model, gb_model, X_train, y_train, X_test, y_test):
    """
    Comprehensive validation using OOB estimates and cross-validation
    """
    print("\n" + "="*70)
    print("STEP 4: COMPREHENSIVE VALIDATION")
    print("="*70)
    
    print("\n📊 OUT-OF-BAG (OOB) ANALYSIS")
    print("-" * 70)
    
    # Random Forest OOB
    rf_oob = rf_model.oob_score_
    rf_test_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])
    
    print(f"\n🌲 RANDOM FOREST:")
    print(f"   OOB Score: {rf_oob:.4f}")
    print(f"   Test AUC: {rf_test_auc:.4f}")
    print(f"   OOB-Test Gap: {abs(rf_oob - rf_test_auc):.4f}")
    
    if abs(rf_oob - rf_test_auc) < 0.05:
        print(f"   ✅ OOB and test performance are well-aligned")
    else:
        print(f"   ⚠️  Notable difference between OOB and test performance")
    
    # Gradient Boosting staged predictions for OOB-like estimate
    gb_train_auc = roc_auc_score(y_train, gb_model.predict_proba(X_train)[:, 1])
    gb_test_auc = roc_auc_score(y_test, gb_model.predict_proba(X_test)[:, 1])
    
    print(f"\n🚀 GRADIENT BOOSTING:")
    print(f"   Training AUC: {gb_train_auc:.4f}")
    print(f"   Test AUC: {gb_test_auc:.4f}")
    print(f"   Train-Test Gap: {abs(gb_train_auc - gb_test_auc):.4f}")
    
    # Cross-validation (with caveat about small dataset)
    print(f"\n🔄 CROSS-VALIDATION ANALYSIS")
    print("-" * 70)
    print(f"⚠️  NOTE: Dataset size is small (n={len(X_train)})")
    print(f"   CV folds may not be representative of population")
    print(f"   Prioritize OOB estimates for model evaluation")
    
    # RF Cross-validation
    rf_cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"\n🌲 Random Forest CV:")
    print(f"   Mean AUC: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")
    print(f"   Fold scores: {[f'{s:.4f}' for s in rf_cv_scores]}")
    
    # GB Cross-validation
    gb_cv_scores = cross_val_score(gb_model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"\n🚀 Gradient Boosting CV:")
    print(f"   Mean AUC: {gb_cv_scores.mean():.4f} (+/- {gb_cv_scores.std() * 2:.4f})")
    print(f"   Fold scores: {[f'{s:.4f}' for s in gb_cv_scores]}")
    
    # Stability analysis
    print(f"\n📉 STABILITY ANALYSIS:")
    print(f"   RF CV Std Dev: {rf_cv_scores.std():.4f}")
    print(f"   GB CV Std Dev: {gb_cv_scores.std():.4f}")
    
    if rf_cv_scores.std() < gb_cv_scores.std():
        print(f"   ✅ Random Forest shows more stable performance across folds")
    else:
        print(f"   ✅ Gradient Boosting shows more stable performance across folds")
    
    # ROC Curves comparison
    plt.figure(figsize=(10, 8))
    
    # RF ROC
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_model.predict_proba(X_test)[:, 1])
    plt.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {rf_test_auc:.3f})', 
             linewidth=2, color='blue')
    
    # GB ROC
    gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_model.predict_proba(X_test)[:, 1])
    plt.plot(gb_fpr, gb_tpr, label=f'Gradient Boosting (AUC = {gb_test_auc:.3f})',
             linewidth=2, color='green')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'rf_oob': rf_oob,
        'rf_test_auc': rf_test_auc,
        'rf_cv_mean': rf_cv_scores.mean(),
        'rf_cv_std': rf_cv_scores.std(),
        'gb_train_auc': gb_train_auc,
        'gb_test_auc': gb_test_auc,
        'gb_cv_mean': gb_cv_scores.mean(),
        'gb_cv_std': gb_cv_scores.std()
    }


#==============================================================================
# STEP 5: PERMUTATION IMPORTANCE & FINAL MODELS
#==============================================================================

def permutation_importance_analysis(rf_model, gb_model, X_train, y_train, 
                                   X_test, y_test, feature_names):
    """
    Analyze feature importance using permutation importance
    """
    print("\n" + "="*70)
    print("STEP 5: PERMUTATION IMPORTANCE ANALYSIS")
    print("="*70)
    
    print("\n💡 PERMUTATION IMPORTANCE:")
    print("   More reliable than MDI for feature selection")
    print("   Measures actual impact on model performance")
    print("   Accounts for feature interactions\n")
    
    # RF Permutation Importance
    print("🌲 Computing Random Forest permutation importance...")
    rf_perm_importance = permutation_importance(
        rf_model, X_test, y_test, n_repeats=10, random_state=42, scoring='roc_auc', n_jobs=-1
    )
    rf_perm_df = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': rf_perm_importance.importances_mean,
        'importance_std': rf_perm_importance.importances_std
    }).sort_values('importance_mean', ascending=False)
    print(rf_perm_df.head(15).to_string(index=False))
    
    # GB Permutation Importance
    print("\n🚀 Computing Gradient Boosting permutation importance...")
    gb_perm_importance = permutation_importance(
        gb_model, X_test, y_test,
        n_repeats=10,
        random_state=42,
        scoring='roc_auc',
        n_jobs=-1
    )
    
    gb_perm_df = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': gb_perm_importance.importances_mean,
        'importance_std': gb_perm_importance.importances_std
    }).sort_values('importance_mean', ascending=False)
    
    print(f"\n🚀 GRADIENT BOOSTING - Top 15 Features (Permutation Importance):")
    print(gb_perm_df.head(15).to_string(index=False))
    
    # Visualize permutation importance comparison
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # RF
    top_rf = rf_perm_df.head(15)
    axes[0].barh(range(len(top_rf)), top_rf['importance_mean'], 
                 xerr=top_rf['importance_std'], color='steelblue', alpha=0.7)
    axes[0].set_yticks(range(len(top_rf)))
    axes[0].set_yticklabels(top_rf['feature'])
    axes[0].set_xlabel('Permutation Importance')
    axes[0].set_title('Random Forest - Permutation Importance', fontsize=12)
    axes[0].invert_yaxis()
    
    # GB
    top_gb = gb_perm_df.head(15)
    axes[1].barh(range(len(top_gb)), top_gb['importance_mean'],
                 xerr=top_gb['importance_std'], color='forestgreen', alpha=0.7)
    axes[1].set_yticks(range(len(top_gb)))
    axes[1].set_yticklabels(top_gb['feature'])
    axes[1].set_xlabel('Permutation Importance')
    axes[1].set_title('Gradient Boosting - Permutation Importance', fontsize=12)
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig('permutation_importance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    return rf_perm_df, gb_perm_df


if __name__ == "__main__":
    try:
        df = load_and_prepare_data("Rectal_Cancer_Clinical_Information.csv")
        df_corr_imputed, corr_matrix, target_corr, numerical_cols, high_corr_pairs = analyze_correlations(df)
        X_train, X_test, y_train, y_test, feature_names = prepare_modeling_data(df, numerical_cols)
        rf_model, rf_search, rf_feat_imp = build_baseline_random_forest(X_train, y_train, X_test, y_test, feature_names)
        gb_model, gb_search, gb_feat_imp = build_gradient_boosting_model(X_train, y_train, X_test, y_test, feature_names)
        comprehensive_validation(rf_model, gb_model, X_train, y_train, X_test, y_test)
        
        # Capture permutation importance results
        rf_perm_df, gb_perm_df = permutation_importance_analysis(
            rf_model, gb_model, X_train, y_train, X_test, y_test, feature_names
        )
        
        best_rf_params = rf_search.best_params_
        best_gb_params = gb_search.best_params_
        
        # Select features with positive permutation importance
        top_rf_features = rf_perm_df[rf_perm_df['importance_mean'] > 0]['feature'].tolist()
        top_gb_features = gb_perm_df[gb_perm_df['importance_mean'] > 0]['feature'].tolist()

        print("\nTop RF features with positive impact:", top_rf_features)
        print("Top GB features with positive impact:", top_gb_features)

        # Optionally, retrain using only these features:
        # X_train_top = X_train[top_rf_features]
        # X_test_top = X_test[top_rf_features]
        # ...fit and evaluate model as before...
    except FileNotFoundError:
        print("ERROR: The specified CSV file was not found.")
    except Exception as e:
        print(f"ERROR: {e}")
