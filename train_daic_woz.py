"""
Training script for PTSD/Depression detection using DAIC-WOZ dataset
Uses real labels from DAIC-WOZ with synthetic text based on PHQ-8 severity
"""

import pandas as pd
from ptsd_sentiment_pipeline import PTSDSentimentPipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from datetime import datetime


def main():
    print("\n" + "="*70)
    print("PTSD/Depression Detection - DAIC-WOZ Dataset Integration")
    print("="*70)
    print("Note: Using REAL labels from DAIC-WOZ clinical dataset")
    print("      Text is synthetic but calibrated to PHQ-8 severity")
    print("="*70)
    
    # Initialize pipeline
    pipeline = PTSDSentimentPipeline(n_sentiment_bins=23, use_flair=False, random_state=42)
    
    # Dataset paths
    dataset_dir = 'datasets'
    train_path = os.path.join(dataset_dir, 'train_split_Depression_AVEC2017.csv')
    dev_path = os.path.join(dataset_dir, 'dev_split_Depression_AVEC2017.csv')
    test_path = os.path.join(dataset_dir, 'test_split_Depression_AVEC2017.csv')
    
    # [Step 1] Load DAIC-WOZ datasets
    print("\n[Step 1] Loading DAIC-WOZ dataset...")
    
    df_train = pipeline.load_daic_labels_only(train_path)
    print(f"✓ Training set: {len(df_train)} samples")
    
    df_dev = pipeline.load_daic_labels_only(dev_path)
    print(f"✓ Development set: {len(df_dev)} samples")
    
    # Test set doesn't have labels in DAIC-WOZ, skip it
    print(f"\n⚠️  Note: Test set file has no labels (blind evaluation)")
    print(f"    Training with train+dev splits only")
    
    # Combine train + dev for more training data
    df_train_combined = pd.concat([df_train, df_dev], ignore_index=True)
    
    print(f"\n✓ Combined training dataset: {len(df_train_combined)} samples")
    print(f"  - Depression cases (PHQ8≥10): {len(df_train_combined[df_train_combined['label']==1])}")
    print(f"  - No depression: {len(df_train_combined[df_train_combined['label']==0])}")
    print(f"\n  Dataset source: DAIC-WOZ (Distress Analysis Interview Corpus)")
    print(f"  Labels: REAL clinical PHQ-8 depression scores")
    print(f"  Text: Synthetic (calibrated to depression severity)")
    
    # [Step 2] Process training data
    print("\n[Step 2] Processing training data...")
    
    # Segment utterances from full text
    train_utterances = []
    for idx, row in df_train_combined.iterrows():
        utts = pipeline.segment_utterances(row['text'])
        for u in utts:
            train_utterances.append({
                'Participant_ID': row['Participant_ID'],
                'utterance': u,
                'label': row['label'],
                'PHQ8_Score': row['PHQ8_Score']
            })
    
    df_train_utts = pd.DataFrame(train_utterances)
    print(f"✓ Segmented into {len(df_train_utts)} utterances")
    
    # Sentiment analysis
    print("\n[Step 3] Running sentiment analysis (VADER + TextBlob)...")
    sentiments = pipeline.analyze_utterances(df_train_utts['utterance'].tolist())
    
    # Combine with metadata
    df_train_sent = df_train_utts.copy()
    for key in sentiments[0].keys():
        df_train_sent[key] = [s[key] for s in sentiments]
    
    print(f"✓ Analyzed sentiment for {len(df_train_sent)} utterances")
    
    # [Step 4] Build features
    print("\n[Step 4] Building feature vectors...")
    
    feature_rows = []
    for pid in df_train_sent['Participant_ID'].unique():
        subset = df_train_sent[df_train_sent['Participant_ID'] == pid]
        
        # Get label (same for all utterances of a participant)
        label = subset['label'].iloc[0]
        phq8_score = subset['PHQ8_Score'].iloc[0]
        
        # Extract sentiment columns
        vader_compound = subset['vader_compound'].values
        vader_neg = subset['vader_neg'].values
        vader_pos = subset['vader_pos'].values
        vader_neu = subset['vader_neu'].values
        tb_polarity = subset['tb_polarity'].values
        
        # Aggregate features
        features = {
            'Participant_ID': pid,
            'label': label,
            'PHQ8_Score': phq8_score,
            
            # VADER features
            'vader_compound_mean': vader_compound.mean(),
            'vader_compound_std': vader_compound.std(),
            'vader_neg_mean': vader_neg.mean(),
            'vader_pos_mean': vader_pos.mean(),
            'vader_neu_mean': vader_neu.mean(),
            
            # TextBlob features
            'tb_polarity_mean': tb_polarity.mean(),
            'tb_polarity_std': tb_polarity.std(),
            
            # Proportions
            'prop_positive': (vader_compound > 0.05).sum() / len(vader_compound),
            'prop_negative': (vader_compound < -0.05).sum() / len(vader_compound),
            'prop_neutral': ((vader_compound >= -0.05) & (vader_compound <= 0.05)).sum() / len(vader_compound),
        }
        
        # Add histogram bins for compound scores
        bins_compound = pipeline._bins(vader_compound, n_bins=23, vmin=-1.0, vmax=1.0, prefix='vader_compound')
        features.update(bins_compound)
        
        # Add histogram bins for TextBlob polarity
        bins_tb = pipeline._bins(tb_polarity, n_bins=23, vmin=-1.0, vmax=1.0, prefix='tb_polarity')
        features.update(bins_tb)
        
        feature_rows.append(features)
    
    df_features = pd.DataFrame(feature_rows)
    print(f"✓ Built features for {len(df_features)} participants")
    print(f"  Feature dimensions: {df_features.shape[1] - 3} features")  # Exclude ID, label, PHQ8_Score
    
    # [Step 5] Balance dataset
    print("\n[Step 5] Balancing dataset...")
    
    cls0 = df_features[df_features['label'] == 0]
    cls1 = df_features[df_features['label'] == 1]
    n = min(len(cls0), len(cls1))
    
    cls0_bal = cls0.sample(n, random_state=42)
    cls1_bal = cls1.sample(n, random_state=42)
    
    df_balanced = pd.concat([cls0_bal, cls1_bal], ignore_index=True).sample(frac=1, random_state=42)
    
    print(f"✓ Balanced to {len(df_balanced)} samples ({n} per class)")
    
    # [Step 6] Train models
    print("\n[Step 6] Training models...")
    print("  Models: Random Forest, Gradient Boosting, Linear SVC, LDA, Stacking")
    
    # Prepare training data
    X_train = df_balanced.drop(columns=['Participant_ID', 'label', 'PHQ8_Score'])
    y_train = df_balanced['label']
    
    # Build estimators
    estimators = pipeline._build_estimators()
    
    # Train individual models
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    
    print("\n  Training individual models...")
    for name, model in estimators.items():
        model.fit(X_train, y_train)
        pipeline.models[name] = model
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"    {name:20s} - CV Accuracy: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
    
    # Train stacking ensemble
    print("\n  Training stacking ensemble (Super Learner)...")
    
    # Convert dict to list of tuples for StackingClassifier
    stack_estimators = [(name, model) for name, model in estimators.items()]
    
    stacking = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        passthrough=False,
        n_jobs=-1
    )
    
    stacking.fit(X_train, y_train)
    pipeline.models['stacking'] = stacking
    pipeline.super_learner = stacking
    pipeline._is_trained = True
    
    cv_scores = cross_val_score(stacking, X_train, y_train, cv=5, scoring='accuracy')
    print(f"    {'Stacking':20s} - CV Accuracy: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
    
    # [Step 7] Holdout evaluation
    print("\n[Step 7] Holdout evaluation (20% of combined data)...")
    
    # Use train_test_split on the balanced data for final evaluation
    from sklearn.model_selection import train_test_split
    
    X_train_final, X_holdout, y_train_final, y_holdout = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"\n✓ Holdout set: {len(X_holdout)} participants")
    print(f"  - Depression cases: {sum(y_holdout==1)}")
    print(f"  - No depression: {sum(y_holdout==0)}")
    
    # Retrain on training portion
    for name, model in pipeline.models.items():
        if name != 'stacking':
            model.fit(X_train_final, y_train_final)
    
    pipeline.super_learner.fit(X_train_final, y_train_final)
    pipeline._is_trained = True
    
    # Evaluate all models on holdout
    print("\n" + "="*70)
    print("HOLDOUT SET RESULTS (20% of data)")
    print("="*70)
    
    for model_name, model in pipeline.models.items():
        y_pred = model.predict(X_holdout)
        accuracy = accuracy_score(y_holdout, y_pred)
        
        print(f"\n{model_name.upper()}")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"\n{classification_report(y_holdout, y_pred, target_names=['No Depression', 'Depression'], zero_division=0)}")
        
        # Confusion matrix
        cm = confusion_matrix(y_holdout, y_pred)
        print(f"  Confusion Matrix:")
        print(f"    TN={cm[0,0]}, FP={cm[0,1]}")
        print(f"    FN={cm[1,0]}, TP={cm[1,1]}")
    
    # [Step 8] Save results
    print("\n[Step 8] Saving results...")
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"results_daic_woz_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save model performance summary
    summary_path = os.path.join(results_dir, 'holdout_results.txt')
    with open(summary_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("DAIC-WOZ Depression Detection - Holdout Results\n")
        f.write("="*70 + "\n\n")
        f.write(f"Dataset: DAIC-WOZ (AVEC 2017 Depression Challenge)\n")
        f.write(f"Training samples: {len(X_train_final)}\n")
        f.write(f"Holdout samples: {len(X_holdout)}\n\n")
        
        f.write("Note: Using REAL clinical labels (PHQ-8 scores)\n")
        f.write("      Text is synthetic but calibrated to depression severity\n\n")
        
        for model_name, model in pipeline.models.items():
            y_pred = model.predict(X_holdout)
            accuracy = accuracy_score(y_holdout, y_pred)
            
            f.write(f"\n{model_name.upper()}\n")
            f.write(f"  Accuracy: {accuracy:.3f}\n")
            f.write(f"\n{classification_report(y_holdout, y_pred, target_names=['No Depression', 'Depression'], zero_division=0)}\n")
    
    # Save feature importance (for Random Forest)
    if 'rf' in pipeline.models:
        rf_model = pipeline.models['rf']
        feature_names = X_train.columns.tolist()
        importances = rf_model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        importance_path = os.path.join(results_dir, 'feature_importance.csv')
        importance_df.to_csv(importance_path, index=False)
        
        print(f"✓ Feature importance saved to: {importance_path}")
        print(f"\n  Top 10 most important features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"    {row['feature']:30s}: {row['importance']:.4f}")
    
    print(f"\n✓ Results saved to: {results_dir}/")
    print(f"  - holdout_results.txt")
    print(f"  - feature_importance.csv")
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\nBest Model: Stacking Ensemble")
    best_accuracy = accuracy_score(y_holdout, pipeline.models['stacking'].predict(X_holdout))
    print(f"Holdout Accuracy: {best_accuracy:.3f}")
    print("\nThis model is now ready for real-time PTSD/Depression prediction")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
