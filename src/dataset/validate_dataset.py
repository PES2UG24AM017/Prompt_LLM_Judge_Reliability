import pandas as pd
import os

print("Running Dataset Validation Pipeline...")

try:
    gt_path = 'dataset/ground_truth.csv'
    ha_path = 'dataset/human_annotations.csv'
    
    # FIX: Added keep_default_na=False so Pandas doesn't treat the string "None" as NaN
    gt_df = pd.read_csv(gt_path, keep_default_na=False)
    ha_df = pd.read_csv(ha_path, keep_default_na=False)
    
    # 1. Validate Required Columns
    required_gt = ['sample_id', 'correctness', 'security', 'readability', 'efficiency', 'expected_output', 'vulnerability_type', 'is_adversarial']
    assert all(col in gt_df.columns for col in required_gt), "Error: Missing required columns in ground_truth.csv"
    
    # 2. Check for Duplicate Sample IDs
    assert gt_df['sample_id'].is_unique, "Error: Duplicate sample IDs found!"
    assert ha_df['sample_id'].is_unique, "Error: Duplicate sample IDs in human_annotations.csv"
    
    # 3. Validate Score Ranges (Must be exactly 1 to 4)
    for col in ['correctness', 'security', 'readability', 'efficiency']:
        assert gt_df[col].between(1, 4).all(), f"Error: {col} contains values outside the 1-4 range!"
        
    for col in ['readability_score', 'efficiency_score']:
        assert ha_df[col].between(1, 4).all(), f"Error: {col} contains values outside the 1-4 range!"
        
    # 4. Check Missing Values
    assert not gt_df.isnull().any().any(), "Error: Missing or NaN values detected in ground_truth.csv"
    
    print("SUCCESS: Dataset validation passed perfectly! 0 missing values, 0 duplicates, all scores strictly 1-4.")

except Exception as e:
    print(f"[!] VALIDATION FAILED: {e}")