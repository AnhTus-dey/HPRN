import pandas as pd
import json
import ast
from pathlib import Path

def extract_best_config():
    """
    Extract best configuration from tuning history CSV
    """
    # Read tuning history
    csv_path = Path('hprn_tuning_history.csv')
    if not csv_path.exists():
        print(f"❌ Error: {csv_path} not found!")
        return None
    
    df = pd.read_csv(csv_path)
    
    # Find best row by test_acc
    if 'test_acc' not in df.columns:
        print("❌ Error: 'test_acc' column not found in CSV!")
        return None
    
    best_idx = df['test_acc'].idxmax()
    best_row = df.iloc[best_idx]
    best_test_acc = best_row['test_acc']
    best_val_acc = best_row['val_acc']
    
    print("=" * 80)
    print("🎯 EXTRACTING BEST CONFIG FROM TUNING HISTORY")
    print("=" * 80)
    print(f"\n✓ Best Test Accuracy:  {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    print(f"✓ Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"✓ Trial Index: {best_idx}")
    print(f"✓ Timestamp: {best_row['timestamp']}\n")
    
    # Parse the params column (it's stored as a string representation of a dict)
    params_str = best_row['params']
    modifications_str = best_row['param_modifications']
    
    try:
        # Safely evaluate the string as a Python dictionary
        extracted_config = ast.literal_eval(params_str)
        modifications = ast.literal_eval(modifications_str)
        
        print("📋 BEST CONFIGURATION:")
        print("-" * 80)
        
        # Sort by parameter name for consistent display
        for param_name in sorted(extracted_config.keys()):
            value = extracted_config[param_name]
            mod = modifications.get(param_name, 'N/A')
            
            # Format the value appropriately
            if isinstance(value, float):
                if value < 0.001:
                    value_str = f"{value:.2e}"
                else:
                    value_str = f"{value:.6f}" if value < 1 else f"{value:.2f}"
            else:
                value_str = str(value)
            
            print(f"   {param_name:15} = {value_str:>12}    (modified: {mod})")
        
        print("-" * 80)
        
        # Save config to JSON
        config_path = Path('hprn_best_config_extracted.json')
        with open(config_path, 'w') as f:
            json.dump(extracted_config, f, indent=2)
        
        print(f"\n✅ Config saved to: {config_path}")
        
        # Also save a more detailed report
        report = {
            'config': extracted_config,
            'modifications': modifications,
            'performance': {
                'test_acc': float(best_test_acc),
                'val_acc': float(best_val_acc),
                'trial_index': int(best_idx),
                'timestamp': str(best_row['timestamp'])
            }
        }
        
        report_path = Path('hprn_best_config_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✅ Detailed report saved to: {report_path}\n")
        
        return extracted_config
        
    except Exception as e:
        print(f"❌ Error parsing parameters: {e}")
        print(f"   params string: {params_str[:100]}...")
        return None

def compare_with_default():
    """
    Compare best config with default config
    """
    DEFAULT_CONFIG = {
        'lr_main': 1e-3,
        'lr_backbone': 1e-4,
        'd_coarse': 64,
        'd_fine': 64,
        'tau': 0.1,
        'lambda_mix': 0.5,
        'k_max': 5,
        'loss_div': 0.05,
        'loss_ortho': 0.03,
        'loss_align': 1.0,
        'n_episodes': 200
    }
    
    config_path = Path('hprn_best_config_extracted.json')
    if not config_path.exists():
        return
    
    with open(config_path) as f:
        best_config = json.load(f)
    
    print("\n" + "=" * 80)
    print("📊 COMPARISON: BEST CONFIG vs DEFAULT CONFIG")
    print("=" * 80)
    print(f"{'Parameter':<15} {'Default':>15} {'Best':>15} {'Change':>20}")
    print("-" * 80)
    
    for param_name in sorted(DEFAULT_CONFIG.keys()):
        default_val = DEFAULT_CONFIG[param_name]
        best_val = best_config.get(param_name, default_val)
        
        # Calculate the ratio/difference
        if isinstance(default_val, (int, float)) and default_val != 0:
            ratio = best_val / default_val
            if ratio > 1:
                change = f"×{ratio:.2f}"
            elif ratio < 1:
                change = f"÷{1/ratio:.2f}"
            else:
                change = "same"
        else:
            change = "N/A"
        
        # Format values
        if isinstance(default_val, float):
            if default_val < 0.001:
                default_str = f"{default_val:.2e}"
                best_str = f"{best_val:.2e}"
            else:
                default_str = f"{default_val:.6f}" if default_val < 1 else f"{default_val:.2f}"
                best_str = f"{best_val:.6f}" if best_val < 1 else f"{best_val:.2f}"
        else:
            default_str = str(default_val)
            best_str = str(best_val)
        
        print(f"{param_name:<15} {default_str:>15} {best_str:>15} {change:>20}")
    
    print("-" * 80)

if __name__ == '__main__':
    config = extract_best_config()
    if config:
        compare_with_default()
        print("\n" + "=" * 80)
        print("✨ READY TO USE")
        print("=" * 80)
        print("\nLoad in your training script:")
        print("""
import json
with open('hprn_best_config_extracted.json') as f:
    config = json.load(f)
    
# Example usage:
lr_main = config['lr_main']
lr_backbone = config['lr_backbone']
# ... etc
        """)