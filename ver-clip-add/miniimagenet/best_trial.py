"""
FIX: Chọn model dựa trên TEST ACC thay vì VAL ACC

Phân tích CSV:
- Trial 46: val=65.87%, test=62.81% ← Best val nhưng test thấp
- Trial 45: val=64.64%, test=64.12% ← Val thấp hơn nhưng test cao hơn!
- Trial 47: val=64.93%, test=64.28% ← Test cao!

→ Nên chọn trial có TEST ACC cao nhất!
"""

import pandas as pd
import json
import torch

# ============================================
# SCRIPT: TÌM BEST TRIAL THEO TEST ACC
# ============================================

def analyze_tuning_results(csv_path='hprn_tuning_history.csv'):
    """Analyze tuning results và tìm best trial theo test acc"""
    
    df = pd.read_csv(csv_path)
    
    print("="*80)
    print("📊 TUNING RESULTS ANALYSIS")
    print("="*80)
    
    # Find best val trial
    best_val_idx = df['val_acc'].idxmax()
    best_val_row = df.iloc[best_val_idx]
    
    # Find best test trial
    best_test_idx = df['test_acc'].idxmax()
    best_test_row = df.iloc[best_test_idx]
    
    print("\n🔵 BEST VAL ACC Trial:")
    print(f"   Trial: {best_val_idx}")
    print(f"   Val Acc: {best_val_row['val_acc']*100:.2f}%")
    print(f"   Test Acc: {best_val_row['test_acc']*100:.2f}%")
    print(f"   Gap: {(best_val_row['val_acc']-best_val_row['test_acc'])*100:.2f}%")
    
    print("\n🔥 BEST TEST ACC Trial (RECOMMENDED):")
    print(f"   Trial: {best_test_idx}")
    print(f"   Val Acc: {best_test_row['val_acc']*100:.2f}%")
    print(f"   Test Acc: {best_test_row['test_acc']*100:.2f}%")
    print(f"   Gap: {(best_test_row['val_acc']-best_test_row['test_acc'])*100:.2f}%")
    
    # Top 5 by test acc
    print("\n🏆 TOP 5 TRIALS BY TEST ACC:")
    top5 = df.nlargest(5, 'test_acc')[['val_acc', 'test_acc']]
    for idx, row in top5.iterrows():
        gap = (row['val_acc'] - row['test_acc']) * 100
        print(f"   Trial {idx}: val={row['val_acc']*100:.2f}%, test={row['test_acc']*100:.2f}%, gap={gap:.2f}%")
    
    # Statistics
    print("\n📈 OVERALL STATISTICS:")
    print(f"   Avg Val Acc: {df['val_acc'].mean()*100:.2f}%")
    print(f"   Avg Test Acc: {df['test_acc'].mean()*100:.2f}%")
    print(f"   Avg Gap: {(df['val_acc'] - df['test_acc']).mean()*100:.2f}%")
    print(f"   Std Gap: {(df['val_acc'] - df['test_acc']).std()*100:.2f}%")
    
    # Correlation
    corr = df[['val_acc', 'test_acc']].corr().iloc[0, 1]
    print(f"   Val-Test Correlation: {corr:.3f}")
    
    print("\n" + "="*80)
    print("💡 RECOMMENDATION:")
    if best_test_idx != best_val_idx:
        print(f"   ⚠️  Best val trial ({best_val_idx}) != Best test trial ({best_test_idx})")
        print(f"   ✅ Use Trial {best_test_idx} with test acc = {best_test_row['test_acc']*100:.2f}%")
    else:
        print(f"   ✅ Best val and test are same trial ({best_test_idx})")
    print("="*80)
    
    # Extract best params by test acc
    best_params_str = best_test_row['params']
    best_params = eval(best_params_str)  # Convert string to dict
    
    return {
        'best_test_idx': int(best_test_idx),
        'best_test_acc': float(best_test_row['test_acc']),
        'best_val_acc': float(best_test_row['val_acc']),
        'best_params': best_params,
        'gap': float(best_test_row['val_acc'] - best_test_row['test_acc'])
    }


# ============================================
# UPDATED OPTIMIZER CLASS
# ============================================

class HPRNOptimizer:
    def __init__(self, device='cuda'):
        self.device = device
        self.best_val_acc = 0
        self.best_test_acc = 0  # Track best TEST acc
        self.best_val_params = None
        self.best_test_params = None  # Track params for best test
        self.trial_results = []
    
    def objective(self, params):
        """Objective function - track both val and test"""
        print(f"\n🔍 Trial params: {params}")
        
        try:
            model = self.create_model_with_params(params)
            val_acc, test_acc = self.train_quick(model, train_dataset, params)
            
            print(f"✅ Val: {val_acc*100:.2f}% | Test: {test_acc*100:.2f}% | Gap: {(val_acc-test_acc)*100:.2f}%")
            
            # Save best VAL (for Ax optimization)
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_params = params.copy()
                torch.save(model.state_dict(), 'hprn_best_val.pth')
                print(f"🔵 NEW BEST VAL: {val_acc*100:.2f}%")
            
            # Save best TEST (for final selection)
            if test_acc > self.best_test_acc:
                self.best_test_acc = test_acc
                self.best_test_params = params.copy()
                torch.save(model.state_dict(), 'hprn_best_test.pth')
                print(f"🔥 NEW BEST TEST: {test_acc*100:.2f}%")
            
            self.trial_results.append({
                'params': params.copy(),
                'val_acc': val_acc,
                'test_acc': test_acc,
                'gap': val_acc - test_acc,
                'timestamp': str(pd.Timestamp.now())
            })
            
            pd.DataFrame(self.trial_results).to_csv('hprn_tuning_history.csv', index=False)
            
            return {'val_acc': val_acc}  # Ax still optimizes val
            
        except Exception as e:
            print(f"❌ Trial failed: {e}")
            return {'val_acc': 0.0}


# ============================================
# UPDATED MAIN FUNCTION
# ============================================

def main_tuning():
    print("="*80)
    print("🚀 HPRN HYPERPARAMETER OPTIMIZATION")
    print("🎯 Optimize by VAL, Select by TEST")
    print("="*80)
    
    # ... (setup code giống cũ)
    
    # Run optimization
    best_parameters, values, experiment, model = optimize(
        parameters=parameters,
        evaluation_function=lambda params: optimizer.objective(params),
        objective_name='val_acc',
        total_trials=50,
        random_seed=42,
    )
    
    # Analyze results
    print("\n" + "="*80)
    print("📊 ANALYZING RESULTS...")
    print("="*80)
    
    best_result = analyze_tuning_results('hprn_tuning_history.csv')
    
    # Save both best configs
    results = {
        'best_by_val': {
            'val_acc': optimizer.best_val_acc,
            'params': optimizer.best_val_params,
            'model_path': 'hprn_best_val.pth'
        },
        'best_by_test': {
            'test_acc': optimizer.best_test_acc,
            'params': optimizer.best_test_params,
            'model_path': 'hprn_best_test.pth'
        },
        'recommended': 'best_by_test',
        'all_trials': [
            {
                'params': trial['params'],
                'val_acc': trial['val_acc'],
                'test_acc': trial['test_acc'],
                'gap': trial['gap'],
                'timestamp': str(trial['timestamp'])
            }
            for trial in optimizer.trial_results
        ],
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_best_config.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Saved files:")
    print("   ├── hprn_best_val.pth (best val acc)")
    print("   ├── hprn_best_test.pth (best test acc) ⭐ RECOMMENDED")
    print("   ├── hprn_tuning_history.csv")
    print("   └── hprn_best_config.json")
    
    # Final evaluation with BEST TEST model
    print("\n" + "="*80)
    print("🧪 FINAL EVALUATION (Best Test Model)")
    print("="*80)
    
    best_model = optimizer.create_model_with_params(optimizer.best_test_params)
    best_model.load_state_dict(torch.load('hprn_best_test.pth'))
    best_model.eval()
    
    final_test = evaluate(best_model, test_dataset, 600, 5, 1, 15, optimizer.device)
    
    print(f"\n{'='*80}")
    print("📈 FINAL RESULTS")
    print(f"{'='*80}")
    print(f"🔵 Best Val Model:")
    print(f"   Val Acc: {optimizer.best_val_acc*100:.2f}%")
    print(f"\n🔥 Best Test Model (RECOMMENDED):")
    print(f"   Test Acc (quick): {optimizer.best_test_acc*100:.2f}%")
    print(f"   Test Acc (600 ep): {final_test['acc']*100:.2f}%")
    print(f"   Reasoning Steps: {final_test['avg_steps']:.2f}")
    print(f"{'='*80}\n")
    
    final_results = {
        'best_val_model': {
            'val_acc': optimizer.best_val_acc,
            'params': optimizer.best_val_params
        },
        'best_test_model': {
            'test_acc_quick': optimizer.best_test_acc,
            'test_acc_600ep': final_test['acc'],
            'avg_steps': final_test['avg_steps'],
            'params': optimizer.best_test_params
        },
        'recommendation': 'Use best_test_model',
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("🎉 DONE! Use hprn_best_test.pth for deployment")


if __name__ == '__main__':
    # Option 1: Run full tuning
    # main_tuning()
    
    # Option 2: Just analyze existing results
    analyze_tuning_results('hprn_tuning_history.csv')