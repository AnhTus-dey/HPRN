"""
HPRN Interpretability Analysis - Complete All-in-One Script
============================================================
Giải quyết 3 vấn đề interpretability cho IEEE TMM Paper:
1. GRU hidden states visualization
2. Symbolic rules analysis  
3. Qualitative prediction examples

Usage:
    # With trained model
    python hprn_interpretability_complete.py --model_path hprn_text_aware_best.pth
    
    # Demo mode (no model needed)
    python hprn_interpretability_complete.py --demo

Requirements:
    pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm
"""

import argparse
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tqdm import tqdm


# ============================================================================
# INTERPRETABILITY ANALYZER CLASS
# ============================================================================

class InterpretabilityAnalyzer:
    """Complete interpretability analysis for HPRN"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        
    def visualize_gru_trajectory(self, support_x, support_y, query_x, query_y, 
                                 query_idx=0, save_path='gru_trajectory.png'):
        """Visualize GRU hidden state evolution through reasoning steps"""
        with torch.no_grad():
            (logits, R_sym, h_chain, attn_w, uncert, w, 
             proto_logits, reason_logits) = self.model(
                support_x, support_y, query_x, return_steps=True
            )
            
        h_states = torch.stack(h_chain)[:, query_idx, :].cpu().numpy()
        n_steps = h_states.shape[0]
        
        # PCA to 2D
        pca = PCA(n_components=2)
        h_2d = pca.fit_transform(h_states)
        
        true_label = query_y[query_idx].item()
        pred_label = logits[query_idx].argmax().item()
        confidence = F.softmax(logits[query_idx], dim=0).max().item()
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: Trajectory
        ax = axes[0]
        colors = plt.cm.viridis(np.linspace(0, 1, n_steps))
        
        for i in range(n_steps - 1):
            ax.arrow(h_2d[i, 0], h_2d[i, 1], 
                    h_2d[i+1, 0] - h_2d[i, 0],
                    h_2d[i+1, 1] - h_2d[i, 1],
                    head_width=0.05, head_length=0.08, 
                    fc=colors[i], ec=colors[i], alpha=0.7)
        
        ax.scatter(h_2d[0, 0], h_2d[0, 1], c='green', s=200, 
                  marker='o', label='h₀ (Initial)', zorder=5, edgecolors='black')
        ax.scatter(h_2d[-1, 0], h_2d[-1, 1], c='red', s=200, 
                  marker='*', label=f'h_{n_steps-1} (Final)', zorder=5, edgecolors='black')
        
        for i, (x, y) in enumerate(h_2d):
            ax.text(x, y, f'{i}', fontsize=9, ha='center', va='center', 
                   color='white', weight='bold')
        
        ax.set_xlabel('PC1', fontsize=12)
        ax.set_ylabel('PC2', fontsize=12)
        ax.set_title(f'GRU Reasoning Trajectory\nTrue: {true_label} | Pred: {pred_label} | Conf: {confidence:.2%}',
                    fontsize=13, weight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Right: Uncertainty
        ax = axes[1]
        ax.plot(range(len(uncert)), uncert, marker='o', linewidth=2, 
               markersize=8, color='steelblue')
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, 
                  label='Stopping threshold (ε=0.5)')
        ax.fill_between(range(len(uncert)), 0, uncert, alpha=0.3, color='steelblue')
        
        ax.set_xlabel('Reasoning Step', fontsize=12)
        ax.set_ylabel('Entropy (Uncertainty)', fontsize=12)
        ax.set_title('Uncertainty Evolution', fontsize=13, weight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(len(uncert)))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
        
        return {
            'n_steps': n_steps,
            'uncertainties': [float(u) for u in uncert],  # Convert to float
            'true_label': true_label,
            'pred_label': pred_label,
            'confidence': confidence,
            'pca_variance': pca.explained_variance_ratio_.tolist()
        }
    
    def visualize_hidden_state_clusters(self, test_loader, n_episodes=50, 
                                        save_path='gru_clusters.png'):
        """Cluster analysis of final hidden states"""
        all_h_final = []
        all_preds = []
        all_true = []
        
        with torch.no_grad():
            for ep in range(n_episodes):
                support_x, support_y, query_x, query_y, _ = test_loader.sample_episode()
                support_x = support_x.to(self.device)
                support_y = support_y.to(self.device)
                query_x = query_x.to(self.device)
                query_y = query_y.to(self.device)
                
                (logits, _, h_chain, _, _, _, _, _) = self.model(
                    support_x, support_y, query_x, return_steps=True
                )
                
                h_final = h_chain[-1].cpu().numpy()
                preds = logits.argmax(dim=1).cpu().numpy()
                true = query_y.cpu().numpy()
                
                all_h_final.append(h_final)
                all_preds.append(preds)
                all_true.append(true)
        
        all_h_final = np.concatenate(all_h_final, axis=0)
        all_preds = np.concatenate(all_preds, axis=0)
        all_true = np.concatenate(all_true, axis=0)
        
        # t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        h_2d = tsne.fit_transform(all_h_final)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: Color by predicted class
        ax = axes[0]
        scatter = ax.scatter(h_2d[:, 0], h_2d[:, 1], c=all_preds, 
                           cmap='tab10', s=30, alpha=0.7, edgecolors='black', linewidth=0.3)
        ax.set_title('Hidden States by Predicted Class', fontsize=13, weight='bold')
        ax.set_xlabel('t-SNE 1', fontsize=12)
        ax.set_ylabel('t-SNE 2', fontsize=12)
        plt.colorbar(scatter, ax=ax, label='Predicted Class')
        
        # Right: Color by correctness
        ax = axes[1]
        correct = (all_preds == all_true).astype(int)
        colors = ['red' if c == 0 else 'green' for c in correct]
        ax.scatter(h_2d[:, 0], h_2d[:, 1], c=colors, s=30, alpha=0.7, 
                  edgecolors='black', linewidth=0.3)
        ax.set_title('Hidden States by Correctness', fontsize=13, weight='bold')
        ax.set_xlabel('t-SNE 1', fontsize=12)
        ax.set_ylabel('t-SNE 2', fontsize=12)
        
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='green', label='Correct'),
                          Patch(facecolor='red', label='Wrong')]
        ax.legend(handles=legend_elements, loc='best', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
        
        acc = (all_preds == all_true).mean()
        return {'accuracy': acc, 'n_samples': len(all_h_final)}
    
    def analyze_symbolic_rules(self, test_loader, n_episodes=100, 
                               save_path='symbolic_rules.png'):
        """Analyze binary rule patterns and correlations"""
        all_rules = []
        all_preds = []
        all_correct = []
        
        with torch.no_grad():
            for ep in range(n_episodes):
                support_x, support_y, query_x, query_y, _ = test_loader.sample_episode()
                support_x = support_x.to(self.device)
                support_y = support_y.to(self.device)
                query_x = query_x.to(self.device)
                query_y = query_y.to(self.device)
                
                (logits, R_sym, _, _, _, _, _, _) = self.model(
                    support_x, support_y, query_x, return_steps=True
                )
                
                rules = R_sym.cpu().numpy()
                preds = logits.argmax(dim=1).cpu().numpy()
                correct = (preds == query_y.cpu().numpy()).astype(int)
                
                all_rules.append(rules)
                all_preds.append(preds)
                all_correct.append(correct)
        
        all_rules = np.concatenate(all_rules, axis=0)
        all_preds = np.concatenate(all_preds, axis=0)
        all_correct = np.concatenate(all_correct, axis=0)
        
        d_rule = all_rules.shape[1]
        rule_freq = all_rules.mean(axis=0)
        
        # Compute correlation with NaN handling
        rule_correct_corr = []
        for i in range(d_rule):
            # Check if rule has variance (not constant)
            if all_rules[:, i].std() > 0 and all_correct.std() > 0:
                corr = np.corrcoef(all_rules[:, i], all_correct)[0, 1]
                rule_correct_corr.append(corr if not np.isnan(corr) else 0.0)
            else:
                rule_correct_corr.append(0.0)  # Constant rule has no correlation
        rule_correct_corr = np.array(rule_correct_corr)
        
        top_k = 10
        top_indices = np.argsort(np.abs(rule_correct_corr))[-top_k:][::-1]
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Top-left: Heatmap
        ax = axes[0, 0]
        sns.heatmap(all_rules[:100, :].T, cmap='RdYlGn', cbar_kws={'label': 'Activation'}, 
                   ax=ax, xticklabels=False, yticklabels=5)
        ax.set_title('Rule Activation Patterns (100 Queries)', fontsize=12, weight='bold')
        ax.set_xlabel('Query Samples', fontsize=11)
        ax.set_ylabel('Rule Dimension', fontsize=11)
        
        # Top-right: Frequency
        ax = axes[0, 1]
        ax.bar(range(d_rule), rule_freq, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Threshold (0.5)')
        ax.set_xlabel('Rule Dimension', fontsize=11)
        ax.set_ylabel('Activation Frequency', fontsize=11)
        ax.set_title('Rule Activation Frequency', fontsize=12, weight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Bottom-left: Correlation
        ax = axes[1, 0]
        colors = ['green' if c > 0 else 'red' for c in rule_correct_corr]
        ax.bar(range(d_rule), rule_correct_corr, color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(y=0, color='black', linewidth=1)
        ax.set_xlabel('Rule Dimension', fontsize=11)
        ax.set_ylabel('Correlation with Correctness', fontsize=11)
        ax.set_title('Which Rules Predict Correct Answers?', fontsize=12, weight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Bottom-right: Top rules
        ax = axes[1, 1]
        top_corrs = rule_correct_corr[top_indices]
        top_colors = ['green' if c > 0 else 'red' for c in top_corrs]
        ax.barh(range(top_k), top_corrs, color=top_colors, alpha=0.7, edgecolor='black')
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([f'Rule {i}' for i in top_indices])
        ax.set_xlabel('Correlation with Correctness', fontsize=11)
        ax.set_title(f'Top {top_k} Discriminative Rules', fontsize=12, weight='bold')
        ax.axvline(x=0, color='black', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
        
        # Print interpretation
        print("\n" + "="*60)
        print("SYMBOLIC RULES INTERPRETATION")
        print("="*60)
        print(f"Total rules: {d_rule}")
        print(f"Active rules (freq > 0.5): {(rule_freq > 0.5).sum()}")
        print(f"Discriminative rules (|corr| > 0.1): {(np.abs(rule_correct_corr) > 0.1).sum()}")
        print(f"\nTop {top_k} discriminative rules:")
        for i, idx in enumerate(top_indices):
            corr = rule_correct_corr[idx]
            freq = rule_freq[idx]
            
            if abs(corr) < 0.01:  # Essentially zero correlation
                interpretation = "⚪ No predictive power (constant or random)"
            elif corr > 0:
                interpretation = "✅ Positive evidence"
            else:
                interpretation = "❌ Negative evidence"
            
            print(f"  Rule {idx:2d}: corr={corr:+.3f}, freq={freq:.3f} → {interpretation}")
        
        return {
            'rule_freq': rule_freq.tolist(),  # Convert to list for JSON
            'rule_corr': rule_correct_corr.tolist(),
            'top_discriminative': top_indices.tolist(),
            'n_active': int((rule_freq > 0.5).sum()),
            'n_discriminative': int((np.abs(rule_correct_corr) > 0.1).sum())
        }
    
    def explain_prediction(self, support_x, support_y, query_x, query_y, 
                          query_idx=0, class_names=None, 
                          save_path='prediction_explanation.png'):
        """Detailed explanation of why model predicted class X"""
        with torch.no_grad():
            (logits, R_sym, h_chain, attn_w, uncert, w, 
             proto_logits, reason_logits) = self.model(
                support_x, support_y, query_x, return_steps=True
            )
        
        n_way = logits.shape[1]
        true_label = query_y[query_idx].item()
        pred_label = logits[query_idx].argmax().item()
        
        final_probs = F.softmax(logits[query_idx], dim=0).cpu().numpy()
        proto_probs = F.softmax(proto_logits[query_idx], dim=0).cpu().numpy()
        reason_probs = F.softmax(reason_logits[query_idx], dim=0).cpu().numpy()
        
        weights_q = w[query_idx].cpu().numpy()
        gamma = torch.sigmoid(self.model.combine_weight).item()
        
        if class_names is None:
            class_names = [f'Class {i}' for i in range(n_way)]
        
        # Plot
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Row 1: Query image
        ax = fig.add_subplot(gs[0, 0])
        query_img = query_x[query_idx].cpu().permute(1, 2, 0).numpy()
        query_img = (query_img - query_img.min()) / (query_img.max() - query_img.min())
        ax.imshow(query_img)
        ax.set_title(f'Query\nTrue: {class_names[true_label]}\nPred: {class_names[pred_label]}', 
                    fontsize=11, weight='bold', 
                    color='green' if true_label == pred_label else 'red')
        ax.axis('off')
        
        # Support prototypes
        for i in range(min(n_way, 5)):
            ax = fig.add_subplot(gs[0, 1 + i//3])
            support_idx = torch.where(support_y == i)[0]
            if len(support_idx) > 0:
                sup_img = support_x[support_idx[0]].cpu().permute(1, 2, 0).numpy()
                sup_img = (sup_img - sup_img.min()) / (sup_img.max() - sup_img.min())
                ax.imshow(sup_img)
                ax.set_title(f'Proto {i}\n{class_names[i]}', fontsize=9)
            ax.axis('off')
        
        # Row 2: Probability breakdown
        ax = fig.add_subplot(gs[1, :])
        x = np.arange(n_way)
        width = 0.25
        
        ax.bar(x - width, proto_probs, width, label=f'Prototype ({gamma:.2f})', 
              color='steelblue', alpha=0.8, edgecolor='black')
        ax.bar(x, reason_probs, width, label=f'Reasoning ({1-gamma:.2f})', 
              color='orange', alpha=0.8, edgecolor='black')
        ax.bar(x + width, final_probs, width, label='Final', 
              color='green', alpha=0.8, edgecolor='black')
        
        ax.axvline(x=true_label, color='blue', linestyle='--', linewidth=2, 
                  alpha=0.5, label='True')
        ax.axvline(x=pred_label, color='red', linestyle='--', linewidth=2, 
                  alpha=0.5, label='Predicted')
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Probability', fontsize=12)
        ax.set_title('Prediction Breakdown: Prototype vs Reasoning', fontsize=13, weight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        # Row 3: Details
        ax = fig.add_subplot(gs[2, 0])
        ax.bar(range(n_way), weights_q, color='purple', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Class', fontsize=11)
        ax.set_ylabel('Attention Weight', fontsize=11)
        ax.set_title('Attention to Prototypes', fontsize=12, weight='bold')
        ax.set_xticks(range(n_way))
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 1])
        ax.plot(range(len(uncert)), uncert, marker='o', linewidth=2, 
               markersize=8, color='coral')
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Threshold')
        ax.set_xlabel('Reasoning Step', fontsize=11)
        ax.set_ylabel('Uncertainty', fontsize=11)
        ax.set_title('Reasoning Convergence', fontsize=12, weight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 2])
        ax.axis('off')
        
        explanation = f"""
DECISION EXPLANATION
{'='*30}

Query: {class_names[true_label]}
Predicted: {class_names[pred_label]}
Confidence: {final_probs[pred_label]:.1%}

REASONING PATH:
1. Prototype Match:
   Top: {class_names[proto_probs.argmax()]}
   Score: {proto_probs.max():.1%}

2. Reasoning Refinement:
   Steps: {len(uncert)}
   Adjusted: {class_names[reason_probs.argmax()]}
   Score: {reason_probs.max():.1%}

3. Final (γ={gamma:.2f}):
   Winner: {class_names[pred_label]}
   Conf: {final_probs[pred_label]:.1%}

KEY EVIDENCE:
• Attention: {weights_q.max():.1%} → {class_names[weights_q.argmax()]}
• Uncertainty: {uncert[-1]:.3f}
• Agreement: {'✅ Proto+Reason' if proto_probs.argmax() == reason_probs.argmax() else '⚠️ Disagreement'}
"""
        ax.text(0.05, 0.95, explanation, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
        
        return {
            'true': true_label,
            'pred': pred_label,
            'correct': true_label == pred_label,
            'confidence': float(final_probs[pred_label]),
            'n_steps': len(uncert),
            'proto_top': int(proto_probs.argmax()),
            'reason_top': int(reason_probs.argmax()),
            'agreement': proto_probs.argmax() == reason_probs.argmax()
        }
    
    def generate_failure_cases(self, test_loader, n_episodes=100):
        """Analyze where and why model fails"""
        failures = []
        total_queries = 0
        
        with torch.no_grad():
            for ep in range(n_episodes):
                support_x, support_y, query_x, query_y, _ = test_loader.sample_episode()
                support_x = support_x.to(self.device)
                support_y = support_y.to(self.device)
                query_x = query_x.to(self.device)
                query_y = query_y.to(self.device)
                
                total_queries += len(query_y)
                
                (logits, _, h_chain, _, uncert, _, 
                 proto_logits, reason_logits) = self.model(
                    support_x, support_y, query_x, return_steps=True
                )
                
                preds = logits.argmax(dim=1)
                probs = F.softmax(logits, dim=1)
                
                for i in range(len(query_y)):
                    if preds[i] != query_y[i]:
                        failures.append({
                            'confidence': probs[i, preds[i]].item(),
                            'uncertainty': uncert[-1] if len(uncert) > 0 else 0,
                            'n_steps': len(h_chain),
                            'proto_pred': proto_logits[i].argmax().item(),
                            'reason_pred': reason_logits[i].argmax().item(),
                        })
        
        print(f"\n[INFO] Found {len(failures)} failures in {total_queries} queries")
        print(f"Error rate: {len(failures) / total_queries * 100:.1f}%")
        
        if len(failures) == 0:
            return {'n_failures': 0, 'error_rate': 0.0}
        
        proto_reason_disagree = sum(1 for f in failures if f['proto_pred'] != f['reason_pred'])
        high_conf_wrong = sum(1 for f in failures if f['confidence'] > 0.8)
        avg_uncertainty = np.mean([f['uncertainty'] for f in failures])
        
        print("\nFAILURE PATTERNS:")
        print(f"• Proto-Reason disagreement: {proto_reason_disagree}/{len(failures)} "
              f"({proto_reason_disagree/len(failures)*100:.1f}%)")
        print(f"• High confidence wrong (>80%): {high_conf_wrong}/{len(failures)} "
              f"({high_conf_wrong/len(failures)*100:.1f}%)")
        print(f"• Average final uncertainty: {avg_uncertainty:.3f}")
        
        return {
            'n_failures': len(failures),
            'total_queries': total_queries,
            'error_rate': float(len(failures) / total_queries),
            'proto_reason_disagree_rate': float(proto_reason_disagree / len(failures)),
            'high_conf_wrong_rate': float(high_conf_wrong / len(failures)),
            'avg_uncertainty': float(avg_uncertainty)
        }


# ============================================================================
# FULL PAPER ANALYSIS RUNNER
# ============================================================================

def run_full_paper_analysis(model, test_loader, test_dataset, device='cuda', 
                            output_dir='paper_figures', n_episodes=200):
    """Complete analysis for IEEE TMM Section V-D"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("FULL PAPER ANALYSIS - IEEE TMM Section V-D")
    print("="*70)
    
    analyzer = InterpretabilityAnalyzer(model, device=device)
    results = {}
    
    # 1. GRU Trajectories
    print("\n[1/5] GRU trajectory analysis...")
    support_x, support_y, query_x, query_y, _ = test_loader.sample_episode()
    support_x = support_x.to(device)
    support_y = support_y.to(device)
    query_x = query_x.to(device)
    query_y = query_y.to(device)
    
    r1 = analyzer.visualize_gru_trajectory(support_x, support_y, query_x, query_y,
                                          save_path=f'{output_dir}/fig_gru_trajectory.png')
    results['trajectory'] = r1
    
    # 2. Hidden State Clusters
    print("\n[2/5] Hidden state clustering...")
    r2 = analyzer.visualize_hidden_state_clusters(test_loader, n_episodes=min(50, n_episodes),
                                                  save_path=f'{output_dir}/fig_hidden_clusters.png')
    results['clusters'] = r2
    
    # 3. Symbolic Rules
    print("\n[3/5] Symbolic rules analysis...")
    r3 = analyzer.analyze_symbolic_rules(test_loader, n_episodes=min(100, n_episodes),
                                        save_path=f'{output_dir}/fig_symbolic_rules.png')
    results['rules'] = r3
    
    # 4. Prediction Explanations
    print("\n[4/5] Prediction explanations...")
    support_x, support_y, query_x, query_y, selected_classes = test_loader.sample_episode()
    support_x = support_x.to(device)
    support_y = support_y.to(device)
    query_x = query_x.to(device)
    query_y = query_y.to(device)
    
    class_names = test_dataset.get_class_names(selected_classes)
    r4 = analyzer.explain_prediction(support_x, support_y, query_x, query_y,
                                    class_names=class_names,
                                    save_path=f'{output_dir}/fig_prediction_explain.png')
    results['explanation'] = r4
    
    # 5. Failure Analysis
    print("\n[5/5] Failure case analysis...")
    r5 = analyzer.generate_failure_cases(test_loader, n_episodes=min(100, n_episodes))
    results['failures'] = r5
    
    # Validation check
    if r5['error_rate'] > 1.0:
        print(f"\n⚠️  WARNING: Error rate {r5['error_rate']*100:.1f}% is suspicious (>100%)")
        print("    This may indicate a bug in episode sampling or model output")
        print("    Results are still saved, but please verify manually")
    
    # Save statistics with proper JSON serialization with proper JSON serialization
    stats_file = f'{output_dir}/interpretability_stats.json'
    
    # Helper function to convert numpy types
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert_to_serializable(results)
    
    with open(stats_file, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print(f"\n✅ Saved statistics: {stats_file}")
    
    # Generate LaTeX table
    latex_table = f"""\\begin{{table}}[t]
\\centering
\\caption{{Interpretability Analysis Statistics}}
\\label{{tab:interpretability}}
\\begin{{tabular}}{{lc}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
\\multicolumn{{2}}{{l}}{{\\textit{{GRU Reasoning}}}} \\\\
Steps taken & {r1['n_steps']} \\\\
Confidence & {r1['confidence']:.1%} \\\\
\\midrule
\\multicolumn{{2}}{{l}}{{\\textit{{Hidden State Clustering}}}} \\\\
t-SNE accuracy & {r2['accuracy']*100:.1f}\\% \\\\
Samples analyzed & {r2['n_samples']} \\\\
\\midrule
\\multicolumn{{2}}{{l}}{{\\textit{{Symbolic Rules}}}} \\\\
Active rules & {r3['n_active']}/64 \\\\
Discriminative & {r3['n_discriminative']}/64 \\\\
\\midrule
\\multicolumn{{2}}{{l}}{{\\textit{{Failure Analysis}}}} \\\\
Error rate & {r5['error_rate']*100:.1f}\\% \\\\
Proto-Reason disagree & {r5.get('proto_reason_disagree_rate', 0)*100:.1f}\\% \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    
    latex_file = f'{output_dir}/interpretability_table.tex'
    with open(latex_file, 'w') as f:
        f.write(latex_table)
    print(f"✅ Generated LaTeX table: {latex_file}")
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\nGenerated files in {output_dir}/:")
    print("  ├── fig_gru_trajectory.png")
    print("  ├── fig_hidden_clusters.png")
    print("  ├── fig_symbolic_rules.png")
    print("  ├── fig_prediction_explain.png")
    print("  ├── interpretability_stats.json")
    print("  └── interpretability_table.tex")
    
    return results


# ============================================================================
# DEMO MODE (NO MODEL REQUIRED)
# ============================================================================

class MockHPRN(nn.Module):
    """Mock model for demo"""
    def __init__(self, n_way=5):
        super().__init__()
        self.combine_weight = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, support_x, support_y, query_x, return_steps=False):
        n_query = query_x.shape[0]
        n_way = 5
        d_alpha = 256
        
        logits = torch.randn(n_query, n_way)
        R_sym = (torch.randn(n_query, 64) > 0.3).float()
        
        h_chain = []
        for step in range(5):
            if step == 0:
                h = torch.randn(n_query, d_alpha)
            else:
                h = h_chain[-1] * 0.7 + torch.randn(n_query, d_alpha) * 0.3
            h_chain.append(h)
        
        attn_w = torch.softmax(torch.randn(n_query, 5), dim=1)
        uncert = [1.5, 1.2, 0.9, 0.6, 0.3]
        w = torch.softmax(torch.randn(n_query, n_way), dim=1)
        proto_logits = logits + torch.randn(n_query, n_way) * 0.3
        reason_logits = logits + torch.randn(n_query, n_way) * 0.3
        
        if return_steps:
            return (logits, R_sym, h_chain, attn_w, uncert, w, proto_logits, reason_logits)
        return logits


class MockSampler:
    def sample_episode(self):
        support_x = torch.randn(5, 3, 84, 84)
        support_y = torch.arange(5)
        query_x = torch.randn(15, 3, 84, 84)
        query_y = torch.randint(0, 5, (15,))
        return support_x, support_y, query_x, query_y, list(range(5))


class MockDataset:
    def get_class_names(self, indices):
        names = ['bear', 'apple', 'bicycle', 'butterfly', 'flower',
                'cat', 'dog', 'bird', 'fish', 'tree']
        return [names[i] for i in indices]


def run_demo():
    """Run demo with mock data"""
    print("\n" + "="*70)
    print("DEMO MODE - Testing with Mock Data")
    print("="*70)
    
    model = MockHPRN()
    test_loader = MockSampler()
    test_dataset = MockDataset()
    
    results = run_full_paper_analysis(
        model, test_loader, test_dataset,
        device='cpu', output_dir='demo_figures', n_episodes=20
    )
    
    print("\n✅ Demo complete! Check demo_figures/ for outputs")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='HPRN Interpretability Analysis for IEEE TMM Paper'
    )
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model weights')
    parser.add_argument('--output_dir', type=str, default='paper_figures',
                       help='Output directory')
    parser.add_argument('--n_episodes', type=int, default=200,
                       help='Number of test episodes')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device: cuda, cpu, or auto')
    parser.add_argument('--demo', action='store_true',
                       help='Run demo mode with mock data')
    
    args = parser.parse_args()
    
    if args.demo:
        run_demo()
        return
    
    if args.model_path is None:
        print("\n❌ Error: --model_path required (or use --demo)")
        print("\nUsage:")
        print("  python script.py --model_path hprn_best.pth")
        print("  python script.py --demo")
        return
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"\n[INFO] Device: {device}")
    
    # Import model classes (adjust path as needed)
    try:
        from test_clip import TextAwareHPRN, CIFARFSDataset, FewShotSampler
        import torchvision.transforms as transforms
    except ImportError:
        print("\n❌ Error: Could not import HPRN modules")
        print("Make sure hprn_text_aware.py is in the same directory")
        print("\nOr run in demo mode: python script.py --demo")
        return
    
    # Load model
    print(f"[INFO] Loading model from {args.model_path}...")
    model = TextAwareHPRN(n_way=5, k_max=5, device=device).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("✅ Model loaded")
    
    # Load dataset
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                           std=[0.2675, 0.2565, 0.2761])
    ])
    test_dataset = CIFARFSDataset(split='test', transform=transform)
    test_loader = FewShotSampler(test_dataset, n_way=5, k_shot=1, n_query=15)
    print("✅ Dataset loaded")
    
    # Run analysis
    results = run_full_paper_analysis(
        model, test_loader, test_dataset,
        device=device, output_dir=args.output_dir, n_episodes=args.n_episodes
    )
    
    print(f"\n🚀 Ready for IEEE TMM submission!")


if __name__ == '__main__':
    main()