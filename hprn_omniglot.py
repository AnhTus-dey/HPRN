"""
HPRN Hyperparameter Optimization for Omniglot
✅ 5-Fold Cross Validation
✅ Bayesian Optimization với Ax Platform
✅ Auto-download Omniglot dataset
✅ 50 trials → Tối ưu 95%+ 5-way 1-shot accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, Subset
import torchvision.transforms as transforms
from torchvision.datasets import Omniglot
from torchvision.models import resnet18
from PIL import Image
import numpy as np
import random
from tqdm import tqdm
from collections import defaultdict
import json
import pandas as pd
from sklearn.model_selection import KFold


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(42)


# ============================================
# OMNIGLOT DATASET WRAPPER
# ============================================
class OmniglotFewShot(Dataset):
    """Wrapper for Omniglot to work with few-shot learning"""
    def __init__(self, omniglot_dataset):
        self.dataset = omniglot_dataset
        self.data = []
        self.targets = []
        
        # Extract all samples
        for idx in range(len(omniglot_dataset)):
            img, label = omniglot_dataset[idx]
            self.data.append(img)
            self.targets.append(label)
        
        self.classes = sorted(set(self.targets))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Remap targets to 0-indexed
        self.targets = [self.class_to_idx[t] for t in self.targets]
        
        print(f"[INFO] Omniglot: {len(self.classes)} classes, {len(self.data)} images")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
    
    def get_class_names(self, class_indices):
        """Get class names (for compatibility)"""
        return [f"class_{idx}" for idx in class_indices]


class FewShotSampler:
    def __init__(self, dataset, n_way=5, k_shot=1, n_query=15):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        
        self.class_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            self.class_to_indices[label].append(idx)
        
        # Filter classes with enough samples
        min_samples = self.k_shot + self.n_query
        self.classes = [cls for cls, indices in self.class_to_indices.items() 
                        if len(indices) >= min_samples]
        
        if len(self.classes) < self.n_way:
            raise ValueError(f"Not enough classes with {min_samples} samples. "
                           f"Found {len(self.classes)}, need {self.n_way}")
    
    def sample_episode(self):
        selected_classes = random.sample(self.classes, self.n_way)
        
        support_x, support_y = [], []
        query_x, query_y = [], []
        
        for i, cls in enumerate(selected_classes):
            indices = self.class_to_indices[cls]
            # Use replacement if not enough samples
            replace = len(indices) < (self.k_shot + self.n_query)
            selected = random.choices(indices, k=self.k_shot + self.n_query) if replace else random.sample(indices, self.k_shot + self.n_query)
            
            for idx in selected[:self.k_shot]:
                img, _ = self.dataset[idx]
                support_x.append(img)
                support_y.append(i)
            
            for idx in selected[self.k_shot:]:
                img, _ = self.dataset[idx]
                query_x.append(img)
                query_y.append(i)
        
        if len(support_x) == 0:
            dummy_img = torch.zeros_like(query_x[0])
            support_x = torch.stack([dummy_img] * self.n_way)
            support_y = torch.arange(self.n_way)
        else:
            support_x = torch.stack(support_x)
            support_y = torch.tensor(support_y)
        
        return (support_x, support_y, 
                torch.stack(query_x), torch.tensor(query_y), selected_classes)


# ============================================
# MODELS (Adapted for grayscale)
# ============================================
class FeatureExtractor(nn.Module):
    def __init__(self, pretrained=False):  # No pretrained for grayscale
        super().__init__()
        # Simple CNN for grayscale Omniglot
        self.features = nn.Sequential(
            # Input: 1x84x84
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x42x42
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 128x21x21
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 256x10x10
            
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)  # 512x1x1
        )
        self.feat_dim = 512
    
    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)


class HierarchicalPrototypes(nn.Module):
    def __init__(self, d_feat, d_coarse, d_fine, n_way, tau=0.1, lambda_mix=0.5):
        super().__init__()
        self.coarse_proj = nn.Linear(d_feat, d_coarse)
        self.fine_proj = nn.Linear(d_feat, d_fine)
        
        self.n_way = n_way
        self.d_coarse = d_coarse
        self.d_fine = d_fine
        self.tau = tau
        self.lambda_mix = lambda_mix
        
        self.ln_coarse = nn.LayerNorm(d_coarse)
        self.ln_fine = nn.LayerNorm(d_fine)
    
    def compute_prototypes(self, support_features, support_labels):
        F_coarse = self.ln_coarse(F.relu(self.coarse_proj(support_features)))
        F_fine = self.ln_fine(F.relu(self.fine_proj(support_features)))
        
        F_coarse = F.normalize(F_coarse, p=2, dim=-1)
        F_fine = F.normalize(F_fine, p=2, dim=-1)
        
        P_coarse = []
        P_fine = []
        
        for i in range(self.n_way):
            mask = (support_labels == i)
            if mask.sum() > 0:
                P_coarse.append(F_coarse[mask].mean(dim=0))
                P_fine.append(F_fine[mask].mean(dim=0))
            else:
                P_coarse.append(torch.zeros(self.d_coarse, device=support_features.device))
                P_fine.append(torch.zeros(self.d_fine, device=support_features.device))
        
        self.P_coarse = F.normalize(torch.stack(P_coarse), p=2, dim=-1)
        self.P_fine = F.normalize(torch.stack(P_fine), p=2, dim=-1)
        
        return F_coarse, F_fine
    
    def forward(self, query_features):
        F_coarse = self.ln_coarse(F.relu(self.coarse_proj(query_features)))
        F_fine = self.ln_fine(F.relu(self.fine_proj(query_features)))
        
        F_coarse = F.normalize(F_coarse, p=2, dim=-1)
        F_fine = F.normalize(F_fine, p=2, dim=-1)
        
        dist_coarse = torch.cdist(F_coarse, self.P_coarse)
        dist_fine = torch.cdist(F_fine, self.P_fine)
        
        dist = self.lambda_mix * dist_coarse + (1 - self.lambda_mix) * dist_fine
        logits = -dist / self.tau
        
        w_coarse = F.softmax(-dist_coarse / self.tau, dim=-1)
        w_fine = F.softmax(-dist_fine / self.tau, dim=-1)
        w = self.lambda_mix * w_coarse + (1 - self.lambda_mix) * w_fine
        
        P_combined = torch.cat([self.P_coarse, self.P_fine], dim=-1)
        alpha = torch.matmul(w, P_combined)
        
        return logits, alpha, w, w_coarse, w_fine
    
    def diversity_loss(self):
        if not hasattr(self, 'P_coarse'):
            return torch.tensor(0.0)
        P = torch.cat([self.P_coarse, self.P_fine], dim=-1)
        P_norm = F.normalize(P, p=2, dim=-1)
        sim_matrix = torch.matmul(P_norm, P_norm.t())
        mask = 1 - torch.eye(sim_matrix.size(0), device=P.device)
        return (sim_matrix * mask).abs().mean()
    
    def orthogonality_loss(self):
        if not hasattr(self, 'P_coarse'):
            return torch.tensor(0.0)
        P = torch.cat([self.P_coarse, self.P_fine], dim=-1)
        gram = torch.matmul(P, P.t())
        I = torch.eye(gram.size(0), device=P.device)
        return F.mse_loss(gram, I)


class AdaptiveSymbolicReasoning(nn.Module):
    def __init__(self, d_alpha, d_rule, n_way, k_max=5):
        super().__init__()
        self.rule_net = nn.Sequential(
            nn.Linear(d_alpha, d_rule),
            nn.LayerNorm(d_rule),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_rule, d_rule)
        )
        self.reasoning_cell = nn.GRUCell(d_rule, d_alpha)
        self.predictor = nn.Sequential(
            nn.Linear(d_alpha, d_alpha // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_alpha // 2, n_way)
        )
        self.attention = nn.Sequential(
            nn.Linear(d_alpha + d_rule, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.k_max = k_max
        self.epsilon = 0.5
    
    def forward(self, alpha, return_steps=False):
        R = self.rule_net(alpha)
        R_sym = (torch.sigmoid(R) > 0.5).float()
        
        h = alpha
        h_chain = [h]
        uncertainties = []
        
        for i in range(self.k_max):
            h = self.reasoning_cell(R, h)
            h_chain.append(h)
            logits = self.predictor(h)
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            uncertainties.append(entropy.mean().item())
            if entropy.mean() < self.epsilon:
                break
        
        h_stack = torch.stack(h_chain, dim=1)
        R_exp = R.unsqueeze(1).expand(-1, h_stack.size(1), -1)
        attn_input = torch.cat([h_stack, R_exp], dim=-1)
        attn_scores = self.attention(attn_input).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=-1)
        y = (h_stack * attn_weights.unsqueeze(-1)).sum(dim=1)
        logits = self.predictor(y)
        
        if return_steps:
            return logits, R_sym, h_chain, attn_weights, uncertainties
        return logits


class HPRN(nn.Module):
    def __init__(self, n_way=5, k_max=5, device='cuda', d_coarse=128, d_fine=128, d_rule=64):
        super().__init__()
        self.feature_extractor = FeatureExtractor(pretrained=False)
        d_feat = 512
        d_alpha = d_coarse + d_fine
        
        self.prototypes = HierarchicalPrototypes(d_feat, d_coarse, d_fine, n_way)
        self.reasoner = AdaptiveSymbolicReasoning(d_alpha, d_rule, n_way, k_max)
        self.combine_weight = nn.Parameter(torch.tensor(0.5))
        self.device = device
    
    def forward(self, support_x, support_y, query_x, return_steps=False):
        support_feat = self.feature_extractor(support_x)
        query_feat = self.feature_extractor(query_x)
        
        self.prototypes.compute_prototypes(support_feat, support_y)
        proto_logits, alpha, w, w_c, w_f = self.prototypes(query_feat)
        
        if return_steps:
            reason_logits, R_sym, h_chain, attn_w, uncert = self.reasoner(alpha, return_steps=True)
            weight = torch.sigmoid(self.combine_weight)
            logits = weight * proto_logits + (1 - weight) * reason_logits
            return logits, R_sym, h_chain, attn_w, uncert, w, proto_logits, reason_logits
        else:
            reason_logits = self.reasoner(alpha, return_steps=False)
            weight = torch.sigmoid(self.combine_weight)
            logits = weight * proto_logits + (1 - weight) * reason_logits
            return logits


# ============================================
# TRAINING & EVALUATION
# ============================================
def train_epoch(model, train_dataset, n_episodes, n_way, k_shot, n_query,
                optimizer, device, epoch, n_epochs,
                loss_div_weight=0.1, loss_ortho_weight=0.05):
    model.train()
    sampler = FewShotSampler(train_dataset, n_way, k_shot, n_query)
    
    total_loss = total_acc = 0
    pbar = tqdm(range(n_episodes), desc=f'Epoch {epoch}')
    
    for _ in pbar:
        support_x, support_y, query_x, query_y, selected_classes = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)
        
        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x)
        
        loss_ce = F.cross_entropy(logits, query_y)
        loss_div = model.prototypes.diversity_loss()
        loss_ortho = model.prototypes.orthogonality_loss()
        
        loss = loss_ce + loss_div_weight * loss_div + loss_ortho_weight * loss_ortho
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        pred = logits.argmax(dim=1)
        acc = (pred == query_y).float().mean().item()
        
        total_loss += loss.item()
        total_acc += acc
        
        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{acc*100:.1f}%'})
    
    return {'loss': total_loss / n_episodes, 'acc': total_acc / n_episodes}


def evaluate(model, test_dataset, n_episodes, n_way, k_shot, n_query, device):
    model.eval()
    sampler = FewShotSampler(test_dataset, n_way, k_shot, n_query)
    total_acc = total_steps = 0
    
    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc='Evaluate'):
            support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            (logits, R_sym, h_chain, attn_w, uncert, w,
             proto_logits, reason_logits) = model(
                support_x, support_y, query_x, return_steps=True
            )
            
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
            total_steps += len(h_chain)
    
    return {'acc': total_acc / n_episodes, 'avg_steps': total_steps / n_episodes}


# ============================================
# 5-FOLD CROSS VALIDATION OPTIMIZER
# ============================================
from ax.service.managed_loop import optimize

class HPRNOptimizer5Fold:
    def __init__(self, device='cuda', n_folds=5):
        self.device = device
        self.n_folds = n_folds
        self.best_acc = 0
        self.best_params = None
        self.best_fold_accs = []
        self.trial_results = []
        
    def create_model_with_params(self, params):
        d_coarse = int(params.get('d_coarse', 64))
        d_fine = int(params.get('d_fine', 64))
        d_alpha = d_coarse + d_fine
        k_max = int(params.get('k_max', 4))
        tau = params.get('tau', 0.1)
        lambda_mix = params.get('lambda_mix', 0.5)
        
        model = HPRN(
            n_way=5, 
            k_max=k_max,
            device=self.device,
            d_coarse=d_coarse,
            d_fine=d_fine
        ).to(self.device)
        
        model.prototypes = HierarchicalPrototypes(
            d_feat=512, 
            d_coarse=d_coarse, 
            d_fine=d_fine, 
            n_way=5,
            tau=tau,
            lambda_mix=lambda_mix
        ).to(self.device)
        
        model.reasoner = AdaptiveSymbolicReasoning(
            d_alpha=d_alpha, 
            d_rule=64, 
            n_way=5, 
            k_max=k_max
        ).to(self.device)
        
        return model
    
    def train_one_fold(self, model, train_data, val_data, params, n_epochs=5):
        """Train on one fold - FIXED for small datasets"""
        n_episodes = int(params.get('n_episodes', 100))  # Reduce episodes
        lr_main = params['lr_main']
        loss_div = params['loss_div']
        loss_ortho = params['loss_ortho']
        
        optimizer = optim.Adam(model.parameters(), lr=lr_main)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr_main, epochs=n_epochs, steps_per_epoch=n_episodes
        )
        
        best_val = 0
        for epoch in range(1, n_epochs + 1):
            # Use fewer query samples (10 instead of 15)
            train_metrics = train_epoch(
                model, train_data, n_episodes, 5, 1, 10,  # n_query=10
                optimizer, self.device, epoch, n_epochs,
                loss_div_weight=loss_div,
                loss_ortho_weight=loss_ortho
            )
            scheduler.step()
            
            # Quick validation with 30 episodes only
            val_metrics = evaluate(model, val_data, 30, 5, 1, 10, self.device)  # n_query=10
            val_acc = val_metrics['acc']
            best_val = max(best_val, val_acc)
        
        return best_val
    
    def objective(self, params):
        """5-Fold CV objective"""
        print(f"\n🔍 Trial params: {params}")
        
        try:
            fold_accs = []
            
            # 5-Fold Cross Validation
            kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
            
            for fold, (train_idx, val_idx) in enumerate(kfold.split(range(len(full_dataset)))):
                print(f"\n📁 Fold {fold+1}/{self.n_folds}")
                
                train_subset = Subset(full_dataset, train_idx)
                val_subset = Subset(full_dataset, val_idx)
                
                model = self.create_model_with_params(params)
                fold_acc = self.train_one_fold(model, train_subset, val_subset, params)
                fold_accs.append(fold_acc)
                
                print(f"   Fold {fold+1} Acc: {fold_acc*100:.2f}%")
            
            mean_acc = np.mean(fold_accs)
            std_acc = np.std(fold_accs)
            
            print(f"✅ 5-Fold Mean: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
            
            if mean_acc > self.best_acc:
                self.best_acc = mean_acc
                self.best_params = params.copy()
                self.best_fold_accs = fold_accs
                print(f"🎉 NEW BEST: {mean_acc*100:.2f}%")
            
            self.trial_results.append({
                'params': params.copy(),
                'mean_acc': mean_acc,
                'std_acc': std_acc,
                'fold_accs': fold_accs,
                'timestamp': str(pd.Timestamp.now())
            })
            
            pd.DataFrame(self.trial_results).to_csv('hprn_omniglot_5fold_history.csv', index=False)
            
            return {'mean_acc': mean_acc}
            
        except Exception as e:
            print(f"❌ Trial failed: {e}")
            return {'mean_acc': 0.0}


def main_tuning():
    print("="*80)
    print("🚀 HPRN OMNIGLOT 5-FOLD CV OPTIMIZATION")
    print("🎯 Target: 95%+ 5-way 1-shot")
    print("="*80)
    
    # Load Omniglot
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    print("\n📥 Downloading Omniglot...")
    omniglot_bg = Omniglot('./data', background=True, download=True, transform=transform)
    omniglot_eval = Omniglot('./data', background=False, download=True, transform=transform)
    
    # Wrap datasets
    global full_dataset, test_dataset
    full_dataset = OmniglotFewShot(omniglot_bg)  # For 5-fold CV
    test_dataset = OmniglotFewShot(omniglot_eval)  # For final test
    
    optimizer = HPRNOptimizer5Fold(
        device='cuda' if torch.cuda.is_available() else 'cpu',
        n_folds=5
    )
    
    # Hyperparameter space - OPTIMIZED for faster training
    parameters = [
        {"name": "lr_main", "type": "range", "bounds": [1e-3, 5e-3], "log_scale": True},
        {"name": "d_coarse", "type": "choice", "values": [64, 128]},
        {"name": "d_fine", "type": "choice", "values": [64, 128]},
        {"name": "tau", "type": "range", "bounds": [0.05, 0.2], "log_scale": True},
        {"name": "lambda_mix", "type": "range", "bounds": [0.3, 0.7]},
        {"name": "k_max", "type": "choice", "values": [3, 4, 5]},
        {"name": "loss_div", "type": "range", "bounds": [0.01, 0.1], "log_scale": True},
        {"name": "loss_ortho", "type": "range", "bounds": [0.01, 0.05]},
        {"name": "n_episodes", "type": "choice", "values": [80, 100, 120]}  # Reduced
    ]
    
    print(f"\n🔧 Starting 5-Fold CV optimization...")
    print(f"📊 Dataset: {len(full_dataset.classes)} classes")
    print(f"⏱️  Estimated time: ~4-5 hours (50 trials × 5 folds)")
    print(f"📝 Note: Using n_query=10 to fit 5-fold splits")
    
    # Run optimization
    best_parameters, values, experiment, model = optimize(
        parameters=parameters,
        evaluation_function=lambda params: optimizer.objective(params),
        objective_name='mean_acc',
        total_trials=50,
        random_seed=42,
    )
    
    # Save results
    results = {
        'best_mean_acc': optimizer.best_acc,
        'best_std_acc': np.std(optimizer.best_fold_accs),
        'best_fold_accs': optimizer.best_fold_accs,
        'best_params': optimizer.best_params,
        'all_trials': optimizer.trial_results,
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_omniglot_5fold_config.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print("\n" + "="*80)
    print("🎉 5-FOLD CV OPTIMIZATION COMPLETE!")
    print("="*80)
    print(f"🏆 BEST 5-FOLD MEAN: {optimizer.best_acc*100:.2f}%")
    print(f"📊 STD: ±{np.std(optimizer.best_fold_accs)*100:.2f}%")
    print(f"📋 Fold Accs: {[f'{acc*100:.1f}%' for acc in optimizer.best_fold_accs]}")
    print("\n📋 BEST HYPERPARAMETERS:")
    for k, v in optimizer.best_params.items():
        print(f"   {k}: {v}")
    
    # Final test evaluation
    print("\n" + "="*80)
    print("🧪 FINAL TEST SET EVALUATION")
    print("="*80)
    
    best_model = optimizer.create_model_with_params(optimizer.best_params)
    
    # Train on full training data with adjusted n_query
    print("\n🏋️ Training on full training set...")
    train_full_optimizer = optim.Adam(best_model.parameters(), lr=optimizer.best_params['lr_main'])
    for epoch in range(1, 11):
        train_epoch(
            best_model, full_dataset, 120, 5, 1, 10,  # n_query=10
            train_full_optimizer, optimizer.device, epoch, 10,
            loss_div_weight=optimizer.best_params['loss_div'],
            loss_ortho_weight=optimizer.best_params['loss_ortho']
        )
    
    # Test evaluation
    print("\n📊 Testing on held-out test set (600 episodes)...")
    test_results = evaluate(best_model, test_dataset, 600, 5, 1, 10, optimizer.device)  # n_query=10
    
    print(f"\n{'='*80}")
    print("📈 FINAL RESULTS")
    print(f"{'='*80}")
    print(f"✅ 5-Fold CV Mean: {optimizer.best_acc*100:.2f}% ± {np.std(optimizer.best_fold_accs)*100:.2f}%")
    print(f"🎯 Test Set Acc:   {test_results['acc']*100:.2f}%")
    print(f"🔄 Avg Steps:      {test_results['avg_steps']:.2f}")
    print(f"{'='*80}\n")
    
    # Save final results
    final_results = {
        'cv_mean_acc': optimizer.best_acc,
        'cv_std_acc': np.std(optimizer.best_fold_accs),
        'cv_fold_accs': optimizer.best_fold_accs,
        'test_acc': test_results['acc'],
        'avg_reasoning_steps': test_results['avg_steps'],
        'best_params': optimizer.best_params,
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_omniglot_final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    torch.save(best_model.state_dict(), 'hprn_omniglot_best.pth')
    
    print("💾 Files saved:")
    print("   ├── hprn_omniglot_5fold_config.json")
    print("   ├── hprn_omniglot_5fold_history.csv")
    print("   ├── hprn_omniglot_final_results.json")
    print("   └── hprn_omniglot_best.pth")
    print("\n🎉 ALL DONE!")


if __name__ == '__main__':
    main_tuning()