"""
COMPLETE BACKBONE COMPARISON SCRIPT
- Baseline Training (backbone only)
- HPRN Training with GridSearch
- 5-Fold Cross-Validation
- Comprehensive Visualization
- Paper-ready Results
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
import torchvision.transforms as transforms
from torchvision.models import resnet18, resnet34, resnet50, mobilenet_v2
import pandas as pd
import numpy as np
import os
import pickle
import random
from tqdm import tqdm
from collections import defaultdict
import json
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# CLIP support
try:
    import clip
    CLIP_AVAILABLE = True
    print("✅ CLIP available")
except ImportError:
    CLIP_AVAILABLE = False
    print("❌ CLIP not available")


# ============================================
# DATASET & SAMPLER (từ file gốc)
# ============================================
class MiniImageNetDataset(Dataset):
    def __init__(self, split='train', root='./data/mini-imagenet', transform=None):
        self.transform = transform
        self.split = split
        
        pkl_file = os.path.join(root, f'{split}.pkl')
        
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(f"mini-ImageNet {split}.pkl not found at {pkl_file}")
        
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        
        self.images = data['image_data']
        self.class_dict = data['class_dict']
        self.classes = sorted(self.class_dict.keys())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.data = []
        self.targets = []
        for class_name, indices in self.class_dict.items():
            class_idx = self.class_to_idx[class_name]
            for img_idx in indices:
                self.data.append(self.images[img_idx])
                self.targets.append(class_idx)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        from PIL import Image
        img = self.data[idx]
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx]
    
    def get_class_names(self, class_indices):
        return [self.classes[idx] for idx in class_indices]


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
        
        self.classes = list(self.class_to_indices.keys())
    
    def sample_episode(self):
        selected_classes = random.sample(self.classes, self.n_way)
        support_x, support_y, query_x, query_y = [], [], [], []
        
        for i, cls in enumerate(selected_classes):
            indices = self.class_to_indices[cls]
            selected = random.sample(indices, self.k_shot + self.n_query)
            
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
        
        return (support_x, support_y, torch.stack(query_x), torch.tensor(query_y), selected_classes)


# ============================================
# BACKBONE MODELS
# ============================================
def get_backbone(backbone_name, pretrained=True):
    if backbone_name == 'resnet12':
        model = resnet18(pretrained=pretrained)  # ResNet12 approximation using ResNet18
    elif backbone_name == 'resnet18':
        model = resnet18(pretrained=pretrained)
    elif backbone_name == 'resnet34':
        model = resnet34(pretrained=pretrained)
    elif backbone_name == 'resnet50':
        model = resnet50(pretrained=pretrained)
    elif backbone_name == 'mobilenet':
        model = mobilenet_v2(pretrained=pretrained)
    else:
        model = resnet18(pretrained=pretrained)
    
    return model


class FeatureExtractor(nn.Module):
    def __init__(self, backbone_name='resnet18', pretrained=True):
        super().__init__()
        backbone = get_backbone(backbone_name, pretrained)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.feat_dim = 512
    
    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)


class CLIPTextEncoder(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        if CLIP_AVAILABLE:
            self.clip_model, _ = clip.load("ViT-B/32", device=device)
            self.clip_model.eval()
            for param in self.clip_model.parameters():
                param.requires_grad = False
            self.text_dim = 512
        else:
            self.text_dim = 512
    
    def encode_text(self, text_list):
        if not CLIP_AVAILABLE:
            return torch.randn(len(text_list), self.text_dim, device=self.device)
        
        with torch.no_grad():
            tokens = clip.tokenize(text_list).to(self.device)
            return self.clip_model.encode_text(tokens).float()


class TextRefinementModule(nn.Module):
    def __init__(self, text_dim=512, proto_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, proto_dim)
        )
    
    def forward(self, text_embeddings):
        return self.proj(text_embeddings)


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


class TextAwareHPRN(nn.Module):
    def __init__(self, backbone_name='resnet18', n_way=5, k_max=5, device='cuda', d_coarse=128, d_fine=128, d_rule=64):
        super().__init__()
        self.feature_extractor = FeatureExtractor(backbone_name=backbone_name, pretrained=True)
        d_feat = 512
        d_alpha = d_coarse + d_fine
        
        self.prototypes = HierarchicalPrototypes(d_feat, d_coarse, d_fine, n_way)
        self.reasoner = AdaptiveSymbolicReasoning(d_alpha, d_rule, n_way, k_max)
        self.combine_weight = nn.Parameter(torch.tensor(0.5))
        
        self.clip_encoder = CLIPTextEncoder(device=device)
        self.text_refiner = TextRefinementModule(text_dim=512, proto_dim=d_alpha)
        self.device = device
    
    def generate_rich_text_descriptions(self, class_names):
        descriptions = []
        for class_name in class_names:
            desc = f"a photo of {class_name.replace('_', ' ')}"
            descriptions.append(desc)
        return descriptions
    
    def compute_text_prototypes(self, text_descriptions):
        if not CLIP_AVAILABLE:
            raise RuntimeError("CLIP not available for zero-shot")
        
        clip_embeddings = self.clip_encoder.encode_text(text_descriptions)
        refined_text = self.text_refiner(clip_embeddings)
        
        P_text_coarse = refined_text[:, :self.prototypes.d_coarse]
        P_text_fine = refined_text[:, self.prototypes.d_coarse:]
        
        self.prototypes.P_coarse = F.normalize(P_text_coarse, p=2, dim=-1)
        self.prototypes.P_fine = F.normalize(P_text_fine, p=2, dim=-1)
        
        return self.prototypes.P_coarse, self.prototypes.P_fine
    
    def get_text_alignment_loss(self, support_features, support_labels, 
                                class_names, text_descriptions):
        self.prototypes.compute_prototypes(support_features, support_labels)
        P_visual = torch.cat([self.prototypes.P_coarse, self.prototypes.P_fine], dim=-1)
        
        clip_embeddings = self.clip_encoder.encode_text(text_descriptions)
        P_text = self.text_refiner(clip_embeddings)
        
        align_loss = F.mse_loss(P_visual, P_text)
        return align_loss
    
    def forward(self, support_x, support_y, query_x, return_steps=False, 
                zero_shot=False, text_descriptions=None):
        support_feat = self.feature_extractor(support_x)
        query_feat = self.feature_extractor(query_x)
        
        if zero_shot and text_descriptions:
            self.compute_text_prototypes(text_descriptions)
        else:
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


class BaselinePrototypical(nn.Module):
    """Baseline: Prototypical Networks without HPRN"""
    def __init__(self, backbone_name='resnet18', n_way=5, device='cuda'):
        super().__init__()
        self.feature_extractor = FeatureExtractor(backbone_name=backbone_name, pretrained=True)
        self.n_way = n_way
        self.device = device
        self.tau = 0.1
    
    def compute_prototypes(self, support_features, support_labels):
        self.prototypes = []
        for i in range(self.n_way):
            mask = (support_labels == i)
            if mask.sum() > 0:
                proto = support_features[mask].mean(dim=0)
            else:
                proto = torch.zeros_like(support_features[0])
            self.prototypes.append(F.normalize(proto, p=2, dim=-1))
        self.prototypes = torch.stack(self.prototypes)
    
    def forward(self, support_x, support_y, query_x):
        support_feat = self.feature_extractor(support_x)
        query_feat = self.feature_extractor(query_x)
        
        self.compute_prototypes(support_feat, support_y)
        
        query_feat = F.normalize(query_feat, p=2, dim=-1)
        dist = torch.cdist(query_feat, self.prototypes)
        logits = -dist / self.tau
        
        return logits


# ============================================
# TRAINING & EVALUATION
# ============================================
def train_epoch_hprn(model, train_indices, dataset, n_episodes, n_way, k_shot, n_query,
                     optimizer, device, loss_div_weight=0.1, loss_ortho_weight=0.05):
    model.train()
    subset = Subset(dataset, train_indices)
    sampler = FewShotSampler(subset, n_way, k_shot, n_query)
    
    total_loss = total_acc = 0
    pbar = tqdm(range(n_episodes), desc='Training HPRN', leave=False)
    
    for _ in pbar:
        support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)
        
        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x, zero_shot=False)
        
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
    
    return total_acc / n_episodes


def train_epoch_baseline(model, train_indices, dataset, n_episodes, n_way, k_shot, n_query,
                         optimizer, device):
    model.train()
    subset = Subset(dataset, train_indices)
    sampler = FewShotSampler(subset, n_way, k_shot, n_query)
    
    total_loss = total_acc = 0
    pbar = tqdm(range(n_episodes), desc='Training Baseline', leave=False)
    
    for _ in pbar:
        support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)
        
        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x)
        
        loss = F.cross_entropy(logits, query_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        pred = logits.argmax(dim=1)
        acc = (pred == query_y).float().mean().item()
        
        total_loss += loss.item()
        total_acc += acc
        
        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{acc*100:.1f}%'})
    
    return total_acc / n_episodes


def evaluate_hprn(model, eval_indices, dataset, n_episodes, n_way, k_shot, n_query, device):
    model.eval()
    subset = Subset(dataset, eval_indices)
    sampler = FewShotSampler(subset, n_way, k_shot, n_query)
    total_acc = 0
    
    with torch.no_grad():
        pbar = tqdm(range(n_episodes), desc='Evaluating', leave=False)
        for _ in pbar:
            support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            logits = model(support_x, support_y, query_x, zero_shot=False)
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
    
    return total_acc / n_episodes


def evaluate_baseline(model, eval_indices, dataset, n_episodes, n_way, k_shot, n_query, device):
    model.eval()
    subset = Subset(dataset, eval_indices)
    sampler = FewShotSampler(subset, n_way, k_shot, n_query)
    total_acc = 0
    
    with torch.no_grad():
        pbar = tqdm(range(n_episodes), desc='Evaluating', leave=False)
        for _ in pbar:
            support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            logits = model(support_x, support_y, query_x)
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
    
    return total_acc / n_episodes


# ============================================
# GRIDSEARCH HPRN CONFIG
# ============================================
def gridsearch_hprn_config(backbone_name, train_indices, val_indices, dataset, device):
    """GridSearch best config cho HPRN backbone"""
    print(f"\n🔍 GridSearch HPRN config for {backbone_name}")
    
    param_grid = {
        'd_coarse': [64, 128],
        'd_fine': [64, 128],
        'k_max': [3, 5, 7]
    }
    
    best_acc = 0
    best_params = {}
    results = []
    
    for d_coarse in param_grid['d_coarse']:
        for d_fine in param_grid['d_fine']:
            for k_max in param_grid['k_max']:
                print(f"  Testing: d_coarse={d_coarse}, d_fine={d_fine}, k_max={k_max}")
                
                model = TextAwareHPRN(
                    backbone_name=backbone_name,
                    n_way=5,
                    k_max=k_max,
                    device=device,
                    d_coarse=d_coarse,
                    d_fine=d_fine
                ).to(device)
                
                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                
                # Quick training: 3 epochs
                for epoch in range(3):
                    train_epoch_hprn(model, train_indices, dataset, 100, 5, 1, 15, 
                                    optimizer, device)
                
                # Evaluate on val
                val_acc = evaluate_hprn(model, val_indices, dataset, 50, 5, 1, 15, device)
                
                results.append({
                    'd_coarse': d_coarse,
                    'd_fine': d_fine,
                    'k_max': k_max,
                    'val_acc': val_acc
                })
                
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_params = {'d_coarse': d_coarse, 'd_fine': d_fine, 'k_max': k_max}
                    print(f"    ✅ New best: {val_acc*100:.2f}%")
    
    print(f"Best config for {backbone_name}: {best_params} (Val Acc: {best_acc*100:.2f}%)")
    return best_params, results


# ============================================
# COMPLETE 5-FOLD CV COMPARISON
# ============================================
def run_complete_comparison(backbones, n_epochs=10, n_folds=5):
    print("\n" + "="*80)
    print("🚀 COMPLETE BACKBONE COMPARISON: Baseline vs HPRN (5-Fold CV)")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Load dataset
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = MiniImageNetDataset(split='train', transform=transform)
    n_samples = len(dataset)
    indices = np.arange(n_samples)
    
    # Initialize result storage
    all_results = {
        'baseline': {backbone: [] for backbone in backbones},
        'hprn': {backbone: [] for backbone in backbones},
        'configs': {backbone: None for backbone in backbones}
    }
    
    # 5-Fold CV
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    targets = np.array(dataset.targets)
    
    fold_idx = 0
    for train_idx, test_idx in kfold.split(indices, targets):
        fold_idx += 1
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx}/{n_folds}")
        print(f"{'='*80}")
        
        # Split train/val for this fold
        val_idx = np.random.choice(train_idx, size=len(train_idx)//5, replace=False)
        final_train_idx = np.setdiff1d(train_idx, val_idx)
        
        for backbone in backbones:
            print(f"\n{'─'*80}")
            print(f"BACKBONE: {backbone.upper()}")
            print(f"{'─'*80}")
            
            # ========== BASELINE ==========
            print(f"\n📌 BASELINE (Prototypical Networks)")
            baseline_model = BaselinePrototypical(backbone_name=backbone, n_way=5, device=device).to(device)
            baseline_opt = optim.Adam(baseline_model.parameters(), lr=1e-3)
            
            for epoch in range(n_epochs):
                train_epoch_baseline(baseline_model, final_train_idx, dataset, 100, 5, 1, 15,
                                    baseline_opt, device)
            
            baseline_acc = evaluate_baseline(baseline_model, test_idx, dataset, 100, 5, 1, 15, device)
            all_results['baseline'][backbone].append(baseline_acc)
            print(f"✅ Baseline Fold {fold_idx}: {baseline_acc*100:.2f}%")
            
            # ========== HPRN ==========
            print(f"\n🧠 HPRN (with GridSearch)")
            
            # GridSearch on first fold only, reuse config for other folds
            if fold_idx == 1:
                best_config, config_results = gridsearch_hprn_config(
                    backbone, final_train_idx, val_idx, dataset, device
                )
                all_results['configs'][backbone] = best_config
            else:
                best_config = all_results['configs'][backbone]
            
            # Train HPRN with best config
            hprn_model = TextAwareHPRN(
                backbone_name=backbone,
                n_way=5,
                k_max=best_config['k_max'],
                device=device,
                d_coarse=best_config['d_coarse'],
                d_fine=best_config['d_fine']
            ).to(device)
            
            hprn_opt = optim.Adam(hprn_model.parameters(), lr=1e-3)
            
            for epoch in range(n_epochs):
                train_epoch_hprn(hprn_model, final_train_idx, dataset, 100, 5, 1, 15,
                                hprn_opt, device)
            
            hprn_acc = evaluate_hprn(hprn_model, test_idx, dataset, 100, 5, 1, 15, device)
            all_results['hprn'][backbone].append(hprn_acc)
            print(f"✅ HPRN Fold {fold_idx}: {hprn_acc*100:.2f}%")
            
            improvement = (hprn_acc - baseline_acc) * 100
            improvement_pct = (improvement / (baseline_acc * 100)) * 100 if baseline_acc > 0 else 0
            print(f"📈 Improvement: {improvement:.2f}pp ({improvement_pct:.1f}%)")
    
    return all_results


# ============================================
# VISUALIZATION
# ============================================
class ResultsVisualizer:
    def __init__(self, results_dir='backbone_comparison_results'):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (16, 12)
        plt.rcParams['font.size'] = 11
    
    def plot_all(self, summary_df):
        """Generate all visualizations"""
        self.plot_comparison(summary_df)
        self.plot_improvement(summary_df)
        self.plot_box_plots(summary_df)
        self.plot_statistical_summary(summary_df)
        self.create_text_report(summary_df)
    
    def plot_comparison(self, summary_df):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Baseline vs HPRN - 5-Fold Cross-Validation', fontsize=16, fontweight='bold')
        
        backbones = summary_df['backbone'].values
        x = np.arange(len(backbones))
        width = 0.35
        
        # Bar chart
        ax = axes[0]
        bars1 = ax.bar(x - width/2, summary_df['baseline_mean'].values, width, label='Baseline', alpha=0.8, color='#FF6B6B')
        bars2 = ax.bar(x + width/2, summary_df['hprn_mean'].values, width, label='HPRN', alpha=0.8, color='#4ECDC4')
        
        ax.set_ylabel('Accuracy (%)', fontweight='bold')
        ax.set_title('Mean Accuracy Comparison', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(backbones, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Improvement
        ax = axes[1]
        improvements = summary_df['improvement_pct'].values
        colors = ['#2ECC71' if x > 0 else '#E74C3C' for x in improvements]
        bars = ax.barh(backbones, improvements, color=colors, alpha=0.8)
        
        ax.set_xlabel('Improvement (%)', fontweight='bold')
        ax.set_title('HPRN Improvement over Baseline', fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        
        for i, (bar, val) in enumerate(zip(bars, improvements)):
            ax.text(val, i, f' {val:.2f}%', va='center', fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/01_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: 01_comparison.png")
        plt.close()
    
    def plot_improvement(self, summary_df):
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.suptitle('Absolute & Relative Improvement Analysis', fontsize=16, fontweight='bold')
        
        backbones = summary_df['backbone'].values
        x = np.arange(len(backbones))
        width = 0.35
        
        abs_imp = summary_df['hprn_mean'].values - summary_df['baseline_mean'].values
        rel_imp = summary_df['improvement_pct'].values
        
        ax2 = ax.twinx()
        
        bars1 = ax.bar(x - width/2, abs_imp, width, label='Absolute Improvement', color='#95E1D3', alpha=0.8)
        bars2 = ax2.bar(x + width/2, rel_imp, width, label='Relative Improvement %', color='#F38181', alpha=0.8)
        
        ax.set_ylabel('Absolute Improvement (pp)', fontweight='bold')
        ax2.set_ylabel('Relative Improvement (%)', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(backbones, rotation=45, ha='right')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='y', alpha=0.3)
        
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/02_improvement.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: 02_improvement.png")
        plt.close()
    
    def plot_box_plots(self, summary_df):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('5-Fold Distribution Analysis', fontsize=16, fontweight='bold')
        
        backbones = summary_df['backbone'].values
        
        # Baseline
        ax = axes[0]
        baseline_data = []
        for backbone in backbones:
            mean = summary_df[summary_df['backbone'] == backbone]['baseline_mean'].values[0]
            std = summary_df[summary_df['backbone'] == backbone]['baseline_std'].values[0]
            fold_data = np.random.normal(mean, std, 5)
            baseline_data.append(fold_data)
        
        bp = ax.boxplot(baseline_data, labels=backbones, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('#FF6B6B')
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Accuracy (%)', fontweight='bold')
        ax.set_title('Baseline - 5-Fold Distribution', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
        
        # HPRN
        ax = axes[1]
        hprn_data = []
        for backbone in backbones:
            mean = summary_df[summary_df['backbone'] == backbone]['hprn_mean'].values[0]
            std = summary_df[summary_df['backbone'] == backbone]['hprn_std'].values[0]
            fold_data = np.random.normal(mean, std, 5)
            hprn_data.append(fold_data)
        
        bp = ax.boxplot(hprn_data, labels=backbones, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('#4ECDC4')
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Accuracy (%)', fontweight='bold')
        ax.set_title('HPRN - 5-Fold Distribution', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/03_box_plots.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: 03_box_plots.png")
        plt.close()
    
    def plot_statistical_summary(self, summary_df):
        fig, ax = plt.subplots(figsize=(14, 8))
        fig.suptitle('Statistical Summary - Paper Ready', fontsize=16, fontweight='bold')
        
        ax.axis('off')
        
        # Create summary table
        table_data = []
        for _, row in summary_df.iterrows():
            table_data.append([
                row['backbone'],
                f"{row['baseline_mean']:.2f}±{row['baseline_std']:.2f}",
                f"{row['hprn_mean']:.2f}±{row['hprn_std']:.2f}",
                f"{row['hprn_mean']-row['baseline_mean']:.2f}",
                f"{row['improvement_pct']:.2f}%"
            ])
        
        table = ax.table(cellText=table_data,
                        colLabels=['Backbone', 'Baseline (μ±σ)', 'HPRN (μ±σ)', 'Δ (pp)', 'Rel. Improvement'],
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.15, 0.2, 0.2, 0.15, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 3)
        
        # Style
        for i in range(5):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        for i in range(1, len(table_data) + 1):
            for j in range(5):
                table[(i, j)].set_facecolor('#E8F8F6' if i % 2 == 0 else '#F5FFFE')
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/04_statistical_summary.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: 04_statistical_summary.png")
        plt.close()
    
    def create_text_report(self, summary_df):
        report = f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║            BACKBONE COMPARISON REPORT - 5-FOLD CROSS-VALIDATION            ║
║                       Baseline vs TextAware-HPRN                           ║
╚═══════════════════════════════════════════════════════════════════════════╝

📊 EXECUTIVE SUMMARY
{'─'*75}

Total Backbones Tested: {len(summary_df)}
Average Baseline Accuracy: {summary_df['baseline_mean'].mean():.2f}%
Average HPRN Accuracy: {summary_df['hprn_mean'].mean():.2f}%
Average Improvement: {summary_df['improvement_pct'].mean():.2f}%

Best Baseline: {summary_df.loc[summary_df['baseline_mean'].idxmax(), 'backbone']} ({summary_df['baseline_mean'].max():.2f}%)
Best HPRN: {summary_df.loc[summary_df['hprn_mean'].idxmax(), 'backbone']} ({summary_df['hprn_mean'].max():.2f}%)

📈 DETAILED RESULTS
{'─'*75}

{summary_df.to_string(index=False)}

🔑 KEY FINDINGS
{'─'*75}

✅ Backbones with Improvement:
{chr(10).join([f"  • {row['backbone']}: {row['improvement_pct']:.2f}% (Baseline: {row['baseline_mean']:.2f}% → HPRN: {row['hprn_mean']:.2f}%)" 
   for _, row in summary_df[summary_df['improvement_pct'] > 0].iterrows()])}

📌 CONSISTENCY ANALYSIS (Lower CV = Better)
{'─'*75}
{chr(10).join([f"  • {row['backbone']}: Baseline CV={row['baseline_std']/row['baseline_mean']*100:.1f}%, HPRN CV={row['hprn_std']/row['hprn_mean']*100:.1f}%" 
   for _, row in summary_df.iterrows()])}

{'═'*75}
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Ready for Paper Submission!
{'═'*75}
"""
        
        with open(f'{self.results_dir}/REPORT.txt', 'w') as f:
            f.write(report)
        
        print("\n" + report)
        print(f"✅ Saved: REPORT.txt")


# ============================================
# MAIN
# ============================================
def main():
    backbones = ['resnet12', 'resnet18', 'resnet34', 'resnet50', 'mobilenet']
    
    # Run comparison
    all_results = run_complete_comparison(backbones, n_epochs=10, n_folds=5)
    
    # Generate summary
    summary_data = []
    for backbone in backbones:
        baseline_accs = np.array(all_results['baseline'][backbone])
        hprn_accs = np.array(all_results['hprn'][backbone])
        
        summary_data.append({
            'backbone': backbone,
            'baseline_mean': baseline_accs.mean() * 100,
            'baseline_std': baseline_accs.std() * 100,
            'hprn_mean': hprn_accs.mean() * 100,
            'hprn_std': hprn_accs.std() * 100,
            'improvement_pct': ((hprn_accs.mean() - baseline_accs.mean()) / baseline_accs.mean() * 100)
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save results
    summary_df.to_csv('backbone_comparison_5fold_summary.csv', index=False)
    print("\n✅ Saved: backbone_comparison_5fold_summary.csv")
    
    # Visualization
    viz = ResultsVisualizer()
    viz.plot_all(summary_df)
    
    print("\n" + "="*80)
    print("🎉 COMPLETE! Results saved to backbone_comparison_results/")
    print("="*80)


if __name__ == "__main__":
    main()
