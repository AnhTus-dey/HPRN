"""
🚀 BACKBONE COMPARISON SCRIPT - HOÀN CHỈNH
✅ Baseline backbone training (không có HPRN)
✅ GridSearch HPRN config cho từng backbone
✅ So sánh improvement HPRN vs Baseline
✅ Export kết quả cho Paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchvision.models import resnet18, resnet34, resnet50
from torchvision.models import mobilenet_v2, densenet121, efficientnet_b0
from PIL import Image
import numpy as np
import os
import pickle
import random
import json
import csv
from tqdm import tqdm
from collections import defaultdict
from datetime import datetime
import pandas as pd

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
# DATASET & SAMPLER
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
        img = self.data[idx]
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx]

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
        support_x, support_y = [], []
        query_x, query_y = [], []
        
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
        
        return (support_x, support_y, torch.stack(query_x), torch.tensor(query_y))

# ============================================
# BACKBONE EXTRACTORS
# ============================================
class BaselineBackbone(nn.Module):
    """Backbone + Prototypical Networks (NO HPRN)"""
    def __init__(self, backbone_name='resnet18', pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name
        
        if backbone_name == 'resnet12':
            # Simple ResNet12
            self.backbone = self._build_resnet12()
            self.feat_dim = 256
        elif backbone_name == 'resnet18':
            resnet = resnet18(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.feat_dim = 512
        elif backbone_name == 'resnet34':
            resnet = resnet34(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.feat_dim = 512
        elif backbone_name == 'resnet50':
            resnet = resnet50(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.feat_dim = 2048
        elif backbone_name == 'mobilenet':
            mobilenet = mobilenet_v2(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(mobilenet.children())[:-1])
            self.feat_dim = 1280
        elif backbone_name == 'efficientnet':
            efficientnet = efficientnet_b0(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(efficientnet.children())[:-1])
            self.feat_dim = 1280
        elif backbone_name == 'densenet':
            densenet = densenet121(pretrained=pretrained)
            self.backbone = nn.Sequential(densenet.features, nn.AdaptiveAvgPool2d((1, 1)))
            self.feat_dim = 1024
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")
    
    def _build_resnet12(self):
        """Simple ResNet12"""
        layers = []
        in_channels = 3
        channels = [64, 64, 128, 256]
        
        for ch in channels:
            layers.append(nn.Conv2d(in_channels, ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(ch))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_channels = ch
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        feat = self.backbone(x)
        return feat.view(feat.size(0), -1)
    
    def compute_prototypes(self, support_feat, support_labels, n_way):
        protos = []
        for i in range(n_way):
            mask = (support_labels == i)
            protos.append(support_feat[mask].mean(dim=0))
        return torch.stack(protos)
    
    def compute_logits(self, query_feat, protos):
        # Prototypical Networks: euclidean distance
        dist = torch.cdist(query_feat, protos)
        return -dist

# ============================================
# HPRN MODEL (từ original)
# ============================================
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
        return logits
    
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
        self.k_max = k_max
        self.epsilon = 0.5
    
    def forward(self, alpha):
        R = self.rule_net(alpha)
        h = alpha
        
        for i in range(self.k_max):
            h = self.reasoning_cell(R, h)
            logits = self.predictor(h)
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            if entropy.mean() < self.epsilon:
                break
        
        return self.predictor(h)

class HPRNModel(nn.Module):
    """HPRN: Hierarchical Prototypes + Reasoning Network"""
    def __init__(self, backbone_name='resnet18', n_way=5, d_coarse=128, d_fine=128, k_max=4):
        super().__init__()
        self.backbone = BaselineBackbone(backbone_name)
        self.feat_dim = self.backbone.feat_dim
        
        self.prototypes = HierarchicalPrototypes(
            self.feat_dim, d_coarse, d_fine, n_way
        )
        self.reasoner = AdaptiveSymbolicReasoning(
            d_coarse + d_fine, 64, n_way, k_max
        )
        self.combine_weight = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, support_x, support_y, query_x):
        support_feat = self.backbone(support_x)
        query_feat = self.backbone(query_x)
        
        self.prototypes.compute_prototypes(support_feat, support_y)
        
        proto_logits = self.prototypes(query_feat)
        
        F_coarse = self.prototypes.ln_coarse(F.relu(self.prototypes.coarse_proj(query_feat)))
        F_fine = self.prototypes.ln_fine(F.relu(self.prototypes.fine_proj(query_feat)))
        alpha = torch.cat([F_coarse, F_fine], dim=-1)
        
        reason_logits = self.reasoner(alpha)
        
        weight = torch.sigmoid(self.combine_weight)
        logits = weight * proto_logits + (1 - weight) * reason_logits
        return logits

# ============================================
# TRAINING & EVALUATION
# ============================================
def train_baseline(backbone_name, train_dataset, val_dataset, device, 
                  epochs=10, lr=3e-4, n_episodes=200):
    """Train Baseline model (backbone only)"""
    print(f"\n{'='*80}")
    print(f"🔴 BASELINE TRAINING: {backbone_name.upper()}")
    print(f"{'='*80}")
    
    model = BaselineBackbone(backbone_name).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    sampler = FewShotSampler(train_dataset)
    
    best_acc = 0
    best_model_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_acc = 0
        
        pbar = tqdm(range(n_episodes), desc=f'Baseline {backbone_name} Epoch {epoch}')
        for _ in pbar:
            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            support_feat = model(support_x)
            query_feat = model(query_x)
            
            protos = model.compute_prototypes(support_feat, support_y, 5)
            logits = model.compute_logits(query_feat, protos)
            
            loss = F.cross_entropy(logits, query_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pred = logits.argmax(dim=1)
            acc = (pred == query_y).float().mean().item()
            total_acc += acc
            pbar.set_postfix({'acc': f'{acc*100:.1f}%'})
        
        # Evaluate on validation
        model.eval()
        val_acc = 0
        sampler_val = FewShotSampler(val_dataset)
        
        with torch.no_grad():
            for _ in range(50):
                support_x, support_y, query_x, query_y = sampler_val.sample_episode()
                support_x, support_y = support_x.to(device), support_y.to(device)
                query_x, query_y = query_x.to(device), query_y.to(device)
                
                support_feat = model(support_x)
                query_feat = model(query_x)
                
                protos = model.compute_prototypes(support_feat, support_y, 5)
                logits = model.compute_logits(query_feat, protos)
                
                pred = logits.argmax(dim=1)
                val_acc += (pred == query_y).float().mean().item()
        
        val_acc /= 50
        print(f"[{backbone_name}] Epoch {epoch} - Train Acc: {total_acc/n_episodes*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = model.state_dict().copy()
    
    return model, best_acc

def train_hprn(backbone_name, train_dataset, val_dataset, device, 
              hprn_config, epochs=10):
    """Train HPRN model"""
    print(f"\n{'='*80}")
    print(f"🔵 HPRN TRAINING: {backbone_name.upper()}")
    print(f"Config: {hprn_config}")
    print(f"{'='*80}")
    
    model = HPRNModel(
        backbone_name=backbone_name,
        d_coarse=hprn_config['d_coarse'],
        d_fine=hprn_config['d_fine'],
        k_max=hprn_config['k_max']
    ).to(device)
    
    optimizer = optim.Adam([
        {'params': model.backbone.parameters(), 'lr': hprn_config['lr_backbone']},
        {'params': model.prototypes.parameters(), 'lr': hprn_config['lr_main']},
        {'params': model.reasoner.parameters(), 'lr': hprn_config['lr_main']}
    ])
    
    sampler = FewShotSampler(train_dataset)
    best_acc = 0
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_acc = 0
        
        pbar = tqdm(range(200), desc=f'HPRN {backbone_name} Epoch {epoch}')
        for _ in pbar:
            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            logits = model(support_x, support_y, query_x)
            
            loss_ce = F.cross_entropy(logits, query_y)
            loss_div = model.prototypes.diversity_loss()
            loss_ortho = model.prototypes.orthogonality_loss()
            
            loss = loss_ce + 0.1 * loss_div + 0.05 * loss_ortho
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pred = logits.argmax(dim=1)
            acc = (pred == query_y).float().mean().item()
            total_acc += acc
            pbar.set_postfix({'acc': f'{acc*100:.1f}%'})
        
        # Evaluate
        model.eval()
        val_acc = 0
        sampler_val = FewShotSampler(val_dataset)
        
        with torch.no_grad():
            for _ in range(50):
                support_x, support_y, query_x, query_y = sampler_val.sample_episode()
                support_x, support_y = support_x.to(device), support_y.to(device)
                query_x, query_y = query_x.to(device), query_y.to(device)
                
                logits = model(support_x, support_y, query_x)
                pred = logits.argmax(dim=1)
                val_acc += (pred == query_y).float().mean().item()
        
        val_acc /= 50
        print(f"[{backbone_name}] Epoch {epoch} - Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
    
    return model, best_acc

def evaluate_model(model, test_dataset, device, n_episodes=100, is_hprn=False):
    """Evaluate model on test set"""
    model.eval()
    sampler = FewShotSampler(test_dataset)
    total_acc = 0
    
    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc='Testing'):
            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            if is_hprn:
                logits = model(support_x, support_y, query_x)
            else:
                support_feat = model(support_x)
                query_feat = model(query_x)
                protos = model.compute_prototypes(support_feat, support_y, 5)
                logits = model.compute_logits(query_feat, protos)
            
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
    
    return total_acc / n_episodes

# ============================================
# GRIDSEARCH HPRN
# ============================================
def gridsearch_hprn_config(backbone_name, train_dataset, val_dataset, device):
    """GridSearch HPRN config cho backbone"""
    print(f"\n{'='*60}")
    print(f"🔍 GRIDSEARCH HPRN CONFIG: {backbone_name.upper()}")
    print(f"{'='*60}")
    
    # Simple GridSearch
    d_coarse_options = [64, 128]
    d_fine_options = [64, 128]
    k_max_options = [3, 4, 5]
    
    best_config = None
    best_acc = 0
    
    for d_coarse in d_coarse_options:
        for d_fine in d_fine_options:
            for k_max in k_max_options:
                config = {
                    'd_coarse': d_coarse,
                    'd_fine': d_fine,
                    'k_max': k_max,
                    'lr_main': 5e-4,
                    'lr_backbone': 5e-5,
                    'tau': 0.1,
                    'lambda_mix': 0.5
                }
                
                # Quick training (3 epochs)
                model, val_acc = train_hprn(
                    backbone_name, train_dataset, val_dataset, device,
                    config, epochs=3
                )
                
                print(f"Config d_coarse={d_coarse} d_fine={d_fine} k_max={k_max}: {val_acc*100:.2f}%")
                
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_config = config
    
    print(f"\n✅ Best config: {best_config} -> Val Acc: {best_acc*100:.2f}%")
    return best_config

# ============================================
# MAIN COMPARISON
# ============================================
def main():
    print("\n" + "="*80)
    print("🚀 FULL BACKBONE COMPARISON - BASELINE vs HPRN")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load datasets
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = MiniImageNetDataset(split='train', transform=transform)
    val_dataset = MiniImageNetDataset(split='val', transform=transform)
    test_dataset = MiniImageNetDataset(split='test', transform=transform)
    
    backbones = ['resnet12', 'resnet18', 'resnet34', 'resnet50', 'mobilenet', 'efficientnet', 'densenet']
    
    results = []
    
    for backbone in backbones:
        print(f"\n\n{'#'*80}")
        print(f"# TESTING BACKBONE: {backbone.upper()}")
        print(f"{'#'*80}")
        
        # 1. Train Baseline
        baseline_model, baseline_val = train_baseline(
            backbone, train_dataset, val_dataset, device, epochs=5
        )
        baseline_test = evaluate_model(baseline_model, test_dataset, device, n_episodes=100)
        
        # 2. GridSearch HPRN
        hprn_config = gridsearch_hprn_config(backbone, train_dataset, val_dataset, device)
        
        # 3. Train best HPRN
        hprn_model, hprn_val = train_hprn(
            backbone, train_dataset, val_dataset, device, hprn_config, epochs=5
        )
        hprn_test = evaluate_model(hprn_model, test_dataset, device, n_episodes=100, is_hprn=True)
        
        # 4. Calculate improvement
        improvement = (hprn_test - baseline_test) * 100
        improvement_pct = (improvement / (baseline_test * 100)) * 100 if baseline_test > 0 else 0
        
        result = {
            'backbone': backbone,
            'baseline_test_acc': f"{baseline_test*100:.2f}%",
            'hprn_test_acc': f"{hprn_test*100:.2f}%",
            'improvement': f"{improvement:.2f}%",
            'improvement_pct': f"{improvement_pct:.2f}%",
            'best_hprn_config': json.dumps(hprn_config)
        }
        
        results.append(result)
        
        print(f"\n{'='*80}")
        print(f"📊 RESULTS FOR {backbone.upper()}")
        print(f"{'='*80}")
        print(f"Baseline Test Accuracy:  {baseline_test*100:.2f}%")
        print(f"HPRN Test Accuracy:      {hprn_test*100:.2f}%")
        print(f"Improvement:             {improvement:.2f}% ({improvement_pct:.2f}% relative)")
        print(f"Best HPRN Config:        {hprn_config}")
    
    df_results = pd.DataFrame(results)
    df_results.to_csv('backbone_comparison_results.csv', index=False)
    
    with open('backbone_comparison_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n\n{'='*80}")
    print(f"✅ FINAL COMPARISON TABLE")
    print(f"{'='*80}")
    print(df_results.to_string(index=False))
    
    print(f"\n💾 Results saved to:")
    print(f"   ├── backbone_comparison_results.csv")
    print(f"   └── backbone_comparison_results.json")

if __name__ == '__main__':
    main()
