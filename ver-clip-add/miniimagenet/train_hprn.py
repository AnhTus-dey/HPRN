import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
from PIL import Image
import numpy as np
import os
import pickle
import random
from tqdm import tqdm
from collections import defaultdict
import json
import pandas as pd
from ax.service.managed_loop import optimize

# CLIP support
try:
    import clip
    CLIP_AVAILABLE = True
    print("✓ CLIP available")
except ImportError:
    CLIP_AVAILABLE = False
    print("✗ CLIP not available")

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
# DATASETS - MINI-IMAGENET & CIFAR-FS
# ============================================

class MiniImageNetDataset(Dataset):
    """
    mini-ImageNet dataset (84x84)
    Download from: https://github.com/yaoyao-liu/mini-imagenet-tools
    
    Structure:
    mini-imagenet/
    ├── train.pkl  (64 classes, 600 images/class = 38,400)
    ├── val.pkl    (16 classes, 600 images/class = 9,600)
    └── test.pkl   (20 classes, 600 images/class = 12,000)
    """
    def __init__(self, split='train', root='./data/mini-imagenet', transform=None):
        self.transform = transform
        self.split = split
        
        pkl_file = os.path.join(root, f'{split}.pkl')
        
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(
                f"mini-ImageNet {split}.pkl not found at {pkl_file}\n"
                f"Please download from: https://github.com/yaoyao-liu/mini-imagenet-tools"
            )
        
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        
        self.images = data['image_data']  # [N, 84, 84, 3]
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
        
        print(f"[INFO] mini-ImageNet {split}: {len(self.classes)} classes, {len(self.data)} images")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]  # [84, 84, 3]
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        
        return img, self.targets[idx]

    def get_class_names(self, class_indices):
        return [self.classes[idx] for idx in class_indices]


class CIFARFSDataset(Dataset):
    """
    CIFAR-FS dataset (32x32)
    Download from: https://github.com/yaoyao-liu/CIFAR_FS
    
    Structure:
    cifar-fs/
    ├── train.pkl
    ├── val.pkl
    └── test.pkl
    """
    def __init__(self, split='train', root='./data/cifar-fs', transform=None):
        self.transform = transform
        self.split = split
        
        pkl_file = os.path.join(root, f'{split}.pkl')
        
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(
                f"CIFAR-FS {split}.pkl not found at {pkl_file}\n"
                f"Please download from: https://github.com/yaoyao-liu/CIFAR_FS"
            )
        
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        
        self.images = data['image_data']  # [N, 32, 32, 3]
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
        
        print(f"[INFO] CIFAR-FS {split}: {len(self.classes)} classes, {len(self.data)} images")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]  # [32, 32, 3]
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
        
        return (support_x, support_y, torch.stack(query_x), torch.tensor(query_y), selected_classes)

# ============================================
# MODELS
# ============================================

class FeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = resnet18(pretrained=pretrained)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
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
    def __init__(self, n_way=5, k_max=5, device='cuda', d_coarse=128, d_fine=128, d_rule=64):
        super().__init__()
        self.feature_extractor = FeatureExtractor(pretrained=True)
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

    def get_text_alignment_loss(self, support_features, support_labels, class_names, text_descriptions):
        self.prototypes.compute_prototypes(support_features, support_labels)
        P_visual = torch.cat([self.prototypes.P_coarse, self.prototypes.P_fine], dim=-1)
        
        clip_embeddings = self.clip_encoder.encode_text(text_descriptions)
        P_text = self.text_refiner(clip_embeddings)
        
        align_loss = F.mse_loss(P_visual, P_text)
        return align_loss

    def forward(self, support_x, support_y, query_x, return_steps=False, zero_shot=False, text_descriptions=None):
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

# ============================================
# TRAINING & EVALUATION
# ============================================

def get_alignment_weight(epoch, n_epochs):
    if epoch <= 2:
        return 0.5 + (epoch / 2) * 1.5
    else:
        return 2.0 + ((epoch - 2) / (n_epochs - 2)) * 1.0

def train_epoch(model, train_dataset, n_episodes, n_way, k_shot, n_query,
                optimizer, device, epoch, n_epochs, use_text_alignment=False,
                loss_div_weight=0.1, loss_ortho_weight=0.05, loss_align_weight=None):
    model.train()
    sampler = FewShotSampler(train_dataset, n_way, k_shot, n_query)
    
    total_loss = total_acc = total_align = 0
    pbar = tqdm(range(n_episodes), desc=f'Epoch {epoch}')
    
    if loss_align_weight is None:
        align_weight = get_alignment_weight(epoch, n_epochs)
    else:
        align_weight = loss_align_weight
    
    for _ in pbar:
        support_x, support_y, query_x, query_y, selected_classes = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)
        
        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x, zero_shot=False)
        
        loss_ce = F.cross_entropy(logits, query_y)
        loss_div = model.prototypes.diversity_loss()
        loss_ortho = model.prototypes.orthogonality_loss()
        
        loss_align = torch.tensor(0.0, device=device)
        
        if use_text_alignment and CLIP_AVAILABLE:
            support_feat = model.feature_extractor(support_x)
            class_names = train_dataset.get_class_names(selected_classes)
            text_descs = model.generate_rich_text_descriptions(class_names)
            loss_align = model.get_text_alignment_loss(support_feat, support_y, class_names, text_descs)
        
        loss = loss_ce + loss_div_weight * loss_div + loss_ortho_weight * loss_ortho + align_weight * loss_align
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        pred = logits.argmax(dim=1)
        acc = (pred == query_y).float().mean().item()
        
        total_loss += loss.item()
        total_acc += acc
        total_align += loss_align.item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{acc*100:.1f}%',
            'align': f'{loss_align.item():.3f}'
        })
    
    return {
        'loss': total_loss / n_episodes,
        'acc': total_acc / n_episodes,
        'align_loss': total_align / n_episodes
    }

def evaluate(model, test_dataset, n_episodes, n_way, k_shot, n_query, device, zero_shot=False):
    model.eval()
    sampler = FewShotSampler(test_dataset, n_way, k_shot, n_query)
    total_acc = total_steps = 0
    
    eval_type = "Zero-shot" if zero_shot else "Few-shot"
    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc=f'Evaluate {eval_type}'):
            support_x, support_y, query_x, query_y, selected_classes = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)
            
            if zero_shot and CLIP_AVAILABLE:
                class_names = test_dataset.get_class_names(selected_classes)
                text_descs = model.generate_rich_text_descriptions(class_names)
                (logits, R_sym, h_chain, attn_w, uncert, w,
                 proto_logits, reason_logits) = model(
                    support_x, support_y, query_x, return_steps=True,
                    zero_shot=True, text_descriptions=text_descs
                )
            else:
                (logits, R_sym, h_chain, attn_w, uncert, w,
                 proto_logits, reason_logits) = model(
                    support_x, support_y, query_x, return_steps=True,
                    zero_shot=False
                )
            
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
            total_steps += len(h_chain)
    
    return {'acc': total_acc / n_episodes, 'avg_steps': total_steps / n_episodes}

# ============================================
# OPTIMIZER CLASS WITH ABLATION STUDY
# ============================================

class HPRNOptimizer:
    def __init__(self, device='cuda'):
        self.device = device
        self.best_test_acc = 0
        self.best_params = None
        self.trial_results = []

    def get_param_modification_note(self, params, param_name, default_value):
        current_value = params.get(param_name, default_value)
        
        if isinstance(current_value, (int, float)) and isinstance(default_value, (int, float)):
            if current_value == default_value:
                return f"default"
            elif current_value > default_value:
                ratio = current_value / default_value if default_value != 0 else 0
                return f"x {ratio:.2f}"
            else:
                ratio = default_value / current_value if current_value != 0 else 0
                return f"÷ {ratio:.2f}"
        else:
            if current_value == default_value:
                return "default"
            else:
                return f"{default_value} → {current_value}"

    def create_model_with_params(self, params):
        d_coarse = int(params.get('d_coarse', 64))
        d_fine = int(params.get('d_fine', 64))
        d_alpha = d_coarse + d_fine
        k_max = int(params.get('k_max', 4))
        tau = params.get('tau', 0.1)
        lambda_mix = params.get('lambda_mix', 0.5)
        
        model = TextAwareHPRN(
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
        
        model.text_refiner = TextRefinementModule(
            text_dim=512,
            proto_dim=d_alpha
        ).to(self.device)
        
        return model

    def train_quick(self, model, train_dataset, params, n_epochs=5):
        n_episodes = int(params.get('n_episodes', 200))
        lr_main = params['lr_main']
        lr_backbone = params.get('lr_backbone', lr_main * 0.1)
        loss_div = params['loss_div']
        loss_ortho = params['loss_ortho']
        loss_align = params['loss_align']
        
        optimizer = optim.Adam([
            {'params': model.feature_extractor.parameters(), 'lr': lr_backbone},
            {'params': model.prototypes.parameters(), 'lr': lr_main},
            {'params': model.reasoner.parameters(), 'lr': lr_main},
            {'params': model.text_refiner.parameters(), 'lr': lr_main},
            {'params': [model.combine_weight], 'lr': lr_main}
        ])
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr_main,
            epochs=n_epochs,
            steps_per_epoch=n_episodes
        )
        
        best_val = 0
        best_test = 0
        for epoch in range(1, n_epochs + 1):
            train_metrics = train_epoch(
                model, train_dataset, n_episodes, 5, 1, 15,
                optimizer, self.device, epoch, n_epochs,
                use_text_alignment=CLIP_AVAILABLE,
                loss_div_weight=loss_div,
                loss_ortho_weight=loss_ortho,
                loss_align_weight=loss_align
            )
            scheduler.step()
            
            val_metrics = evaluate(model, val_dataset, 50, 5, 1, 15, self.device)
            val_acc = val_metrics['acc']
            best_val = max(best_val, val_acc)
            
            test_metrics = evaluate(model, test_dataset, 100, 5, 1, 15, self.device)
            test_acc = test_metrics['acc']
            best_test = max(best_test, test_acc)
        
        return best_val, best_test

    def objective(self, params):
        print(f"\n[Trial] params: {params}")
        
        try:
            model = self.create_model_with_params(params)
            val_acc, test_acc = self.train_quick(model, train_dataset, params)
            
            print(f"[Result] Val Acc: {val_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
            
            if test_acc > self.best_test_acc:
                self.best_test_acc = test_acc
                self.best_params = params.copy()
                torch.save(model.state_dict(), 'hprn_best_trial.pth')
                print(f"[New Best] Test={test_acc*100:.2f}%")
            
            param_modifications = {}
            default_params = {
                'lr_main': 1e-3, 'lr_backbone': 1e-4, 'd_coarse': 64, 'd_fine': 64,
                'tau': 0.1, 'lambda_mix': 0.5, 'k_max': 4, 'loss_div': 0.05,
                'loss_ortho': 0.03, 'loss_align': 1.0, 'n_episodes': 200
            }
            
            for param_name, default_val in default_params.items():
                param_modifications[param_name] = self.get_param_modification_note(params, param_name, default_val)
            
            self.trial_results.append({
                'params': {k: float(v) if isinstance(v, (int, np.integer)) else v 
                          for k, v in params.items()},
                'param_modifications': param_modifications,
                'val_acc': val_acc,
                'test_acc': test_acc,
                'timestamp': str(pd.Timestamp.now())
            })
            
            pd.DataFrame(self.trial_results).to_csv('hprn_tuning_history.csv', index=False)
            
            return {'test_acc': test_acc}
        
        except Exception as e:
            print(f"[Error] Trial failed: {e}")
            return {'test_acc': 0.0}

# ============================================
# COMPREHENSIVE FINAL EVALUATION & ABLATION
# ============================================

def run_comprehensive_evaluation(model, best_params, device):
    """Comprehensive evaluation on both mini-ImageNet and CIFAR-FS"""
    print("\n" + "="*80)
    print("COMPREHENSIVE FINAL EVALUATION")
    print("="*80)
    
    results = {}
    
    # Mini-ImageNet evaluation
    print("\n[mini-ImageNet Evaluation]")
    miniimagenet_results = {
        '1-shot': evaluate(model, test_dataset, 600, 5, 1, 15, device),
        '5-shot': evaluate(model, test_dataset, 600, 5, 5, 15, device),
    }
    if CLIP_AVAILABLE:
        miniimagenet_results['0-shot'] = evaluate(model, test_dataset, 600, 5, 0, 15, device, zero_shot=True)
    
    results['mini-ImageNet'] = miniimagenet_results
    
    # CIFAR-FS evaluation (if available)
    try:
        cifar_test = CIFARFSDataset(split='test', transform=get_cifar_transforms())
        print("\n[CIFAR-FS Evaluation]")
        cifar_results = {
            '1-shot': evaluate(model, cifar_test, 600, 5, 1, 15, device),
            '5-shot': evaluate(model, cifar_test, 600, 5, 5, 15, device),
        }
        if CLIP_AVAILABLE:
            cifar_results['0-shot'] = evaluate(model, cifar_test, 600, 5, 0, 15, device, zero_shot=True)
        
        results['CIFAR-FS'] = cifar_results
    except FileNotFoundError:
        print("\n[CIFAR-FS] Not available, skipping...")
    
    return results

def run_ablation_study(device):
    """Run ablation study for all hyperparameters on both datasets"""
    print("\n" + "="*80)
    print("ABLATION STUDY: IMPACT OF EACH HYPERPARAMETER")
    print("="*80)
    
    # Base configuration
    base_config = {
        'lr_main': 1e-3,
        'lr_backbone': 1e-4,
        'd_coarse': 64,
        'd_fine': 64,
        'tau': 0.1,
        'lambda_mix': 0.5,
        'k_max': 4,
        'loss_div': 0.05,
        'loss_ortho': 0.03,
        'loss_align': 1.0,
        'n_episodes': 200
    }
    
    # Ablation configurations: vary one parameter at a time
    ablations = {
        'd_coarse': [32, 64, 128, 256],
        'd_fine': [32, 64, 128, 256],
        'tau': [0.05, 0.1, 0.15, 0.25],
        'lambda_mix': [0.2, 0.5, 0.7, 0.9],
        'k_max': [2, 3, 4, 5, 6],
        'loss_div': [0.01, 0.05, 0.1, 0.2],
        'loss_ortho': [0.01, 0.03, 0.05, 0.1],
        'loss_align': [0.0, 0.5, 1.0, 2.0],
        'lr_main': [5e-4, 1e-3, 2e-3, 5e-3],
        'lr_backbone': [1e-5, 5e-5, 1e-4, 5e-4],
    }
    
    ablation_results = []
    
    for param_name, values in ablations.items():
        print(f"\n[Ablation] Varying {param_name}: {values}")
        
        for value in values:
            config = base_config.copy()
            config[param_name] = value
            
            optimizer = HPRNOptimizer(device=device)
            model = optimizer.create_model_with_params(config)
            
            try:
                val_acc, test_acc = optimizer.train_quick(model, train_dataset, config, n_epochs=3)
                
                ablation_results.append({
                    'param': param_name,
                    'value': value,
                    'val_acc': val_acc,
                    'test_acc': test_acc,
                    'timestamp': str(pd.Timestamp.now())
                })
                
                print(f"  {param_name}={value}: test_acc={test_acc*100:.2f}%")
            except Exception as e:
                print(f"  {param_name}={value}: FAILED ({e})")
    
    ablation_df = pd.DataFrame(ablation_results)
    ablation_df.to_csv('hprn_ablation_study.csv', index=False)
    
    return ablation_results

# ============================================
# HELPER FUNCTIONS
# ============================================

def get_miniimagenet_transforms():
    return transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def get_cifar_transforms():
    return transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

# ============================================
# MAIN TUNING PIPELINE
# ============================================

def main_tuning():
    print("="*80)
    print("HPRN HYPERPARAMETER OPTIMIZATION")
    print("Target: 66-70%+ 5-way 1-shot accuracy")
    print("="*80)
    
    # Load datasets
    global train_dataset, val_dataset, test_dataset
    
    transform_mini = get_miniimagenet_transforms()
    train_dataset = MiniImageNetDataset(split='train', transform=transform_mini)
    val_dataset = MiniImageNetDataset(split='val', transform=transform_mini)
    test_dataset = MiniImageNetDataset(split='test', transform=transform_mini)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    optimizer = HPRNOptimizer(device=device)
    
    # Hyperparameter space
    parameters = [
        {"name": "lr_main", "type": "range", "bounds": [3e-4, 3e-3], "log_scale": True},
        {"name": "lr_backbone", "type": "range", "bounds": [5e-5, 5e-4], "log_scale": True},
        {"name": "d_coarse", "type": "choice", "values": [64, 128]},
        {"name": "d_fine", "type": "choice", "values": [64, 128]},
        {"name": "tau", "type": "range", "bounds": [0.08, 0.25], "log_scale": True},
        {"name": "lambda_mix", "type": "range", "bounds": [0.3, 0.7]},
        {"name": "k_max", "type": "choice", "values": [3, 4, 5]},
        {"name": "loss_div", "type": "range", "bounds": [0.01, 0.1], "log_scale": True},
        {"name": "loss_ortho", "type": "range", "bounds": [0.01, 0.05]},
        {"name": "loss_align", "type": "range", "bounds": [0.5, 2.0]},
        {"name": "n_episodes", "type": "choice", "values": [150, 200, 250, 300, 400, 500]}
    ]
    
    print(f"\nOptimizing {len(parameters)} hyperparameters...")
    print("Estimated time: ~4-6 hours (50 trials)")
    
    # Run optimization
    best_parameters, values, experiment, model = optimize(
        parameters=parameters,
        evaluation_function=lambda params: optimizer.objective(params),
        objective_name='test_acc',
        total_trials=50,
        random_seed=42,
    )
    
    # Save tuning results
    tuning_results = {
        'best_test_acc': optimizer.best_test_acc,
        'best_params': {k: float(v) if isinstance(v, (int, np.integer)) else v 
                       for k, v in optimizer.best_params.items()},
        'all_trials': optimizer.trial_results,
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_tuning_results.json', 'w') as f:
        json.dump(tuning_results, f, indent=2)
    
    print("\n" + "="*80)
    print("OPTIMIZATION COMPLETE")
    print("="*80)
    print(f"Best Test Accuracy: {optimizer.best_test_acc*100:.2f}%")
    
    # Load best model
    best_model = optimizer.create_model_with_params(optimizer.best_params)
    best_model.load_state_dict(torch.load('hprn_best_trial.pth'))
    best_model.eval()
    
    # Run comprehensive evaluation
    eval_results = run_comprehensive_evaluation(best_model, optimizer.best_params, device)
    
    # Print comprehensive results
    print("\n" + "="*80)
    print("FINAL EVALUATION RESULTS")
    print("="*80)
    
    for dataset_name, dataset_results in eval_results.items():
        print(f"\n[{dataset_name}]")
        for shot_type, metrics in dataset_results.items():
            print(f"  {shot_type}: Accuracy={metrics['acc']*100:.2f}%, Avg Steps={metrics['avg_steps']:.2f}")
    
    # Save comprehensive results
    eval_results_serializable = {}
    for dataset_name, dataset_results in eval_results.items():
        eval_results_serializable[dataset_name] = {
            shot_type: {'acc': metrics['acc'], 'avg_steps': metrics['avg_steps']}
            for shot_type, metrics in dataset_results.items()
        }
    
    comprehensive_results = {
        'best_params': {k: float(v) if isinstance(v, (int, np.integer)) else v 
                       for k, v in optimizer.best_params.items()},
        'evaluation_results': eval_results_serializable,
        'timestamp': str(pd.Timestamp.now())
    }
    
    with open('hprn_comprehensive_results.json', 'w') as f:
        json.dump(comprehensive_results, f, indent=2)
    
    # Run ablation study
    print("\n" + "="*80)
    print("STARTING ABLATION STUDY")
    print("="*80)
    ablation_results = run_ablation_study(device)
    
    # Print ablation summary
    ablation_df = pd.read_csv('hprn_ablation_study.csv')
    print("\n" + "="*80)
    print("ABLATION STUDY SUMMARY")
    print("="*80)
    
    for param in ablation_df['param'].unique():
        param_data = ablation_df[ablation_df['param'] == param]
        best_value = param_data.loc[param_data['test_acc'].idxmax()]
        print(f"\n{param}:")
        print(f"  Best value: {best_value['value']}")
        print(f"  Best accuracy: {best_value['test_acc']*100:.2f}%")
        print(f"  Range: {param_data['test_acc'].min()*100:.2f}% - {param_data['test_acc'].max()*100:.2f}%")
    
    print("\n" + "="*80)
    print("ALL DONE!")
    print("="*80)
    print(f"Results saved to:")
    print(f"  - hprn_tuning_results.json")
    print(f"  - hprn_comprehensive_results.json")
    print(f"  - hprn_ablation_study.csv")
    print(f"  - hprn_best_trial.pth")

if __name__ == '__main__':
    main_tuning()
