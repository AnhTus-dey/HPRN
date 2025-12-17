"""
HPRN on mini-ImageNet
======================
Hierarchical Prototype Reasoning Network for mini-ImageNet
- 100 classes (64 train / 16 val / 20 test)
- 84x84 RGB images
- Standard few-shot benchmark
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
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

# CLIP support
try:
    import clip
    CLIP_AVAILABLE = True
    print("✅ CLIP available")
except ImportError:
    CLIP_AVAILABLE = False
    print("❌ CLIP not available")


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
# MINI-IMAGENET DATASET
# ============================================
class MiniImageNetDataset(Dataset):
    """
    mini-ImageNet dataset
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
                f"Please download from: https://github.com/yaoyao-liu/mini-imagenet-tools\n"
                f"Or run: python download_miniimagenet.py"
            )
        
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        
        # data format: {'image_data': array, 'class_dict': {class_name: [indices]}}
        self.images = data['image_data']  # [N, 84, 84, 3]
        self.class_dict = data['class_dict']
        
        # Build class mapping
        self.classes = sorted(self.class_dict.keys())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Build flat list
        self.data = []
        self.targets = []
        for class_name, indices in self.class_dict.items():
            class_idx = self.class_to_idx[class_name]
            for img_idx in indices:
                self.data.append(self.images[img_idx])
                self.targets.append(class_idx)
        
        print(f"[INFO] mini-ImageNet {split}: {len(self.classes)} classes, "
              f"{len(self.data)} images")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img = self.data[idx]  # [84, 84, 3]
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        
        return img, self.targets[idx]
    
    def get_class_names(self, class_indices):
        """Get class names for given indices"""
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
        
        # Handle zero-shot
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
# MODELS (SAME AS CIFAR VERSION)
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
    def __init__(self, d_feat, d_coarse, d_fine, n_way):
        super().__init__()
        self.coarse_proj = nn.Linear(d_feat, d_coarse)
        self.fine_proj = nn.Linear(d_feat, d_fine)
        
        self.n_way = n_way
        self.d_coarse = d_coarse
        self.d_fine = d_fine
        self.tau = 0.1
        self.lambda_mix = 0.5
        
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
    def __init__(self, n_way=5, k_max=5, device='cuda'):
        super().__init__()
        self.feature_extractor = FeatureExtractor(pretrained=True)
        d_feat = 512
        d_coarse = 128
        d_fine = 128
        d_alpha = d_coarse + d_fine
        d_rule = 64
        
        self.prototypes = HierarchicalPrototypes(d_feat, d_coarse, d_fine, n_way)
        self.reasoner = AdaptiveSymbolicReasoning(d_alpha, d_rule, n_way, k_max)
        self.combine_weight = nn.Parameter(torch.tensor(0.5))
        
        self.clip_encoder = CLIPTextEncoder(device=device)
        self.text_refiner = TextRefinementModule(text_dim=512, proto_dim=d_coarse + d_fine)
        self.device = device
    
    def generate_rich_text_descriptions(self, class_names):
        """Generate text descriptions for mini-ImageNet classes"""
        descriptions = []
        for class_name in class_names:
            # mini-ImageNet uses synset names like 'n01532829'
            # Convert to readable descriptions
            desc = f"a photo of {class_name.replace('_', ' ')}"
            descriptions.append(desc)
        return descriptions
    
    def compute_text_prototypes(self, text_descriptions):
        if not CLIP_AVAILABLE:
            raise RuntimeError("CLIP not available for zero-shot")
        
        clip_embeddings = self.clip_encoder.encode_text(text_descriptions)
        refined_text = self.text_refiner(clip_embeddings)
        
        P_text_coarse = refined_text[:, :128]
        P_text_fine = refined_text[:, 128:]
        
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


# ============================================
# TRAINING & EVALUATION
# ============================================
def get_alignment_weight(epoch, n_epochs):
    if epoch <= 2:
        return 0.5 + (epoch / 2) * 1.5
    else:
        return 2.0 + ((epoch - 2) / (n_epochs - 2)) * 1.0


def train_epoch(model, train_dataset, n_episodes, n_way, k_shot, n_query,
                optimizer, device, epoch, n_epochs, use_text_alignment=False):
    model.train()
    sampler = FewShotSampler(train_dataset, n_way, k_shot, n_query)
    
    total_loss = total_acc = total_align = 0
    pbar = tqdm(range(n_episodes), desc=f'Epoch {epoch}')
    
    align_weight = get_alignment_weight(epoch, n_epochs)
    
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
            loss_align = model.get_text_alignment_loss(
                support_feat, support_y, class_names, text_descs
            )
        
        loss = loss_ce + 0.1 * loss_div + 0.05 * loss_ortho + align_weight * loss_align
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


def evaluate(model, test_dataset, n_episodes, n_way, k_shot, n_query, 
             device, zero_shot=False):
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
# MAIN
# ============================================
def main():
    print("\n" + "="*70)
    print("HPRN ON MINI-IMAGENET")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")
    print(f"[INFO] CLIP: {'Available' if CLIP_AVAILABLE else 'Not available'}")
    
    config = {
        'n_way': 5,
        'k_shot_train': 1,
        'k_shot_test': 1,
        'n_query': 15,
        'n_train_episodes': 600,
        'n_test_episodes': 600,
        'n_epochs': 10,
        'lr_backbone': 1e-4,
        'lr_main': 1e-3,
        'k_max': 5,
        'use_text_alignment': CLIP_AVAILABLE
    }
    
    # ImageNet normalization
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    print("\n[INFO] Loading mini-ImageNet...")
    try:
        train_dataset = MiniImageNetDataset(split='train', transform=transform)
        val_dataset = MiniImageNetDataset(split='val', transform=transform)
        test_dataset = MiniImageNetDataset(split='test', transform=transform)
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\n📥 TO DOWNLOAD MINI-IMAGENET:")
        print("1. Visit: https://github.com/yaoyao-liu/mini-imagenet-tools")
        print("2. Download train.pkl, val.pkl, test.pkl")
        print("3. Place in: ./data/mini-imagenet/")
        return
    
    model = TextAwareHPRN(n_way=config['n_way'], k_max=config['k_max'], 
                          device=device).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Parameters: {n_params:,}")
    
    optimizer = optim.Adam([
        {'params': model.feature_extractor.parameters(), 'lr': config['lr_backbone']},
        {'params': model.prototypes.parameters(), 'lr': config['lr_main']},
        {'params': model.reasoner.parameters(), 'lr': config['lr_main']},
        {'params': model.text_refiner.parameters(), 'lr': config['lr_main']},
        {'params': [model.combine_weight], 'lr': config['lr_main']}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    best_val_acc = 0.0
    history = {'train_acc': [], 'val_acc': [], 'test_1shot': [], 'test_5shot': []}
    
    print("\n" + "="*70)
    print("TRAINING START")
    print("="*70)
    
    for epoch in range(1, config['n_epochs'] + 1):
        train_metrics = train_epoch(
            model, train_dataset,
            config['n_train_episodes'], config['n_way'],
            config['k_shot_train'], config['n_query'],
            optimizer, device, epoch, config['n_epochs'],
            use_text_alignment=config['use_text_alignment']
        )
        
        val_metrics = evaluate(
            model, val_dataset,
            config['n_test_episodes'] // 3,
            config['n_way'], config['k_shot_test'], config['n_query'],
            device, zero_shot=False
        )
        
        scheduler.step()
        history['train_acc'].append(train_metrics['acc'])
        history['val_acc'].append(val_metrics['acc'])
        
        print(f"\nEPOCH {epoch} | Train: {train_metrics['acc']*100:.2f}% | "
              f"Val: {val_metrics['acc']*100:.2f}%")
        
        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            torch.save(model.state_dict(), 'hprn_miniimagenet_best.pth')
            print(f"✅ Saved best model: {best_val_acc*100:.2f}%")
    
    # Final evaluation
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    # 1-shot
    final_1shot = evaluate(model, test_dataset, config['n_test_episodes'],
                           config['n_way'], 1, config['n_query'], device)
    print(f"\n📊 5-way 1-shot: {final_1shot['acc']*100:.2f}%")
    
    # 5-shot
    final_5shot = evaluate(model, test_dataset, config['n_test_episodes'],
                           config['n_way'], 5, config['n_query'], device)
    print(f"📊 5-way 5-shot: {final_5shot['acc']*100:.2f}%")
    
    # Zero-shot (if CLIP available)
    if config['use_text_alignment']:
        final_zs = evaluate(model, test_dataset, config['n_test_episodes'],
                           config['n_way'], 0, config['n_query'], device, zero_shot=True)
        print(f"📊 5-way 0-shot: {final_zs['acc']*100:.2f}%")
    
    torch.save(model.state_dict(), 'hprn_miniimagenet_final.pth')
    with open('hprn_miniimagenet_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("\n✅ Training complete!")
    print("Files saved:")
    print(" ├── hprn_miniimagenet_best.pth")
    print(" ├── hprn_miniimagenet_final.pth")
    print(" └── hprn_miniimagenet_config.json")


if __name__ == '__main__':
    main()