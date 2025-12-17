"""
HPRN Multi-Backbone Comparison
================================
Test 20 different CNN backbones for few-shot learning
Auto-saves best models and generates comparison report
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.datasets as datasets
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
from collections import defaultdict
import json
import time
from datetime import datetime
import pandas as pd

# CLIP support
try:
    import clip
    CLIP_AVAILABLE = True
    print("✅ CLIP available")
except ImportError:
    CLIP_AVAILABLE = False
    print("❌ CLIP not available - zero-shot will use fallback")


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
# AUTO-DOWNLOAD PRETRAINED WEIGHTS
# ============================================
def ensure_model_weights():
    """Pre-download all model weights to avoid runtime errors"""
    print("\n🔄 Checking pretrained weights...")
    
    models_to_download = [
        ('resnet18', models.resnet18),
        ('resnet34', models.resnet34),
        ('resnet50', models.resnet50),
        ('resnet101', models.resnet101),
        ('resnext50_32x4d', models.resnext50_32x4d),
        ('resnext101_32x8d', models.resnext101_32x8d),
        ('densenet121', models.densenet121),
        ('densenet169', models.densenet169),
        ('densenet201', models.densenet201),
        ('vgg11_bn', models.vgg11_bn),
        ('vgg16_bn', models.vgg16_bn),
        ('vgg19_bn', models.vgg19_bn),
        ('efficientnet_b0', models.efficientnet_b0),
        ('efficientnet_b1', models.efficientnet_b1),
        ('efficientnet_b2', models.efficientnet_b2),
        ('mobilenet_v2', models.mobilenet_v2),
        ('mobilenet_v3_small', models.mobilenet_v3_small),
        ('mobilenet_v3_large', models.mobilenet_v3_large),
        ('shufflenet_v2_x1_0', models.shufflenet_v2_x1_0),
        ('squeezenet1_1', models.squeezenet1_1),
    ]
    
    downloaded = 0
    cached = 0
    
    for name, model_fn in tqdm(models_to_download, desc="Downloading weights"):
        try:
            # Try to load - will download if not cached
            _ = model_fn(pretrained=True)
            downloaded += 1
        except Exception as e:
            print(f"  ⚠️  {name}: {e}")
            cached += 1
    
    print(f"✅ Downloaded: {downloaded} | Cached: {cached}")
    print()


# ============================================
# 20 BACKBONE ARCHITECTURES
# ============================================
BACKBONE_CONFIGS = {
    # ResNet family
    'resnet18': {'model': models.resnet18, 'feat_dim': 512},
    'resnet34': {'model': models.resnet34, 'feat_dim': 512},
    'resnet50': {'model': models.resnet50, 'feat_dim': 2048},
    'resnet101': {'model': models.resnet101, 'feat_dim': 2048},
    
    # ResNeXt family
    'resnext50': {'model': models.resnext50_32x4d, 'feat_dim': 2048},
    'resnext101': {'model': models.resnext101_32x8d, 'feat_dim': 2048},
    
    # DenseNet family
    'densenet121': {'model': models.densenet121, 'feat_dim': 1024},
    'densenet169': {'model': models.densenet169, 'feat_dim': 1664},
    'densenet201': {'model': models.densenet201, 'feat_dim': 1920},
    
    # VGG family
    'vgg11_bn': {'model': models.vgg11_bn, 'feat_dim': 4096},
    'vgg16_bn': {'model': models.vgg16_bn, 'feat_dim': 4096},
    'vgg19_bn': {'model': models.vgg19_bn, 'feat_dim': 4096},
    
    # EfficientNet family
    'efficientnet_b0': {'model': models.efficientnet_b0, 'feat_dim': 1280},
    'efficientnet_b1': {'model': models.efficientnet_b1, 'feat_dim': 1280},
    'efficientnet_b2': {'model': models.efficientnet_b2, 'feat_dim': 1408},
    
    # MobileNet family
    'mobilenet_v2': {'model': models.mobilenet_v2, 'feat_dim': 1280},
    'mobilenet_v3_small': {'model': models.mobilenet_v3_small, 'feat_dim': 576},
    'mobilenet_v3_large': {'model': models.mobilenet_v3_large, 'feat_dim': 960},
    
    # Others
    'shufflenet_v2': {'model': models.shufflenet_v2_x1_0, 'feat_dim': 1024},
    'squeezenet': {'model': models.squeezenet1_1, 'feat_dim': 512},
}

# ============================================
# CIFAR-100 METADATA
# ============================================
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
    'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]

ANIMALS = {'bear', 'beaver', 'bee', 'beetle', 'butterfly', 'crab', 'crocodile',
           'dolphin', 'elephant', 'fish', 'fox', 'girl', 'hamster', 'kangaroo',
           'leopard', 'lion', 'lizard', 'lobster', 'man', 'mouse', 'otter',
           'rabbit', 'raccoon', 'seal', 'shark', 'shrew', 'snake', 'spider',
           'squirrel', 'tiger', 'trout', 'whale', 'wolf', 'woman', 'worm'}

OBJECTS = {'apple', 'bottle', 'bowl', 'bicycle', 'can', 'cup', 'lamp', 
           'keyboard', 'pickup_truck', 'telephone', 'television'}

# ============================================
# DATASET
# ============================================
class CIFARFSDataset(Dataset):
    def __init__(self, split='train', transform=None):
        self.transform = transform
        self.split = split

        train = (split != 'test')
        self.cifar100 = datasets.CIFAR100(root='./data', train=train, download=True)

        self.class_splits = {
            'train': list(range(64)),
            'val': list(range(64, 80)),
            'test': list(range(80, 100))
        }

        self.classes = self.class_splits[split]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.data = []
        self.targets = []
        for img, label in zip(self.cifar100.data, self.cifar100.targets):
            if label in self.classes:
                self.data.append(img)
                self.targets.append(self.class_to_idx[label])

        self.class_names = [CIFAR100_CLASSES[cls] for cls in self.classes]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.fromarray(self.data[idx])
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx]

    def get_class_names(self, class_indices):
        return [self.class_names[idx] for idx in class_indices]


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

        return (support_x, support_y,
                torch.stack(query_x), torch.tensor(query_y), selected_classes)


# ============================================
# ADAPTIVE FEATURE EXTRACTOR
# ============================================
class AdaptiveFeatureExtractor(nn.Module):
    """Universal feature extractor for any backbone"""
    def __init__(self, backbone_name='resnet18', pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name
        
        if backbone_name not in BACKBONE_CONFIGS:
            raise ValueError(f"Unknown backbone: {backbone_name}")
        
        config = BACKBONE_CONFIGS[backbone_name]
        base_model = config['model'](pretrained=pretrained)
        self.feat_dim = config['feat_dim']
        
        # Extract features based on architecture
        if 'resnet' in backbone_name or 'resnext' in backbone_name:
            self.features = nn.Sequential(*list(base_model.children())[:-1])
        elif 'densenet' in backbone_name:
            self.features = base_model.features
            self.features.add_module('relu', nn.ReLU(inplace=True))
            self.features.add_module('pool', nn.AdaptiveAvgPool2d((1, 1)))
        elif 'vgg' in backbone_name:
            self.features = base_model.features
            self.avgpool = base_model.avgpool
            self.classifier = nn.Sequential(*list(base_model.classifier.children())[:-1])
        elif 'efficientnet' in backbone_name:
            self.features = nn.Sequential(*list(base_model.children())[:-1])
        elif 'mobilenet' in backbone_name:
            self.features = base_model.features
            self.avgpool = nn.AdaptiveAvgPool2d(1)
        elif 'shufflenet' in backbone_name:
            self.features = nn.Sequential(
                base_model.conv1, base_model.maxpool,
                base_model.stage2, base_model.stage3, base_model.stage4,
                base_model.conv5
            )
            self.avgpool = nn.AdaptiveAvgPool2d(1)
        elif 'squeezenet' in backbone_name:
            self.features = base_model.features
            self.avgpool = nn.AdaptiveAvgPool2d(1)
        else:
            self.features = nn.Sequential(*list(base_model.children())[:-1])

    def forward(self, x):
        if 'vgg' in self.backbone_name:
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x
        elif 'mobilenet' in self.backbone_name or 'shufflenet' in self.backbone_name or 'squeezenet' in self.backbone_name:
            x = self.features(x)
            x = self.avgpool(x)
            return x.view(x.size(0), -1)
        else:
            x = self.features(x)
            return x.view(x.size(0), -1)


# ============================================
# CLIP & TEXT MODULES
# ============================================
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


# ============================================
# HPRN COMPONENTS
# ============================================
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

        for i in range(self.k_max):
            h = self.reasoning_cell(R, h)
            h_chain.append(h)
            logits = self.predictor(h)
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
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
            return logits, len(h_chain)
        return logits


# ============================================
# MAIN MODEL
# ============================================
class TextAwareHPRN(nn.Module):
    def __init__(self, backbone_name='resnet18', n_way=5, k_max=5, device='cuda'):
        super().__init__()
        self.backbone_name = backbone_name
        self.feature_extractor = AdaptiveFeatureExtractor(backbone_name, pretrained=True)
        d_feat = self.feature_extractor.feat_dim
        d_coarse = 128
        d_fine = 128
        d_alpha = d_coarse + d_fine
        d_rule = 64

        self.prototypes = HierarchicalPrototypes(d_feat, d_coarse, d_fine, n_way)
        self.reasoner = AdaptiveSymbolicReasoning(d_alpha, d_rule, n_way, k_max)
        self.combine_weight = nn.Parameter(torch.tensor(0.5))

        self.clip_encoder = CLIPTextEncoder(device=device)
        self.text_refiner = TextRefinementModule(text_dim=512, proto_dim=d_alpha)
        self.device = device

    def generate_rich_text_descriptions(self, class_names):
        descriptions = []
        templates = {
            'bear': "a large brown furry bear",
            'elephant': "a large gray mammal",
            'apple': "a small round red sweet fruit",
            'bicycle': "a red bicycle with wheels",
            'butterfly': "a colorful butterfly with wings",
        }
        
        for class_name in class_names:
            if class_name in templates:
                desc = templates[class_name]
            elif any(animal in class_name for animal in ANIMALS):
                desc = f"a {class_name} animal"
            elif any(obj in class_name for obj in OBJECTS):
                desc = f"a {class_name} object"
            else:
                desc = f"a photo of {class_name}"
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

    def forward(self, support_x, support_y, query_x, zero_shot=False, text_descriptions=None):
        support_feat = self.feature_extractor(support_x)
        query_feat = self.feature_extractor(query_x)

        if zero_shot and text_descriptions:
            self.compute_text_prototypes(text_descriptions)
        else:
            self.prototypes.compute_prototypes(support_feat, support_y)

        proto_logits, alpha, w, w_c, w_f = self.prototypes(query_feat)
        reason_logits = self.reasoner(alpha, return_steps=False)
        
        weight = torch.sigmoid(self.combine_weight)
        logits = weight * proto_logits + (1 - weight) * reason_logits
        return logits


# ============================================
# TRAINING & EVALUATION (FULL CONFIG)
# ============================================
def get_alignment_weight(epoch, n_epochs):
    """Progressive alignment weight"""
    if epoch <= 2:
        return 0.5 + (epoch / 2) * 1.5
    else:
        return 2.0 + ((epoch - 2) / (n_epochs - 2)) * 1.0


def train_epoch(model, train_dataset, n_episodes, n_way, k_shot, n_query,
                optimizer, device, epoch, n_epochs, use_text_alignment=False):
    """Full training like original code"""
    model.train()
    sampler = FewShotSampler(train_dataset, n_way, k_shot, n_query)

    total_loss = total_acc = total_align = 0
    pbar = tqdm(range(n_episodes), desc=f'Epoch {epoch}', leave=False)

    align_weight = get_alignment_weight(epoch, n_epochs)

    for _ in pbar:
        support_x, support_y, query_x, query_y, selected_classes = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x, zero_shot=False)

        loss_ce = F.cross_entropy(logits, query_y)
        loss_div = model.prototypes.diversity_loss()

        loss_align = torch.tensor(0.0, device=device)
        
        if use_text_alignment and CLIP_AVAILABLE:
            support_feat = model.feature_extractor(support_x)
            class_names = train_dataset.get_class_names(selected_classes)
            text_descs = model.generate_rich_text_descriptions(class_names)
            
            # Compute alignment loss
            model.prototypes.compute_prototypes(support_feat, support_y)
            P_visual = torch.cat([model.prototypes.P_coarse, model.prototypes.P_fine], dim=-1)
            clip_embeddings = model.clip_encoder.encode_text(text_descs)
            P_text = model.text_refiner(clip_embeddings)
            loss_align = F.mse_loss(P_visual, P_text)

        loss = loss_ce + 0.1 * loss_div + align_weight * loss_align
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
        })

    return {
        'loss': total_loss / n_episodes,
        'acc': total_acc / n_episodes,
        'align_loss': total_align / n_episodes,
    }


def evaluate(model, test_dataset, n_episodes, n_way, k_shot, n_query, device):
    """Full evaluation"""
    model.eval()
    sampler = FewShotSampler(test_dataset, n_way, k_shot, n_query)
    total_acc = 0

    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc='Evaluating', leave=False):
            support_x, support_y, query_x, query_y, _ = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)

            logits = model(support_x, support_y, query_x, zero_shot=False)
            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()

    return {'acc': total_acc / n_episodes}


def train_backbone_full(backbone_name, train_dataset, test_dataset, config, device):
    """Full training pipeline for one backbone"""
    print(f"\n{'='*70}")
    print(f"Training: {backbone_name}")
    print(f"{'='*70}")
    
    # Create model
    model = TextAwareHPRN(
        backbone_name=backbone_name,
        n_way=config['n_way'],
        k_max=config['k_max'],
        device=device
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    feat_dim = model.feature_extractor.feat_dim
    
    print(f"Feature dim: {feat_dim}D")
    print(f"Parameters: {n_params:,}")
    
    # Optimizer
    optimizer = optim.Adam([
        {'params': model.feature_extractor.parameters(), 'lr': config['lr_backbone']},
        {'params': model.prototypes.parameters(), 'lr': config['lr_main']},
        {'params': model.reasoner.parameters(), 'lr': config['lr_main']},
        {'params': model.text_refiner.parameters(), 'lr': config['lr_main']},
        {'params': [model.combine_weight], 'lr': config['lr_main']}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    
    best_val_acc = 0.0
    history = []
    
    # Training loop
    for epoch in range(1, config['n_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['n_epochs']}")
        
        train_metrics = train_epoch(
            model, train_dataset,
            config['n_train_episodes'], config['n_way'],
            config['k_shot'], config['n_query'],
            optimizer, device, epoch, config['n_epochs'],
            use_text_alignment=config['use_text_alignment']
        )
        
        val_metrics = evaluate(
            model, test_dataset,
            config['n_test_episodes'] // 3,
            config['n_way'], config['k_shot'], config['n_query'],
            device
        )
        
        scheduler.step()
        
        print(f"  Train: {train_metrics['acc']*100:.2f}% | Val: {val_metrics['acc']*100:.2f}%")
        
        history.append({
            'epoch': epoch,
            'train_acc': train_metrics['acc'],
            'val_acc': val_metrics['acc'],
            'loss': train_metrics['loss']
        })
        
        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            torch.save(model.state_dict(), f'models/{backbone_name}_best.pth')
            print(f"  💾 Saved best: {best_val_acc*100:.2f}%")
    
    # Final evaluation
    print(f"\nFinal evaluation...")
    final_metrics = evaluate(
        model, test_dataset,
        config['n_test_episodes'],
        config['n_way'], config['k_shot'], config['n_query'],
        device
    )
    
    print(f"✅ Final accuracy: {final_metrics['acc']*100:.2f}%")
    
    return {
        'backbone': backbone_name,
        'feat_dim': feat_dim,
        'n_params': n_params,
        'best_val_acc': best_val_acc * 100,
        'final_test_acc': final_metrics['acc'] * 100,
        'history': history,
        'status': 'success'
    }


# ============================================
# MAIN COMPARISON WITH FULL TRAINING
# ============================================
def main():
    print("\n" + "="*70)
    print("MULTI-BACKBONE HPRN COMPARISON - FULL TRAINING")
    print("Testing 20 different CNN architectures")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Full config like original code
    config = {
        'n_way': 5,
        'k_shot': 1,
        'n_query': 15,
        'n_train_episodes': 600,
        'n_test_episodes': 300,
        'n_epochs': 6,
        'lr_backbone': 1e-4,
        'lr_main': 1e-3,
        'k_max': 5,
        'use_text_alignment': CLIP_AVAILABLE
    }
    
    print("Configuration:")
    for key, val in config.items():
        print(f"  {key}: {val}")
    
    # Pre-download all model weights
    ensure_model_weights()
    
    # Data
    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                             std=[0.2675, 0.2565, 0.2761])
    ])
    
    print("\n🔄 Loading CIFAR-FS...")
    train_dataset = CIFARFSDataset(split='train', transform=transform)
    test_dataset = CIFARFSDataset(split='test', transform=transform)
    
    # Results storage
    results = []
    
    print(f"\n{'='*70}")
    print(f"Starting full training for {len(BACKBONE_CONFIGS)} backbones...")
    print(f"{'='*70}\n")
    
    start_time_all = time.time()
    
    for i, backbone_name in enumerate(BACKBONE_CONFIGS.keys(), 1):
        print(f"\n🔹 [{i}/{len(BACKBONE_CONFIGS)}] {backbone_name}")
        print("-" * 70)
        
        try:
            start_time = time.time()
            
            result = train_backbone_full(
                backbone_name, train_dataset, test_dataset, config, device
            )
            
            elapsed = time.time() - start_time
            result['time_minutes'] = elapsed / 60
            
            print(f"\n⏱️  Time: {elapsed/60:.1f} minutes")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            
            result = {
                'backbone': backbone_name,
                'feat_dim': 0,
                'n_params': 0,
                'best_val_acc': 0,
                'final_test_acc': 0,
                'time_minutes': 0,
                'status': f'error: {str(e)[:100]}'
            }
        
        results.append(result)
        
        # Save intermediate results
        with open('results_intermediate.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Free memory
        torch.cuda.empty_cache()
    
    total_time = time.time() - start_time_all
    total_time = time.time() - start_time_all
    
    # ============================================
    # GENERATE COMPREHENSIVE REPORT
    # ============================================
    print("\n" + "="*70)
    print("FINAL COMPARISON RESULTS")
    print("="*70)
    print(f"Total time: {total_time/3600:.2f} hours")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    df_success = df[df['status'] == 'success'].copy()
    
    if len(df_success) > 0:
        # Sort by final test accuracy
        df_success = df_success.sort_values('final_test_acc', ascending=False)
        
        print("\n📊 TOP 10 BACKBONES (by final test accuracy):")
        print("-" * 80)
        print(f"{'Rank':<5} {'Backbone':<20} {'Test%':<8} {'Val%':<8} {'Params':<12} {'Time(min)':<10}")
        print("-" * 80)
        
        for idx, (_, row) in enumerate(df_success.head(10).iterrows(), 1):
            print(f"{idx:<5} {row['backbone']:<20} "
                  f"{row['final_test_acc']:>6.2f}% "
                  f"{row['best_val_acc']:>6.2f}% "
                  f"{row['n_params']:>10,}  "
                  f"{row['time_minutes']:>8.1f}")
        
        # Statistics
        print("\n📈 OVERALL STATISTICS:")
        print(f"  Successfully trained: {len(df_success)}/{len(results)}")
        print(f"  Best accuracy:  {df_success['final_test_acc'].max():.2f}% ({df_success.iloc[0]['backbone']})")
        print(f"  Worst accuracy: {df_success['final_test_acc'].min():.2f}%")
        print(f"  Mean accuracy:  {df_success['final_test_acc'].mean():.2f}%")
        print(f"  Std accuracy:   {df_success['final_test_acc'].std():.2f}%")
        
        # Efficiency analysis
        df_success['acc_per_mparam'] = df_success['final_test_acc'] / (df_success['n_params'] / 1e6)
        best_efficient = df_success.nlargest(5, 'acc_per_mparam')
        
        print("\n⚡ MOST EFFICIENT (accuracy per million params):")
        print("-" * 70)
        for idx, (_, row) in enumerate(best_efficient.iterrows(), 1):
            print(f"{idx}. {row['backbone']:<20} | "
                  f"Score: {row['acc_per_mparam']:>6.2f} | "
                  f"Test: {row['final_test_acc']:>5.2f}% | "
                  f"Params: {row['n_params']/1e6:>5.1f}M")
        
        # Speed analysis
        fastest = df_success.nsmallest(5, 'time_minutes')
        print("\n🚀 FASTEST TRAINING:")
        print("-" * 70)
        for idx, (_, row) in enumerate(fastest.iterrows(), 1):
            print(f"{idx}. {row['backbone']:<20} | "
                  f"Time: {row['time_minutes']:>6.1f}min | "
                  f"Test: {row['final_test_acc']:>5.2f}%")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # CSV with full details
    csv_file = f'backbone_comparison_{timestamp}.csv'
    df.to_csv(csv_file, index=False)
    print(f"\n💾 Saved: {csv_file}")
    
    # JSON with history
    json_file = f'backbone_comparison_{timestamp}.json'
    with open(json_file, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'config': config,
            'total_time_hours': total_time / 3600,
            'results': results,
            'summary': {
                'total_tested': len(results),
                'successful': len(df_success),
                'failed': len(results) - len(df_success),
                'best_backbone': df_success.iloc[0]['backbone'] if len(df_success) > 0 else None,
                'best_accuracy': float(df_success['final_test_acc'].max()) if len(df_success) > 0 else 0,
                'mean_accuracy': float(df_success['final_test_acc'].mean()) if len(df_success) > 0 else 0,
            }
        }, f, indent=2)
    print(f"💾 Saved: {json_file}")
    
    # Create comprehensive plots
    if len(df_success) >= 3:
        fig = plt.figure(figsize=(16, 12))
        
        # Subplot 1: Final test accuracy
        plt.subplot(2, 3, 1)
        df_plot = df_success.head(15)
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(df_plot)))
        plt.barh(range(len(df_plot)), df_plot['final_test_acc'], color=colors, alpha=0.8)
        plt.yticks(range(len(df_plot)), df_plot['backbone'])
        plt.xlabel('Final Test Accuracy (%)')
        plt.title('Top 15 Backbones - Final Test Accuracy', fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Subplot 2: Val vs Test
        plt.subplot(2, 3, 2)
        plt.scatter(df_success['best_val_acc'], df_success['final_test_acc'],
                   s=100, alpha=0.6, c=df_success['n_params'], cmap='plasma')
        plt.plot([30, 80], [30, 80], 'r--', alpha=0.3, label='Perfect correlation')
        plt.xlabel('Best Validation Accuracy (%)')
        plt.ylabel('Final Test Accuracy (%)')
        plt.title('Validation vs Test Performance', fontweight='bold')
        plt.colorbar(label='Parameters')
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Subplot 3: Parameters vs Accuracy
        plt.subplot(2, 3, 3)
        plt.scatter(df_success['n_params'] / 1e6, df_success['final_test_acc'],
                   s=100, alpha=0.6, c=df_success['final_test_acc'], cmap='RdYlGn')
        for _, row in df_success.head(5).iterrows():
            plt.annotate(row['backbone'], 
                        (row['n_params']/1e6, row['final_test_acc']),
                        fontsize=8, alpha=0.7)
        plt.xlabel('Parameters (millions)')
        plt.ylabel('Final Test Accuracy (%)')
        plt.title('Model Size vs Performance', fontweight='bold')
        plt.colorbar(label='Test Acc %')
        plt.grid(alpha=0.3)
        
        # Subplot 4: Training time
        plt.subplot(2, 3, 4)
        df_plot = df_success.nsmallest(12, 'time_minutes')
        colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(df_plot)))
        plt.barh(range(len(df_plot)), df_plot['time_minutes'], color=colors, alpha=0.8)
        plt.yticks(range(len(df_plot)), df_plot['backbone'])
        plt.xlabel('Training Time (minutes)')
        plt.title('Fastest Training Times', fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Subplot 5: Efficiency score
        plt.subplot(2, 3, 5)
        df_plot = df_success.nlargest(12, 'acc_per_mparam')
        colors = plt.cm.summer(np.linspace(0.3, 0.9, len(df_plot)))
        plt.barh(range(len(df_plot)), df_plot['acc_per_mparam'], color=colors, alpha=0.8)
        plt.yticks(range(len(df_plot)), df_plot['backbone'])
        plt.xlabel('Accuracy per Million Parameters')
        plt.title('Most Efficient Architectures', fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Subplot 6: Summary comparison
        plt.subplot(2, 3, 6)
        top5 = df_success.head(5)
        x = np.arange(len(top5))
        width = 0.35
        
        plt.bar(x - width/2, top5['final_test_acc'], width, 
                label='Test Acc', alpha=0.8, color='steelblue')
        plt.bar(x + width/2, top5['best_val_acc'], width,
                label='Val Acc', alpha=0.8, color='coral')
        
        plt.xlabel('Backbone')
        plt.ylabel('Accuracy (%)')
        plt.title('Top 5 Backbones - Test vs Val', fontweight='bold')
        plt.xticks(x, top5['backbone'], rotation=45, ha='right')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plot_file = f'backbone_comparison_{timestamp}.png'
        plt.savefig(plot_file, dpi=200, bbox_inches='tight')
        print(f"📊 Saved comprehensive plot: {plot_file}")
        plt.close()
        
        # Learning curves for top 3
        if 'history' in df_success.iloc[0] and df_success.iloc[0]['history']:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            for idx, (_, row) in enumerate(df_success.head(3).iterrows()):
                if 'history' in row and row['history']:
                    history = row['history']
                    epochs = [h['epoch'] for h in history]
                    train_accs = [h['train_acc']*100 for h in history]
                    val_accs = [h['val_acc']*100 for h in history]
                    
                    axes[idx].plot(epochs, train_accs, 'o-', label='Train', linewidth=2)
                    axes[idx].plot(epochs, val_accs, 's-', label='Val', linewidth=2)
                    axes[idx].set_xlabel('Epoch')
                    axes[idx].set_ylabel('Accuracy (%)')
                    axes[idx].set_title(f"{row['backbone']}\nFinal: {row['final_test_acc']:.2f}%", 
                                       fontweight='bold')
                    axes[idx].legend()
                    axes[idx].grid(alpha=0.3)
            
            plt.tight_layout()
            curve_file = f'learning_curves_{timestamp}.png'
            plt.savefig(curve_file, dpi=150, bbox_inches='tight')
            print(f"📈 Saved learning curves: {curve_file}")
            plt.close()
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE!")
    print("="*70)
    print("\n📁 Files generated:")
    print(f"  ├── {csv_file}")
    print(f"  ├── {json_file}")
    if len(df_success) >= 3:
        print(f"  ├── {plot_file}")
        if 'history' in df_success.iloc[0]:
            print(f"  ├── {curve_file}")
    print(f"  └── models/*_best.pth ({len([r for r in results if r['status'] == 'success'])} models)")
    
    # Final recommendations
    print("\n💡 FINAL RECOMMENDATIONS:")
    if len(df_success) > 0:
        best = df_success.iloc[0]
        print(f"\n  🏆 Best Overall: {best['backbone']}")
        print(f"     → Final test: {best['final_test_acc']:.2f}%")
        print(f"     → Best val: {best['best_val_acc']:.2f}%")
        print(f"     → Parameters: {best['n_params']:,}")
        print(f"     → Training time: {best['time_minutes']:.1f} minutes")
        
        efficient = df_success.nlargest(1, 'acc_per_mparam').iloc[0]
        print(f"\n  ⚡ Most Efficient: {efficient['backbone']}")
        print(f"     → Acc/M params: {efficient['acc_per_mparam']:.2f}")
        print(f"     → Test accuracy: {efficient['final_test_acc']:.2f}%")
        print(f"     → Parameters: {efficient['n_params']:,}")
        print(f"     → Ideal for deployment with limited resources")
        
        fastest = df_success.nsmallest(1, 'time_minutes').iloc[0]
        print(f"\n  🚀 Fastest Training: {fastest['backbone']}")
        print(f"     → Time: {fastest['time_minutes']:.1f} minutes")
        print(f"     → Test accuracy: {fastest['final_test_acc']:.2f}%")
        print(f"     → Best for rapid prototyping")
        
        # Best trade-off
        df_success['score'] = (df_success['final_test_acc'] / df_success['final_test_acc'].max() * 0.5 +
                              (1 - df_success['time_minutes'] / df_success['time_minutes'].max()) * 0.3 +
                              df_success['acc_per_mparam'] / df_success['acc_per_mparam'].max() * 0.2)
        balanced = df_success.nlargest(1, 'score').iloc[0]
        print(f"\n  ⚖️  Best Trade-off: {balanced['backbone']}")
        print(f"     → Balanced score: {balanced['score']:.3f}")
        print(f"     → Test: {balanced['final_test_acc']:.2f}%, Time: {balanced['time_minutes']:.1f}min")
        print(f"     → Recommended for general use")


if __name__ == '__main__':
    import os
    os.makedirs('models', exist_ok=True)
    main()