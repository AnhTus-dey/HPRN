"""
HPRN (Hierarchical Prototype Reasoning Network) - PHIÊN BẢN CIFAR-FS
=====================================================================
Các cải tiến chính:
1. Normalize features và prototypes đúng cách
2. Distance-based classification thay vì attention
3. Loss balancing hợp lý
4. Separate learning rates cho các module
5. CIFAR-FS dataset: tự động tải, không cần file ngoài
6. Gradient clipping và scheduler
7. Better visualization và logging
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
import torchvision.datasets as datasets
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import random
from collections import defaultdict
import json

# ============================================
# SETUP
# ============================================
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
# DATASET - CIFAR-FS (TỰ ĐỘNG TẢI)
# ============================================
class CIFARFSDataset(Dataset):
    """
    CIFAR-FS: Few-Shot split từ CIFAR-100
    - 64 classes train
    - 16 classes val
    - 20 classes test
    """
    def __init__(self, split='train', transform=None):
        self.transform = transform
        self.split = split

        # Tải CIFAR-100
        train = (split != 'test')
        self.cifar100 = datasets.CIFAR100(root='./data', train=train, download=True)

        # CIFAR-FS class split (chuẩn paper)
        self.class_splits = {
            'train': list(range(64)),           # 0-63
            'val':   list(range(64, 80)),       # 64-79
            'test':  list(range(80, 100))       # 80-99
        }

        self.classes = self.class_splits[split]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # Lọc dữ liệu theo split
        self.data = []
        self.targets = []
        for img, label in zip(self.cifar100.data, self.cifar100.targets):
            if label in self.classes:
                self.data.append(img)
                self.targets.append(self.class_to_idx[label])

        print(f"[INFO] CIFAR-FS {split}: {len(self.classes)} classes, {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        label = self.targets[idx]
        return img, label

    @property
    def num_classes(self):
        return len(self.classes)


class FewShotSampler:
    """Sample episodes từ dataset có label"""
    def __init__(self, dataset, n_way=5, k_shot=1, n_query=15):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query

        # Group indices by class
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

        return (torch.stack(support_x), torch.tensor(support_y),
                torch.stack(query_x), torch.tensor(query_y))


# ============================================
# MODEL - ĐÃ SỬA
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
        batch_size = alpha.size(0)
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
    def __init__(self, n_way=5, k_max=5):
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
# TRAINING - ĐÃ SỬA
# ============================================
def train_epoch(model, train_dataset, n_episodes, n_way, k_shot, n_query,
                optimizer, device, epoch):
    model.train()
    sampler = FewShotSampler(train_dataset, n_way, k_shot, n_query)

    total_loss = total_loss_ce = total_loss_div = total_loss_ortho = total_acc = 0
    pbar = tqdm(range(n_episodes), desc=f'Epoch {epoch}')

    for _ in pbar:
        support_x, support_y, query_x, query_y = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        optimizer.zero_grad()
        logits = model(support_x, support_y, query_x)

        loss_ce = F.cross_entropy(logits, query_y)
        loss_div = model.prototypes.diversity_loss()
        loss_ortho = model.prototypes.orthogonality_loss()
        loss = loss_ce + 0.1 * loss_div + 0.05 * loss_ortho

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        pred = logits.argmax(dim=1)
        acc = (pred == query_y).float().mean().item()

        total_loss += loss.item()
        total_loss_ce += loss_ce.item()
        total_loss_div += loss_div.item()
        total_loss_ortho += loss_ortho.item()
        total_acc += acc

        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{acc*100:.1f}%'})

    n = n_episodes
    return {
        'loss': total_loss / n, 'loss_ce': total_loss_ce / n,
        'loss_div': total_loss_div / n, 'loss_ortho': total_loss_ortho / n,
        'acc': total_acc / n
    }


def evaluate(model, test_dataset, n_episodes, n_way, k_shot, n_query, device):
    model.eval()
    sampler = FewShotSampler(test_dataset, n_way, k_shot, n_query)
    total_acc = total_steps = 0
    all_uncertainties = []

    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc='Evaluate'):
            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x, support_y = support_x.to(device), support_y.to(device)
            query_x, query_y = query_x.to(device), query_y.to(device)

            (logits, R_sym, h_chain, attn_w, uncert, w,
             proto_logits, reason_logits) = model(support_x, support_y, query_x, return_steps=True)

            pred = logits.argmax(dim=1)
            total_acc += (pred == query_y).float().mean().item()
            total_steps += len(h_chain)
            all_uncertainties.extend(uncert)

    return {
        'acc': total_acc / n_episodes,
        'avg_steps': total_steps / n_episodes,
        'avg_uncertainty': np.mean(all_uncertainties) if all_uncertainties else 0
    }


def visualize_reasoning(model, test_dataset, device, n_way=5, k_shot=1, n_query=5):
    model.eval()
    sampler = FewShotSampler(test_dataset, n_way, k_shot, n_query)
    support_x, support_y, query_x, query_y = sampler.sample_episode()
    support_x, support_y = support_x.to(device), support_y.to(device)
    query_x, query_y = query_x.to(device), query_y.to(device)

    with torch.no_grad():
        (logits, R_sym, h_chain, attn_w, uncert, w,
         proto_logits, reason_logits) = model(support_x, support_y, query_x, return_steps=True)

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Support set
    ax = fig.add_subplot(gs[0, :])
    grid = torch.cat([support_x.cpu()[i] for i in range(min(5, len(support_x)))], dim=2)
    grid = grid.permute(1, 2, 0).numpy()
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    ax.imshow(grid); ax.set_title('Support Set', fontweight='bold'); ax.axis('off')

    # Query
    ax = fig.add_subplot(gs[1, 0])
    grid = torch.cat([query_x.cpu()[i] for i in range(min(5, len(query_x)))], dim=2)
    grid = grid.permute(1, 2, 0).numpy()
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    ax.imshow(grid); ax.set_title('Query'); ax.axis('off')

    # Attention
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(w.cpu().numpy()[:5], cmap='viridis', aspect='auto')
    ax.set_title('Prototype Attention'); plt.colorbar(im, ax=ax)

    # Steps
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(attn_w.cpu().numpy()[:5], cmap='plasma', aspect='auto')
    ax.set_title('Step Attention'); plt.colorbar(im, ax=ax)

    # Uncertainty
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(uncert, 'o-', label='Uncertainty')
    ax.axhline(model.reasoner.epsilon, color='r', linestyle='--', label='Threshold')
    ax.set_title('Uncertainty'); ax.legend(); ax.grid(True, alpha=0.3)

    # Pred vs True
    ax = fig.add_subplot(gs[2, 1])
    pred = logits.argmax(dim=1).cpu().numpy()[:5]
    true = query_y.cpu().numpy()[:5]
    x = np.arange(5)
    ax.bar(x - 0.2, true, 0.4, label='True')
    ax.bar(x + 0.2, pred, 0.4, label='Pred')
    ax.set_title('Pred vs True'); ax.legend(); ax.set_xticks(x)

    # Probs
    ax = fig.add_subplot(gs[2, 2])
    x = np.arange(n_way)
    width = 0.25
    ax.bar(x - width, F.softmax(proto_logits, dim=-1)[0].cpu(), width, label='Proto')
    ax.bar(x, F.softmax(reason_logits, dim=-1)[0].cpu(), width, label='Reason')
    ax.bar(x + width, F.softmax(logits, dim=-1)[0].cpu(), width, label='Final')
    ax.set_title('Probs (Sample 1)'); ax.legend(); ax.set_xticks(x)

    plt.savefig('hprn_visualization.png', dpi=200, bbox_inches='tight')
    print("[Success] Đã lưu: 'hprn_visualization.png'")


# ============================================
# MAIN EXPERIMENT
# ============================================
def main():
    print("\n" + "="*70)
    print(" "*15 + "HPRN - CIFAR-FS (TỰ ĐỘNG TẢI)")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    config = {
        'n_way': 5,
        'k_shot_train': 1,
        'k_shot_test': 1,
        'n_query': 15,
        'n_train_episodes': 1000,
        'n_test_episodes': 600,
        'n_epochs': 5,
        'lr_backbone': 1e-4,
        'lr_main': 1e-3,
        'k_max': 5
    }

    transform = transforms.Compose([
        transforms.Resize(84),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                             std=[0.2675, 0.2565, 0.2761])
    ])

    print("\n[INFO] Đang tải CIFAR-FS...")
    train_dataset = CIFARFSDataset(split='train', transform=transform)
    test_dataset = CIFARFSDataset(split='test', transform=transform)

    model = HPRN(n_way=config['n_way'], k_max=config['k_max']).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Parameters: {n_params:,}")

    optimizer = optim.Adam([
        {'params': model.feature_extractor.parameters(), 'lr': config['lr_backbone']},
        {'params': model.prototypes.parameters(), 'lr': config['lr_main']},
        {'params': model.reasoner.parameters(), 'lr': config['lr_main']},
        {'params': [model.combine_weight], 'lr': config['lr_main']}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0

    print("\n" + "="*70)
    print(" "*25 + "BẮT ĐẦU TRAINING")
    print("="*70)

    for epoch in range(1, config['n_epochs'] + 1):
        train_metrics = train_epoch(model, train_dataset,
                                    config['n_train_episodes'], config['n_way'],
                                    config['k_shot_train'], config['n_query'],
                                    optimizer, device, epoch)

        val_metrics = evaluate(model, test_dataset,
                               config['n_test_episodes'] // 3,
                               config['n_way'], config['k_shot_test'],
                               config['n_query'], device)

        scheduler.step()

        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['acc'])
        history['val_acc'].append(val_metrics['acc'])

        print(f"\nEPOCH {epoch} | Train Acc: {train_metrics['acc']*100:.2f}% | Val Acc: {val_metrics['acc']*100:.2f}%")

        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            torch.save(model.state_dict(), 'hprn_best_model.pth')
            print(f" [Success] Saved best model: {best_val_acc*100:.2f}%")

    # Final test
    final_metrics = evaluate(model, test_dataset, config['n_test_episodes'],
                             config['n_way'], config['k_shot_test'], config['n_query'], device)

    print(f"\nFINAL TEST ACC: {final_metrics['acc']*100:.2f}%")
    print(f"Avg Steps: {final_metrics['avg_steps']:.2f}")
    print(f"Avg Uncertainty: {final_metrics['avg_uncertainty']:.4f}")

    # Visualize
    visualize_reasoning(model, test_dataset, device)

    # Save
    torch.save(model.state_dict(), 'hprn_final_model.pth')
    with open('hprn_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print("\n[Success] HOÀN THÀNH! Files:")
    print(" ├── hprn_best_model.pth")
    print(" ├── hprn_final_model.pth")
    print(" ├── hprn_config.json")
    print(" └── hprn_visualization.png")


if __name__ == '__main__':
    main()