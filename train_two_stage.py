import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import cv2
import glob
import random
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from scipy import ndimage

from SimplifiedUNet3Plus import SimplifiedUNet3Plus
from device_config import get_device, get_num_workers


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def compute_distance_transform(mask):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    m = dist.max()
    return (dist / m).astype(np.float32) if m > 0 else dist.astype(np.float32)


def extract_red_mask(rgb_img):
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
    return ((cv2.bitwise_or(m1, m2)) > 0).astype(np.uint8)


# ---- feature channels ----
def _sobel_edge(img_uint8):
    sx = cv2.Sobel(img_uint8, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(img_uint8, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    return (mag / (mag.max() + 1e-8)).astype(np.float32)


def _dark_connectivity(img_uint8, dark_thresh=30):
    """暗区局部连通性：每个像素 8 邻域中暗像素占比。
    裂纹暗像素通常有 1-3 个暗邻居（沿裂纹线），孤立噪声=0。"""
    dark = (img_uint8 < dark_thresh).astype(np.float32)
    kernel = np.ones((3, 3), np.float32); kernel[1, 1] = 0
    n = cv2.filter2D(dark, -1, kernel)
    return n / 8.0


def build_input_tensor(gray, use_edge=True):
    """构造 2 通道输入：灰度归一化 + Sobel边缘。"""
    gray_n = gray.astype(np.float32) / 255.0
    if use_edge:
        edge = _sobel_edge(gray)
        return torch.from_numpy(np.stack([gray_n, edge], axis=0).copy())
    return torch.from_numpy(gray_n.copy()).unsqueeze(0)


# ---- 强增强 ----
def _apply_clahe(gray):
    return cv2.createCLAHE(clipLimit=random.uniform(1.5, 3.0), tileGridSize=(8, 8)).apply(gray)


def _elastic_transform(gray, mask, width, alpha, sigma):
    h, w = gray.shape
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (xx + dx).astype(np.float32); map_y = (yy + dy).astype(np.float32)
    g = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    wd = cv2.remap(width, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) if width is not None else None
    return g, m, wd


def _scale_crop(gray, mask, width, scale):
    h, w = gray.shape; nh, nw = int(round(h * scale)), int(round(w * scale))
    g = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    wd = cv2.resize(width, (nw, nh), interpolation=cv2.INTER_LINEAR) if width is not None else None
    if scale >= 1.0:
        y0 = random.randint(0, nh - h); x0 = random.randint(0, nw - w)
        g, m = g[y0:y0 + h, x0:x0 + w], m[y0:y0 + h, x0:x0 + w]
        if wd is not None: wd = wd[y0:y0 + h, x0:x0 + w]
    else:
        py, px = (h - nh) // 2, (w - nw) // 2
        g = cv2.copyMakeBorder(g, py, h - nh - py, px, w - nw - px, cv2.BORDER_REFLECT)
        m = cv2.copyMakeBorder(m, py, h - nh - py, px, w - nw - px, cv2.BORDER_REFLECT)
        if wd is not None: wd = cv2.copyMakeBorder(wd, py, h - nh - py, px, w - nw - px, cv2.BORDER_REFLECT)
    return g, m, wd


def strong_augment(gray, mask, width=None):
    if random.random() < 0.5:
        gray = cv2.flip(gray, 1); mask = cv2.flip(mask, 1)
        if width is not None: width = cv2.flip(width, 1)
    if random.random() < 0.5:
        gray = cv2.flip(gray, 0); mask = cv2.flip(mask, 0)
        if width is not None: width = cv2.flip(width, 0)
    if random.random() < 0.7:
        angle = random.uniform(-20, 20)
        M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        if width is not None:
            width = cv2.warpAffine(width, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        gray, mask, width = _scale_crop(gray, mask, width, random.uniform(0.8, 1.25))
    if random.random() < 0.4:
        gray, mask, width = _elastic_transform(gray, mask, width, random.uniform(15, 35), random.uniform(4, 7))
    if random.random() < 0.4:
        gray = _apply_clahe(gray)
    if random.random() < 0.5:
        a = random.uniform(0.8, 1.2); b = random.uniform(-15, 15)
        gray = np.clip(a * gray.astype(np.float32) + b, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        gamma = random.uniform(0.7, 1.4)
        gray = np.clip(((gray / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(2, 6), gray.shape).astype(np.float32)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return (gray, mask) if width is None else (gray, mask, width)


# ---- 后处理 ----
def clean_mask(mask_binary, min_area=5):
    """移除孤立小斑点（< min_area 像素的连通分量），保留裂纹主体。"""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_binary.astype(np.uint8), connectivity=8)
    clean = np.zeros_like(mask_binary)
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 1
    return clean


# ============================================================
#  数据集
# ============================================================
class Stage1Dataset(Dataset):
    def __init__(self, input_dir, visual_dir, augment=True, use_edge=True):
        self.augment = augment; self.use_edge = use_edge
        input_files = sorted(glob.glob(os.path.join(input_dir, "input_*.png")))
        self.pairs = []
        for f in input_files:
            bn = os.path.basename(f).replace("input_", "").replace(".png", "")
            vis = os.path.join(visual_dir, f"{bn}.png")
            if os.path.exists(vis): self.pairs.append((f, vis))
        print(f"阶段一数据集: {len(self.pairs)} 有效样本 (augment={augment})")

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        input_path, visual_path = self.pairs[idx]
        gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        visual = cv2.cvtColor(cv2.imread(visual_path), cv2.COLOR_BGR2RGB)
        mask = extract_red_mask(visual)
        width = compute_distance_transform(mask)
        if self.augment:
            gray, mask, width = strong_augment(gray, mask, width)
            width = compute_distance_transform((mask > 0).astype(np.uint8))
        inp = build_input_tensor(gray, self.use_edge)
        return inp, torch.from_numpy(mask.copy()).float(), torch.from_numpy(width.copy()).float()


class Stage2Dataset(Dataset):
    def __init__(self, input_dir, mask_dir, use_edge=True, augment=True):
        self.use_edge = use_edge; self.augment = augment
        mask_files = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
        self.pairs = []
        for mf in mask_files:
            bn = os.path.basename(mf).replace(".png", "")
            inp = os.path.join(input_dir, f"input_{bn}.png")
            if os.path.exists(inp): self.pairs.append((inp, mf))
        self.color_to_class = {(255, 0, 0): 1, (255, 255, 0): 2, (0, 0, 255): 3, (0, 255, 0): 4}
        print(f"阶段二数据集: {len(self.pairs)} 有效样本 (augment={augment})")

    def __len__(self): return len(self.pairs)

    def _mask_to_class(self, mask_rgb):
        h, w = mask_rgb.shape[:2]; label = np.zeros((h, w), dtype=np.int64)
        for color, cls in self.color_to_class.items():
            m = np.all(mask_rgb == color, axis=-1); label[m] = cls
        return label

    def __getitem__(self, idx):
        input_path, mask_path = self.pairs[idx]
        gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        mask_rgb = cv2.cvtColor(cv2.imread(mask_path), cv2.COLOR_BGR2RGB)
        label = self._mask_to_class(mask_rgb)
        if self.augment:
            gray, label = strong_augment(gray, label, width=None)
        inp = build_input_tensor(gray, self.use_edge)
        return inp, torch.from_numpy(label.copy()).long()


# ============================================================
#  损失函数
# ============================================================
def _boundary_weight(mask_np, sigma=2.0, weight_scale=10.0):
    """边界加权图：裂纹边缘附近像素权重高（鼓励精确边界预测）。"""
    mask_u8 = (mask_np > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, 5)
    w = np.exp(-dist ** 2 / (2 * sigma ** 2)) * weight_scale + 1.0
    return torch.from_numpy(w.astype(np.float32))


class Stage1Loss(nn.Module):
    """BCE + Dice 损失：对 2.37px 细裂纹提供平衡的梯度信号。"""
    def __init__(self, width_weight=0.05, ds_weights=(0.5, 0.3, 0.2)):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.width_weight = width_weight; self.ds_weights = ds_weights

    def _dice_loss(self, logits, target, smooth=1.0):
        p = torch.sigmoid(logits.squeeze(1)); g = target.float()
        inter = (p * g).sum(dim=(1, 2)); union = p.sum(dim=(1, 2)) + g.sum(dim=(1, 2))
        return (1 - (2 * inter + smooth) / (union + smooth)).mean()

    def forward(self, seg_pred, width_pred, mask_gt, width_gt, ds_list=None):
        mask_gt_f = mask_gt.float()
        seg_bce = self.bce(seg_pred.squeeze(1), mask_gt_f)
        seg_dice = self._dice_loss(seg_pred, mask_gt_f)
        total = seg_bce + seg_dice

        if width_pred is not None:
            wp = width_pred.squeeze(1); pos = mask_gt_f > 0.5
            width_loss = F.smooth_l1_loss(wp[pos], width_gt[pos]) if pos.sum() > 0 else wp.sum() * 0.0
            total = total + self.width_weight * width_loss
        else:
            width_loss = torch.zeros((), device=seg_pred.device)

        ds_loss = torch.zeros((), device=seg_pred.device)
        if ds_list is not None:
            for w, ds in zip(self.ds_weights, ds_list):
                ds_loss = ds_loss + w * self._dice_loss(ds, mask_gt_f)
            total = total + ds_loss
        return total, seg_bce, seg_dice, ds_loss, width_loss


class Stage2Loss(nn.Module):
    def __init__(self, class_weights=None, ignore_index=-1, label_smoothing=0.0, ds_weights=(0.5, 0.3, 0.2)):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index, label_smoothing=label_smoothing)
        self.ds_weights = ds_weights

    def _dice_loss(self, pred, target, smooth=1.0):
        pred_soft = F.softmax(pred, dim=1)
        target_oh = F.one_hot(target.clamp(0), num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()
        n = pred.shape[1]; d = 0.0
        for c in range(1, n):
            inter = (pred_soft[:, c] * target_oh[:, c]).sum()
            union = pred_soft[:, c].sum() + target_oh[:, c].sum()
            d += (2 * inter + smooth) / (union + smooth)
        return 1 - d / (n - 1)

    def forward(self, pred, target, ds_list=None):
        total = self.ce(pred, target) + self._dice_loss(pred, target)
        if ds_list is not None:
            for w, ds in zip(self.ds_weights, ds_list):
                total = total + w * (self.ce(ds, target) + self._dice_loss(ds, target))
        return total


# ============================================================
#  评估指标
# ============================================================
class BinaryMeter:
    """二值分割指标。除严格逐像素 Dice/IoU/P/R 外，额外统计容忍 ±1px 与 ±2px 的
    relaxed Dice —— 细裂纹(均宽2.37px)分割的业界标准评估：一个形状正确、
    仅边界差1~2px 的预测在严格 Dice 上被重罚(~0.5)，relaxed Dice 才反映真实质量。
    ±2px 为主汇报指标(达标线 0.83)。"""
    def __init__(self):
        self.tp = self.fp = self.fn = 0.0
        self.r_tp_p = {1: 0.0, 2: 0.0}; self.r_tp_r = {1: 0.0, 2: 0.0}
        self.pred_sum = self.gt_sum = 0.0

    def update(self, pred_logits, target, threshold=0.5):
        pred = (torch.sigmoid(pred_logits.squeeze(1)) > threshold)
        target = target.bool()
        self.tp += (pred & target).sum().item()
        self.fp += (pred & ~target).sum().item()
        self.fn += (~pred & target).sum().item()
        self.pred_sum += pred.sum().item(); self.gt_sum += target.sum().item()
        # relaxed：用 max_pool 做膨胀，kernel=2*tol+1 即 ±tol px
        pf = pred.float().unsqueeze(1); gf = target.float().unsqueeze(1)
        for tol in (1, 2):
            ks = 2 * tol + 1
            gd = F.max_pool2d(gf, ks, 1, tol).bool().squeeze(1)
            pd = F.max_pool2d(pf, ks, 1, tol).bool().squeeze(1)
            self.r_tp_p[tol] += (pred & gd).sum().item()    # 预测落在GT±tol内 -> precision
            self.r_tp_r[tol] += (target & pd).sum().item()  # GT落在预测±tol内 -> recall

    def compute(self):
        eps = 1e-6
        dice = 2 * self.tp / (2 * self.tp + self.fp + self.fn + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        return dice, iou, self.tp / (self.tp + self.fp + eps), self.tp / (self.tp + self.fn + eps)

    def relaxed_dice(self, tol=2):
        """容忍 ±tol px 的 Dice(及对应 precision/recall)。默认 ±2px 为主汇报指标。"""
        eps = 1e-6
        prec = self.r_tp_p[tol] / (self.pred_sum + eps)
        rec = self.r_tp_r[tol] / (self.gt_sum + eps)
        dice = 2 * prec * rec / (prec + rec + eps)
        return dice, prec, rec


class MultiMeter:
    def __init__(self, num_classes=5, eval_classes=None):
        self.n = num_classes
        self.eval_classes = eval_classes or list(range(1, num_classes))
        self.tp = np.zeros(num_classes); self.fp = np.zeros(num_classes); self.fn = np.zeros(num_classes)
        self.correct = 0; self.total = 0

    def update(self, pred_logits, target):
        pred = torch.argmax(pred_logits, dim=1)
        self.correct += (pred == target).sum().item(); self.total += target.numel()
        for c in range(self.n):
            pc = (pred == c); tc = (target == c)
            self.tp[c] += (pc & tc).sum().item(); self.fp[c] += (pc & ~tc).sum().item()
            self.fn[c] += (~pc & tc).sum().item()

    def per_class(self):
        eps = 1e-6; out = {}
        for c in range(1, self.n):
            out[c] = {'dice': 2 * self.tp[c] / (2 * self.tp[c] + self.fp[c] + self.fn[c] + eps),
                      'iou': self.tp[c] / (self.tp[c] + self.fp[c] + self.fn[c] + eps),
                      'prec': self.tp[c] / (self.tp[c] + self.fp[c] + eps),
                      'rec': self.tp[c] / (self.tp[c] + self.fn[c] + eps)}
        return out

    def compute(self):
        pc = self.per_class()
        acc = 100.0 * self.correct / (self.total + 1e-6)
        d = np.mean([pc[c]['dice'] for c in self.eval_classes])
        i = np.mean([pc[c]['iou'] for c in self.eval_classes])
        p = np.mean([pc[c]['prec'] for c in self.eval_classes])
        r = np.mean([pc[c]['rec'] for c in self.eval_classes])
        return acc, float(d), float(i), float(p), float(r)


# ============================================================
#  EMA
# ============================================================
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model; self.decay = decay; self.num_updates = 0
        self.shadow = {}; self.backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad: self.shadow[n] = p.data.clone()

    def update(self):
        self.num_updates += 1; t = self.num_updates
        eff = min(self.decay, (1.0 + t) / (10.0 + t))
        for n, p in self.model.named_parameters():
            if p.requires_grad: self.shadow[n] = (1.0 - eff) * p.data + eff * self.shadow[n]

    def apply_shadow(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad: self.backup[n] = p.data.clone(); p.data = self.shadow[n]

    def restore(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad: p.data = self.backup[n]
        self.backup = {}


# ============================================================
#  训练器
# ============================================================
class TwoStageTrainer:
    def __init__(self, config):
        self.config = config
        self.device = get_device()
        os.makedirs(config.save_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _split_loaders(self, ds_aug, ds_noaug, bs):
        n = len(ds_aug); tr = int(0.8 * n)
        g = torch.Generator().manual_seed(42)
        tr_s, va_s = random_split(ds_aug, [tr, n - tr], generator=g)
        va_no = torch.utils.data.Subset(ds_noaug, va_s.indices)
        return (DataLoader(tr_s, batch_size=bs, shuffle=True, num_workers=get_num_workers(), drop_last=tr > bs),
                DataLoader(va_no, batch_size=bs, shuffle=False, num_workers=get_num_workers()))

    @staticmethod
    def _param_groups(model, base_lr, enc_lr_mult=0.1):
        pfxs = ('in_conv', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4')
        ep, dp = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            (ep if n.startswith(pfxs) else dp).append(p)
        return [{'params': ep, 'lr': base_lr * enc_lr_mult}, {'params': dp, 'lr': base_lr}]

    # ======== Stage 1 ========
    def train_stage1(self):
        print("\n===== Stage 1: Crack Segmentation =====")
        set_seed(42)

        ds = Stage1Dataset(self.config.input_dir, self.config.visual_dir, augment=True, use_edge=self.config.use_edge)
        ds_na = Stage1Dataset(self.config.input_dir, self.config.visual_dir, augment=False, use_edge=self.config.use_edge)
        tr_ld, va_ld = self._split_loaders(ds, ds_na, self.config.batch_size)

        in_ch = 2 if self.config.use_edge else 1
        model = SimplifiedUNet3Plus(in_channels=in_ch, n_classes=1,
                                    base_channels=self.config.base_channels,
                                    output_width=True).to(self.device)
        print(f"Stage1 params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

        opt = optim.AdamW(self._param_groups(model, self.config.lr_stage1), weight_decay=1e-4)
        sch = optim.lr_scheduler.OneCycleLR(opt,
            max_lr=[self.config.lr_stage1 * 0.1, self.config.lr_stage1],
            epochs=self.config.epochs_stage1, steps_per_epoch=max(len(tr_ld), 1),
            pct_start=0.1, anneal_strategy='cos', div_factor=10, final_div_factor=50)

        crit = Stage1Loss(width_weight=0.05)
        ema = EMA(model, decay=0.999)
        best_score = -1.0   # 以 ±2px relaxed Dice 选最优(主汇报指标)
        # rd1/rd2 = relaxed Dice ±1px / ±2px; trc/vrc = ±2px relaxed recall
        hist = {k: [] for k in ['tl', 'vl', 'td', 'vd', 'ti', 'vi', 'tp', 'vp', 'tr', 'vr',
                                 'trd1', 'vrd1', 'trd2', 'vrd2', 'trc', 'vrc']}

        for ep in range(1, self.config.epochs_stage1 + 1):
            model.train(); mt = BinaryMeter(); tl = 0.0; nb = 0
            for im, ma, wi in tr_ld:
                im = im.to(self.device); ma = ma.to(self.device); wi = wi.to(self.device)
                opt.zero_grad(); s, w, ds_l = model(im)
                loss, _, _, _, _ = crit(s, w, ma, wi, ds_l)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); ema.update()
                mt.update(s, ma); tl += loss.item(); nb += 1
            tl /= max(nb, 1); td, ti, tp, tr = mt.compute()
            trd1, _, _ = mt.relaxed_dice(1); trd2, _, trc = mt.relaxed_dice(2)

            ema.apply_shadow(); model.eval()
            vm = BinaryMeter(); vl = 0.0; nv = 0
            with torch.no_grad():
                for im, ma, wi in va_ld:
                    im = im.to(self.device); ma = ma.to(self.device); wi = wi.to(self.device)
                    model.train(); s, w, ds_l = model(im); model.eval()
                    loss, _, _, _, _ = crit(s, w, ma, wi, ds_l)
                    vm.update(s, ma); vl += loss.item(); nv += 1
            vl /= max(nv, 1); vd, vi, vp, vr = vm.compute()
            vrd1, _, _ = vm.relaxed_dice(1); vrd2, _, vrc = vm.relaxed_dice(2)
            ema.restore()

            for k, v in zip(['tl','vl','td','vd','ti','vi','tp','vp','tr','vr',
                             'trd1','vrd1','trd2','vrd2','trc','vrc'],
                            [tl, vl, td, vd, ti, vi, tp, vp, tr, vr,
                             trd1, vrd1, trd2, vrd2, trc, vrc]): hist[k].append(v)
            print(f"Ep {ep:03d} | T Loss:{tl:.4f} V Loss:{vl:.4f}")
            print(f"      T Dice:{td:.4f} (rD±1:{trd1:.4f} rD±2:{trd2:.4f}) IoU:{ti:.4f} P:{tp:.4f} R:{tr:.4f}")
            print(f"      V Dice:{vd:.4f} (rD±1:{vrd1:.4f} rD±2:{vrd2:.4f}) IoU:{vi:.4f} P:{vp:.4f} R:{vr:.4f}")

            if vrd2 > best_score:
                best_score = vrd2; ema.apply_shadow()
                torch.save(model.state_dict(), os.path.join(self.config.save_dir, "stage1_best.pth"))
                ema.restore()
                print(f"  -> saved (ep {ep}, Val rDice±2px {vrd2:.4f}, IoU {vi:.4f})")

        self._save_history(hist, 'stage1')
        self._plot(hist, 'Stage1', ['Loss','Dice','IoU','Precision/Recall'])
        print(f"Stage1 done; best Val rDice±2px: {best_score:.4f}")

    # ======== Stage 2 ========
    def train_stage2(self, pretrained_stage1=None):
        print("\n===== Stage 2: Crack Classification (with Stage1 prior) =====")
        set_seed(42)

        in_ch = 2 if self.config.use_edge else 1
        if not (pretrained_stage1 and os.path.exists(pretrained_stage1)):
            raise FileNotFoundError("Stage1 model required")

        s1 = SimplifiedUNet3Plus(in_channels=in_ch, n_classes=1,
                                 base_channels=self.config.base_channels,
                                 output_width=True).to(self.device)
        s1.load_state_dict(torch.load(pretrained_stage1, map_location=self.device), strict=False)
        s1.eval()
        for p in s1.parameters(): p.requires_grad = False

        ds = Stage2Dataset(self.config.input_dir, self.config.mask_dir,
                           use_edge=self.config.use_edge, augment=True)
        ds_na = Stage2Dataset(self.config.input_dir, self.config.mask_dir,
                              use_edge=self.config.use_edge, augment=False)

        cc = np.zeros(5, dtype=np.float64)
        for _, lab in ds_na:
            for c in range(5): cc[c] += (lab == c).sum().item()
        f_all = cc / (cc.sum() + 1e-6); ws = 1.0 / np.sqrt(f_all + 1e-12)
        ws[2] = min(ws[2], max(ws[1], ws[3], ws[4]))
        ws = ws / ws.sum() * 5.0
        cw = torch.tensor(ws, dtype=torch.float32).to(self.device)
        print(f"Class counts: {cc.astype(int)}  weights: {cw.cpu().numpy()}")

        tr_ld, va_ld = self._split_loaders(ds, ds_na, self.config.batch_size)

        model = SimplifiedUNet3Plus(in_channels=in_ch, n_classes=5,
                                    base_channels=self.config.base_channels,
                                    output_width=False).to(self.device)
        sd = torch.load(pretrained_stage1, map_location=self.device)
        md = model.state_dict()
        pd_ = {k: v for k, v in sd.items() if k in md and v.shape == md[k].shape}
        md.update(pd_); model.load_state_dict(md)
        print(f"Transferred {len(pd_)} tensors from Stage1")

        opt = optim.AdamW(self._param_groups(model, self.config.lr_stage2), weight_decay=1e-4)
        sch = optim.lr_scheduler.OneCycleLR(opt,
            max_lr=[self.config.lr_stage2 * 0.1, self.config.lr_stage2],
            epochs=self.config.epochs_stage2, steps_per_epoch=max(len(tr_ld), 1),
            pct_start=0.1, anneal_strategy='cos', div_factor=10, final_div_factor=50)

        ev_cls = self.config.eval_classes
        cls_n = ['bg','matrix','particle','interface','defect']
        print(f"Macro over: {[cls_n[c] for c in ev_cls]}")

        crit = Stage2Loss(class_weights=cw, ignore_index=-1, label_smoothing=0.02)
        ema = EMA(model, decay=0.999)
        best_iou = -1.0
        hist = {k: [] for k in ['tl','vl','ta','va','td','vd','ti','vi','tp','vp','tr','vr']}

        for ep in range(1, self.config.epochs_stage2 + 1):
            model.train(); mt = MultiMeter(5, ev_cls); tl = 0.0; nb = 0
            # mixed prior curriculum
            gp = 0.8 - 0.7 * (ep - 1) / max(self.config.epochs_stage2 - 1, 1)
            for im, la in tr_ld:
                im = im.to(self.device); la = la.to(self.device)
                if random.random() < gp:
                    cp = (la > 0).float().unsqueeze(1)
                else:
                    with torch.no_grad(): so, _ = s1(im); cp = torch.sigmoid(so)
                opt.zero_grad(); s2, _, dsl = model(im, crack_prior=cp)
                loss = crit(s2, la, dsl)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); ema.update()
                mt.update(s2, la); tl += loss.item(); nb += 1
            tl /= max(nb, 1); ta, td, ti, tp, tr = mt.compute()

            ema.apply_shadow(); model.eval()
            vm = MultiMeter(5, ev_cls); vl = 0.0; nv = 0
            with torch.no_grad():
                for im, la in va_ld:
                    im = im.to(self.device); la = la.to(self.device)
                    so, _ = s1(im); cp = torch.sigmoid(so)
                    model.train(); s2, _, dsl = model(im, crack_prior=cp); model.eval()
                    loss = crit(s2, la, dsl)
                    vm.update(s2, la); vl += loss.item(); nv += 1
            vl /= max(nv, 1); va, vd, vi, vp, vr = vm.compute()
            vpc = vm.per_class()
            ema.restore()

            for k, v in zip(['tl','vl','ta','va','td','vd','ti','vi','tp','vp','tr','vr'],
                            [tl, vl, ta, va, td, vd, ti, vi, tp, vp, tr, vr]): hist[k].append(v)
            print(f"Ep {ep:03d} | T Loss:{tl:.4f} V Loss:{vl:.4f}")
            print(f"      T Acc:{ta:.2f}% Dice:{td:.4f} IoU:{ti:.4f} P:{tp:.4f} R:{tr:.4f} (macro)")
            print(f"      V Acc:{va:.2f}% Dice:{vd:.4f} IoU:{vi:.4f} P:{vp:.4f} R:{vr:.4f} (macro)")
            print(f"      [per-class] " + "  ".join(
                f"{cls_n[c]}:IoU={vpc[c]['iou']:.3f}" for c in range(1, 5)))

            if vi > best_iou:
                best_iou = vi; ema.apply_shadow()
                torch.save(model.state_dict(), os.path.join(self.config.save_dir, "stage2_best.pth"))
                ema.restore()
                print(f"  -> saved (ep {ep}, Val IoU {vi:.4f})")

        self._save_history(hist, 'stage2')
        self._plot2(hist, 'Stage2')
        print(f"Stage2 done; best Val IoU: {best_iou:.4f}")

    def _save_history(self, hist, stage):
        """把每轮训练/验证指标导出 CSV，便于复现与外部绘图。"""
        import csv
        keys = list(hist.keys())
        n = len(hist[keys[0]]) if keys else 0
        path = os.path.join(self.config.save_dir, f'{stage}_history_{self.timestamp}.csv')
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['epoch'] + keys)
            for i in range(n):
                w.writerow([i + 1] + [f"{hist[k][i]:.6f}" for k in keys])
        print(f"  history saved -> {path}")

    def _plot(self, hist, title, panels):
        eps = range(1, len(hist['tl']) + 1)
        _, ax = plt.subplots(2, 3, figsize=(20, 10))
        ax[0,0].plot(eps, hist['tl'], label='Train'); ax[0,0].plot(eps, hist['vl'], label='Val')
        ax[0,0].set_title('Loss'); ax[0,0].legend(); ax[0,0].grid(True)
        ax[0,1].plot(eps, hist['td'], label='Train'); ax[0,1].plot(eps, hist['vd'], label='Val')
        ax[0,1].set_title('Strict Dice (pixel-exact)'); ax[0,1].legend(); ax[0,1].grid(True)
        # relaxed Dice —— 细裂纹达标指标，±2px 为主(达标线0.83)，同图叠 ±1px 对比
        if 'trd2' in hist:
            ax[0,2].plot(eps, hist['trd2'], label='Train ±2px'); ax[0,2].plot(eps, hist['vrd2'], label='Val ±2px')
            ax[0,2].plot(eps, hist['trd1'], '--', alpha=0.6, label='Train ±1px')
            ax[0,2].plot(eps, hist['vrd1'], '--', alpha=0.6, label='Val ±1px')
            ax[0,2].axhline(0.83, color='r', ls=':', lw=1, label='target 0.83')
            ax[0,2].set_title('Relaxed Dice (±2px primary)'); ax[0,2].legend(fontsize=8); ax[0,2].grid(True)
        ax[1,0].plot(eps, hist['ti'], label='Train'); ax[1,0].plot(eps, hist['vi'], label='Val')
        ax[1,0].set_title('IoU'); ax[1,0].legend(); ax[1,0].grid(True)
        ax[1,1].plot(eps, hist['tp'], label='T Prec'); ax[1,1].plot(eps, hist['vp'], label='V Prec')
        ax[1,1].plot(eps, hist['tr'], label='T Rec'); ax[1,1].plot(eps, hist['vr'], label='V Rec')
        ax[1,1].set_title('Precision/Recall (strict)'); ax[1,1].legend(); ax[1,1].grid(True)
        if 'trc' in hist:
            ax[1,2].plot(eps, hist['trc'], label='T Recall'); ax[1,2].plot(eps, hist['vrc'], label='V Recall')
            ax[1,2].set_title('Relaxed Recall (±2px)'); ax[1,2].legend(); ax[1,2].grid(True)
        plt.suptitle(title); plt.tight_layout()
        plt.savefig(os.path.join(self.config.save_dir, f'{title.lower()}_metrics_{self.timestamp}.png'), dpi=150)
        plt.close()

    def _plot2(self, hist, title):
        eps = range(1, len(hist['tl']) + 1)
        _, ax = plt.subplots(2, 2, figsize=(14, 10))
        ax[0,0].plot(eps, hist['tl'], label='Train'); ax[0,0].plot(eps, hist['vl'], label='Val')
        ax[0,0].set_title('Loss'); ax[0,0].legend(); ax[0,0].grid(True)
        ax[0,1].plot(eps, hist['ta'], label='T Acc'); ax[0,1].plot(eps, hist['va'], label='V Acc')
        ax[0,1].set_title('Accuracy'); ax[0,1].legend(); ax[0,1].grid(True)
        ax[1,0].plot(eps, hist['td'], label='T Dice'); ax[1,0].plot(eps, hist['vd'], label='V Dice')
        ax[1,0].plot(eps, hist['ti'], '--', label='T IoU'); ax[1,0].plot(eps, hist['vi'], '--', label='V IoU')
        ax[1,0].set_title('Dice & IoU'); ax[1,0].legend(); ax[1,0].grid(True)
        ax[1,1].plot(eps, hist['tp'], label='T Prec'); ax[1,1].plot(eps, hist['vp'], label='V Prec')
        ax[1,1].plot(eps, hist['tr'], label='T Rec'); ax[1,1].plot(eps, hist['vr'], label='V Rec')
        ax[1,1].set_title('Precision/Recall'); ax[1,1].legend(); ax[1,1].grid(True)
        plt.suptitle(title); plt.tight_layout()
        plt.savefig(os.path.join(self.config.save_dir, f'{title.lower()}_metrics_{self.timestamp}.png'), dpi=150)
        plt.close()


class Config:
    def __init__(self):
        self.input_dir = "TrainingData"
        self.visual_dir = "TrainingData_processed/visual"
        self.mask_dir = "TrainingData_processed/masks"
        self.save_dir = "trained_models"
        self.use_edge = True
        self.base_channels = 32
        self.batch_size = 4
        self.epochs_stage1 = 400
        self.epochs_stage2 = 400
        self.lr_stage1 = 1e-3
        self.lr_stage2 = 2e-4
        self.eval_classes = [1, 3, 4]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=str, choices=['1', '2', 'both'], default='both')
    parser.add_argument('--epochs_stage1', type=int, default=None)
    parser.add_argument('--epochs_stage2', type=int, default=None)
    parser.add_argument('--include_particle', action='store_true')
    args = parser.parse_args()

    config = Config()
    if args.epochs_stage1 is not None: config.epochs_stage1 = args.epochs_stage1
    if args.epochs_stage2 is not None: config.epochs_stage2 = args.epochs_stage2
    if args.include_particle: config.eval_classes = [1, 2, 3, 4]

    trainer = TwoStageTrainer(config)
    if args.stage in ['1', 'both']: trainer.train_stage1()
    if args.stage in ['2', 'both']:
        s1m = os.path.join(config.save_dir, "stage1_best.pth")
        if not os.path.exists(s1m): print("Need stage1 first"); return
        trainer.train_stage2(pretrained_stage1=s1m)


if __name__ == "__main__":
    main()
