"""Stage1 评估与可视化（无需重训，直接用已训练的 stage1_best.pth）。

产出：
1. 控制台：严格 Dice / relaxed Dice(±1px) / IoU / P / R + 阈值扫描
2. trained_models/stage1_eval_curves_*.png —— 阈值 vs 各指标曲线
3. trained_models/stage1_eval_overlays_*.png —— 预测 vs 真值叠加图(前若干验证样本)

复刻 train_two_stage.py 的 seed=42 80/20 划分，验证集无增强。"""
import os
from datetime import datetime
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train_two_stage import Stage1Dataset, Config, set_seed
from torch.utils.data import DataLoader, random_split
from SimplifiedUNet3Plus import SimplifiedUNet3Plus
from device_config import get_device


def relaxed_dice_np(pred, gt, tol=1):
    """容忍 ±tol px 的 Dice。"""
    k = np.ones((3, 3), np.uint8)
    pred = pred.astype(np.uint8); gt = gt.astype(np.uint8)
    if tol <= 0:
        gd, pd = gt, pred
    else:
        gd = cv2.dilate(gt, k, iterations=tol)
        pd = cv2.dilate(pred, k, iterations=tol)
    eps = 1e-6
    prec = (pred & gd).sum() / (pred.sum() + eps)
    rec = (gt & pd).sum() / (gt.sum() + eps)
    return 2 * prec * rec / (prec + rec + eps)


def main():
    cfg = Config(); set_seed(42)
    device = get_device()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    ds = Stage1Dataset(cfg.input_dir, cfg.visual_dir, augment=True, use_edge=cfg.use_edge)
    ds_na = Stage1Dataset(cfg.input_dir, cfg.visual_dir, augment=False, use_edge=cfg.use_edge)
    n = len(ds); tr = int(0.8 * n)
    g = torch.Generator().manual_seed(42)
    tr_s, va_s = random_split(ds, [tr, n - tr], generator=g)
    va_no = torch.utils.data.Subset(ds_na, va_s.indices)
    va_ld = DataLoader(va_no, batch_size=1, shuffle=False)
    print(f"Total {n}, val {n - tr}")

    in_ch = 2 if cfg.use_edge else 1
    model = SimplifiedUNet3Plus(in_channels=in_ch, n_classes=1,
                                base_channels=cfg.base_channels, output_width=True).to(device)
    ckpt = os.path.join(cfg.save_dir, "stage1_best.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded {ckpt}\n")

    # 收集预测概率与 GT、灰度
    probs, gts, grays = [], [], []
    with torch.no_grad():
        for im, ma, wi in va_ld:
            s, _ = model(im.to(device))
            probs.append(torch.sigmoid(s.squeeze()).cpu().numpy())
            gts.append(ma.squeeze().numpy())
            grays.append(im[0, 0].numpy())   # 第0通道=gray/255

    # ---- 阈值扫描：严格 Dice / relaxed Dice(±1px,±2px) / IoU / P / R ----
    ths = np.arange(0.10, 0.91, 0.05)
    curves = {k: [] for k in ['dice', 'rdice1', 'rdice2', 'iou', 'prec', 'rec']}
    print(f"{'thr':>5} {'Dice':>7} {'rD±1':>7} {'rD±2':>7} {'IoU':>7} {'Prec':>7} {'Rec':>7}")
    best = {'dice': (0, 0), 'rdice1': (0, 0), 'rdice2': (0, 0)}
    for th in ths:
        tp = fp = fn = 0; rds1 = []; rds2 = []
        for p, gt in zip(probs, gts):
            pm = (p > th).astype(np.uint8); gm = gt.astype(np.uint8)
            tp += int((pm & gm).sum()); fp += int((pm & (1 - gm)).sum()); fn += int(((1 - pm) & gm).sum())
            rds1.append(relaxed_dice_np(pm, gm, 1))
            rds2.append(relaxed_dice_np(pm, gm, 2))
        eps = 1e-6
        dice = 2 * tp / (2 * tp + fp + fn + eps); iou = tp / (tp + fp + fn + eps)
        prec = tp / (tp + fp + eps); rec = tp / (tp + fn + eps)
        rdice1 = float(np.mean(rds1)); rdice2 = float(np.mean(rds2))
        for k, v in zip(['dice', 'rdice1', 'rdice2', 'iou', 'prec', 'rec'],
                        [dice, rdice1, rdice2, iou, prec, rec]):
            curves[k].append(v)
        if dice > best['dice'][1]: best['dice'] = (th, dice)
        if rdice1 > best['rdice1'][1]: best['rdice1'] = (th, rdice1)
        if rdice2 > best['rdice2'][1]: best['rdice2'] = (th, rdice2)
        print(f"{th:>5.2f} {dice:>7.4f} {rdice1:>7.4f} {rdice2:>7.4f} {iou:>7.4f} {prec:>7.4f} {rec:>7.4f}")
    print(f"\n严格 Dice 最优:        thr={best['dice'][0]:.2f} -> {best['dice'][1]:.4f}")
    print(f"relaxed Dice ±1px 最优: thr={best['rdice1'][0]:.2f} -> {best['rdice1'][1]:.4f}")
    print(f"relaxed Dice ±2px 最优: thr={best['rdice2'][0]:.2f} -> {best['rdice2'][1]:.4f}  "
          f"{'[达标 ≥0.83]' if best['rdice2'][1] >= 0.83 else '[未达标]'}")

    # ---- 曲线图 ----
    plt.figure(figsize=(9, 6))
    for k, lab in [('dice', 'Strict Dice'), ('rdice1', 'Relaxed Dice ±1px'),
                   ('rdice2', 'Relaxed Dice ±2px'),
                   ('iou', 'IoU'), ('prec', 'Precision'), ('rec', 'Recall')]:
        plt.plot(ths, curves[k], marker='o', ms=3, label=lab)
    plt.axhline(0.83, color='r', ls=':', lw=1, label='target 0.83')
    plt.xlabel('threshold'); plt.ylabel('score'); plt.grid(True); plt.legend()
    plt.title('Stage1 validation metrics vs threshold')
    p1 = os.path.join(cfg.save_dir, f'stage1_eval_curves_{ts}.png')
    plt.tight_layout(); plt.savefig(p1, dpi=150); plt.close()
    print(f"\n曲线图 -> {p1}")

    # ---- 叠加可视化(前6个验证样本, thr=±2px relaxed 最优) ----
    th = best['rdice2'][0]
    nshow = min(6, len(probs))
    fig, ax = plt.subplots(nshow, 3, figsize=(9, 3 * nshow))
    if nshow == 1: ax = ax[None, :]
    for i in range(nshow):
        gray = grays[i]; gt = gts[i].astype(np.uint8); pm = (probs[i] > th).astype(np.uint8)
        ax[i, 0].imshow(gray, cmap='gray'); ax[i, 0].set_title('input' if i == 0 else ''); ax[i, 0].axis('off')
        ax[i, 1].imshow(gt, cmap='hot'); ax[i, 1].set_title('GT' if i == 0 else ''); ax[i, 1].axis('off')
        # 叠加：TP绿 FP红 FN蓝
        ov = np.stack([gray] * 3, -1); ov = (ov - ov.min()) / (np.ptp(ov) + 1e-6)
        tp = (pm & gt) > 0; fp = (pm & (1 - gt)) > 0; fn = ((1 - pm) & gt) > 0
        ov[tp] = [0, 1, 0]; ov[fp] = [1, 0, 0]; ov[fn] = [0, 0, 1]
        ax[i, 2].imshow(ov); ax[i, 2].set_title('TP=g FP=r FN=b' if i == 0 else ''); ax[i, 2].axis('off')
    p2 = os.path.join(cfg.save_dir, f'stage1_eval_overlays_{ts}.png')
    plt.tight_layout(); plt.savefig(p2, dpi=150); plt.close()
    print(f"叠加图 -> {p2}")


if __name__ == "__main__":
    main()
