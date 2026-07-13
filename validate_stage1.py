"""独立验证脚本：复刻 train_two_stage.py 的 seed=42 80/20 划分，
加载 stage1_best.pth，在验证集（无增强）上做阈值扫描，输出真实 Val Dice/IoU/P/R。

这是只读评估，不训练、不改动任何已有文件。"""
import os
import numpy as np
import torch

from train_two_stage import (
    Stage1Dataset, BinaryMeter, Config, set_seed,
)
from torch.utils.data import DataLoader, random_split
from SimplifiedUNet3Plus import SimplifiedUNet3Plus
from device_config import get_device, get_num_workers


def main():
    cfg = Config()
    set_seed(42)
    device = get_device()

    # 复刻训练脚本的划分逻辑
    ds = Stage1Dataset(cfg.input_dir, cfg.visual_dir, augment=True, use_edge=cfg.use_edge)
    ds_na = Stage1Dataset(cfg.input_dir, cfg.visual_dir, augment=False, use_edge=cfg.use_edge)
    n = len(ds); tr = int(0.8 * n)
    g = torch.Generator().manual_seed(42)
    tr_s, va_s = random_split(ds, [tr, n - tr], generator=g)
    va_no = torch.utils.data.Subset(ds_na, va_s.indices)
    tr_no = torch.utils.data.Subset(ds_na, tr_s.indices)  # 训练子集，无增强
    va_ld = DataLoader(va_no, batch_size=cfg.batch_size, shuffle=False, num_workers=get_num_workers())
    tr_ld = DataLoader(tr_no, batch_size=cfg.batch_size, shuffle=False, num_workers=get_num_workers())
    print(f"Total {n}, train {tr}, val {n - tr}")

    in_ch = 2 if cfg.use_edge else 1
    model = SimplifiedUNet3Plus(in_channels=in_ch, n_classes=1,
                                base_channels=cfg.base_channels, output_width=True).to(device)
    ckpt = os.path.join(cfg.save_dir, "stage1_best.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded {ckpt}")

    # 收集验证集上所有概率图与 GT，做阈值扫描
    def collect(loader):
        ps, gs, blk = [], [], []
        with torch.no_grad():
            for im, ma, wi in loader:
                im_d = im.to(device)
                s, w = model(im_d)  # eval 模式返回 (seg, width)
                ps.append(torch.sigmoid(s.squeeze(1)).cpu())
                gs.append(ma)
                # im 第0通道是 gray/255，恢复黑像素掩码 gray<30 -> <30/255
                blk.append((im[:, 0] < (30.0 / 255.0)))
        return torch.cat(ps, 0), torch.cat(gs, 0).bool(), torch.cat(blk, 0)

    def sweep(probs, gts, title, black=None):
        print(f"\n=== 阈值扫描 ({title}) ===")
        print(f"{'thr':>5} {'Dice':>7} {'IoU':>7} {'Prec':>7} {'Rec':>7}")
        best = (0, 0.0)
        for th in np.arange(0.10, 0.91, 0.05):
            pred = probs > th
            if black is not None:
                pred = pred & black   # 裂纹100%是黑像素 -> 交集只删非黑假阳
            tp = (pred & gts).sum().item()
            fp = (pred & ~gts).sum().item()
            fn = (~pred & gts).sum().item()
            eps = 1e-6
            dice = 2 * tp / (2 * tp + fp + fn + eps)
            iou = tp / (tp + fp + fn + eps)
            prec = tp / (tp + fp + eps)
            rec = tp / (tp + fn + eps)
            mark = ""
            if dice > best[1]:
                best = (th, dice); mark = "  <--"
            print(f"{th:>5.2f} {dice:>7.4f} {iou:>7.4f} {prec:>7.4f} {rec:>7.4f}{mark}")
        print(f"最优: thr={best[0]:.2f}  Dice={best[1]:.4f}")
        return best

    tp_, tg_, tb_ = collect(tr_ld)
    sweep(tp_, tg_, "训练子集, 无增强")
    vp_, vg_, vb_ = collect(va_ld)
    sweep(vp_, vg_, "验证集, 无增强")
    sweep(vp_, vg_, "验证集 + 黑像素掩码(gray<30)", black=vb_)


if __name__ == "__main__":
    main()
