import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34


def _gn(num_channels, max_groups=8):
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=num_channels)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              padding=padding, dilation=dilation, bias=False)
        self.norm = _gn(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ChannelSpatialSEBlock(nn.Module):
    def __init__(self, in_ch, reduction=4):
        super().__init__()
        mid = max(in_ch // reduction, 4)
        self.channel_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch), nn.Sigmoid())
        self.spatial_se = nn.Sequential(
            nn.Conv2d(in_ch, 1, kernel_size=1, bias=True), nn.Sigmoid())

    def forward(self, x):
        return x * self.channel_se(x).unsqueeze(-1).unsqueeze(-1) + x * self.spatial_se(x)


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b0 = ConvBNReLU(in_ch, out_ch, kernel_size=1)
        self.b1 = ConvBNReLU(in_ch, out_ch, dilation=2)
        self.b2 = ConvBNReLU(in_ch, out_ch, dilation=4)
        self.b3 = ConvBNReLU(in_ch, out_ch, dilation=6)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.ReLU(inplace=True))
        self.project = ConvBNReLU(out_ch * 5, out_ch, kernel_size=1)

    def forward(self, x):
        s = x.shape[2:]
        f = [self.b0(x), self.b1(x), self.b2(x), self.b3(x),
             F.interpolate(self.pool(x), size=s, mode='bilinear', align_corners=False)]
        return self.project(torch.cat(f, dim=1))


class SpatialContextAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.c_ctx = nn.Conv2d(in_channels, mid, 1)
        self.c_pri = nn.Conv2d(1, mid, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 2, in_channels, 1), nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1), nn.Sigmoid())

    def forward(self, feature, crack_prior):
        if crack_prior.shape[2:] != feature.shape[2:]:
            crack_prior = F.interpolate(crack_prior, size=feature.shape[2:],
                                        mode='bilinear', align_corners=False)
        ctx = self.c_ctx(feature)
        pri = self.c_pri(crack_prior)
        att = self.fuse(torch.cat([ctx, pri], dim=1))
        return feature * att + feature


def _resize_to(x, size):
    if x.shape[2:] == size: return x
    if x.shape[2] >= size[0]: return F.adaptive_max_pool2d(x, output_size=size)
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class FullScaleDecoder(nn.Module):
    def __init__(self, source_channels, cat_channels):
        super().__init__()
        self.branches = nn.ModuleList([ConvBNReLU(c, cat_channels) for c in source_channels])
        up_channels = cat_channels * len(source_channels)
        self.fuse = nn.Sequential(ConvBNReLU(up_channels, up_channels),
                                  ConvBNReLU(up_channels, up_channels))
        self.attn = ChannelSpatialSEBlock(up_channels)
        self.out_channels = up_channels

    def forward(self, sources, target_size):
        feats = [b(_resize_to(s, target_size)) for b, s in zip(self.branches, sources)]
        return self.attn(self.fuse(torch.cat(feats, dim=1)))


_RESNET34_CKPT = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet34-b627a593.pth")


class SimplifiedUNet3Plus(nn.Module):
    """预训练 ResNet34 编码器 + UNet3+ 全尺度跳连解码器。

    关键设计（针对 ~2.4px 细裂纹）：
    - stem stride=1 保持全分辨率，细裂纹不在编码器中消失
    - 编码尺度 /1, /2, /4, /8, /16，dec1 在 /1（全分辨率）输出
    - scSE 注意力 + ASPP 瓶颈 + 阶段二裂纹先验注意力
    - 默认 3 通道输入：灰度 + Sobel 边缘 + 暗区局部连通性
    """
    def __init__(self, in_channels=2, n_classes=1, base_channels=32,
                 output_width=False, cat_channels=None, pretrained=True):
        super().__init__()
        self.n_classes = n_classes
        self.output_width = output_width

        # --- 编码器 (ResNet34) ---
        backbone = resnet34(weights=None)
        if pretrained and os.path.exists(_RESNET34_CKPT):
            try:
                backbone.load_state_dict(torch.load(_RESNET34_CKPT, map_location='cpu'))
            except Exception as e:
                print(f"[UNet3+] pretrained load fail({e}), using random init")

        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=1, padding=3, bias=False)
        with torch.no_grad():
            w = old_conv.weight
            mean_w = w.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(mean_w.repeat(1, in_channels, 1, 1))
        self.in_conv = new_conv
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool   # -> /2
        self.layer1 = backbone.layer1     # 64ch  /2
        self.layer2 = backbone.layer2     # 128ch /4
        self.layer3 = backbone.layer3     # 256ch /8
        self.layer4 = backbone.layer4     # 512ch /16
        self.aspp = ASPP(512, 128)        # 128ch /16

        enc_ch = [64, 64, 128, 256, 128]
        cat = cat_channels if cat_channels is not None else 16
        up = cat * 5  # 80

        self.dec4 = FullScaleDecoder([enc_ch[0], enc_ch[1], enc_ch[2], enc_ch[3], enc_ch[4]], cat)  # /8
        self.dec3 = FullScaleDecoder([enc_ch[0], enc_ch[1], enc_ch[2], up,        enc_ch[4]], cat)  # /4
        self.dec2 = FullScaleDecoder([enc_ch[0], enc_ch[1], up,        up,        enc_ch[4]], cat)  # /2
        self.dec1 = FullScaleDecoder([enc_ch[0], up,        up,        up,        enc_ch[4]], cat)  # /1

        self.context_att = SpatialContextAttention(up) if n_classes == 5 else None

        self.final_conv = nn.Conv2d(up, n_classes, kernel_size=1)
        self.width_conv = nn.Conv2d(up, 1, kernel_size=1) if output_width else None
        self.ds2 = nn.Conv2d(up, n_classes, kernel_size=1)
        self.ds3 = nn.Conv2d(up, n_classes, kernel_size=1)
        self.ds4 = nn.Conv2d(up, n_classes, kernel_size=1)

        self._init_decoder()

    def _init_decoder(self):
        for mod in [self.aspp, self.dec1, self.dec2, self.dec3, self.dec4,
                    self.final_conv, self.ds2, self.ds3, self.ds4]:
            for m in mod.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                    if m.weight is not None: nn.init.ones_(m.weight)
                    if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x, crack_prior=None):
        in_size = x.shape[2:]

        e1 = self.relu(self.bn1(self.in_conv(x)))    # /1
        e2 = self.layer1(self.maxpool(e1))            # /2
        e3 = self.layer2(e2)                           # /4
        e4 = self.layer3(e3)                           # /8
        e5 = self.aspp(self.layer4(e4))                # /16

        d4 = self.dec4([e1, e2, e3, e4, e5], e4.shape[2:])  # /8
        d3 = self.dec3([e1, e2, e3, d4, e5], e3.shape[2:])  # /4
        d2 = self.dec2([e1, e2, d3, d4, e5], e2.shape[2:])  # /2
        d1 = self.dec1([e1, d2, d3, d4, e5], e1.shape[2:])  # /1

        if self.context_att is not None and crack_prior is not None:
            d1 = self.context_att(d1, crack_prior)

        seg_out = self.final_conv(d1)
        if seg_out.shape[2:] != in_size:
            seg_out = F.interpolate(seg_out, size=in_size, mode='bilinear', align_corners=False)
        width_out = self.width_conv(d1) if self.output_width else None
        if width_out is not None and width_out.shape[2:] != in_size:
            width_out = F.interpolate(width_out, size=in_size, mode='bilinear', align_corners=False)

        if self.training:
            ds2 = F.interpolate(self.ds2(d2), size=in_size, mode='bilinear', align_corners=False)
            ds3 = F.interpolate(self.ds3(d3), size=in_size, mode='bilinear', align_corners=False)
            ds4 = F.interpolate(self.ds4(d4), size=in_size, mode='bilinear', align_corners=False)
            return seg_out, width_out, [ds2, ds3, ds4]
        return seg_out, width_out


ContextAwareUNet3Plus = SimplifiedUNet3Plus
HighResolutionUNet3Plus = SimplifiedUNet3Plus
