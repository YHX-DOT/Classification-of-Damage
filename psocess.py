import cv2
import numpy as np
import os

def preprocess_pair(gray_path, label_path, black_threshold=30):
    """
    处理一对图像。
    假设标签背景为纯黑色(0,0,0)，裂纹区域为其他颜色。
    """
    gray = cv2.imread(gray_path, cv2.IMREAD_GRAYSCALE)
    label_bgr = cv2.imread(label_path, cv2.IMREAD_COLOR)
    if gray is None or label_bgr is None:
        raise ValueError(f"无法读取图像: {gray_path} 或 {label_path}")

    label_rgb = cv2.cvtColor(label_bgr, cv2.COLOR_BGR2RGB)

    # 尺寸对齐
    if gray.shape != label_rgb.shape[:2]:
        label_rgb = cv2.resize(label_rgb, (gray.shape[1], gray.shape[0]),
                               interpolation=cv2.INTER_NEAREST)

    # 1. 灰度图中黑色区域（灰度值 < black_threshold）
    black_mask = gray < black_threshold

    # 2. 标签图中非黑色区域（即不是纯黑(0,0,0)的区域）
    is_black_bg = np.all(label_rgb == [0, 0, 0], axis=-1)
    crack_mask = ~is_black_bg   # 裂纹区域

    # 3. 交集
    intersection = black_mask & crack_mask

    # 4. 可视化图：灰度背景 + 红色交集
    visual = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    visual[intersection] = [255, 0, 0]

    # 5. 训练标签图：背景纯黑，交集保留裂纹颜色
    label_out = np.zeros_like(label_rgb, dtype=np.uint8)
    label_out[intersection] = label_rgb[intersection]

    return visual, label_out


def batch_process(input_dir, output_dir, black_threshold=30, save_debug=False):
    if not os.path.isdir(input_dir):
        print(f"错误：输入目录不存在 -> {input_dir}")
        return

    all_files = os.listdir(input_dir)
    input_files = [f for f in all_files if f.startswith('input_') and f.lower().endswith('.png')]
    input_files.sort()
    print(f"找到 {len(input_files)} 个输入文件")

    if len(input_files) == 0:
        print("未找到以 'input_' 开头的 PNG 文件。")
        return

    visual_dir = os.path.join(output_dir, "visual")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(visual_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    if save_debug:
        debug_dir = os.path.join(output_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)

    success = 0
    for fname in input_files:
        base = os.path.splitext(fname)[0]
        number = base.replace("input_", "")
        label_fname = f"label_{number}.png"
        label_path = os.path.join(input_dir, label_fname)

        if not os.path.exists(label_path):
            print(f"警告：缺少标签文件 {label_fname}，跳过 {fname}")
            continue

        input_path = os.path.join(input_dir, fname)
        try:
            visual, label_out = preprocess_pair(input_path, label_path, black_threshold)
        except Exception as e:
            print(f"处理失败 {fname}: {e}")
            continue

        out_name = f"{number}.png"
        cv2.imwrite(os.path.join(visual_dir, out_name),
                    cv2.cvtColor(visual, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(masks_dir, out_name),
                    cv2.cvtColor(label_out, cv2.COLOR_RGB2BGR))

        if save_debug:
            gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
            label_rgb = cv2.cvtColor(cv2.imread(label_path), cv2.COLOR_BGR2RGB)
            if gray.shape != label_rgb.shape[:2]:
                label_rgb = cv2.resize(label_rgb, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            black_mask = gray < black_threshold
            is_black_bg = np.all(label_rgb == [0, 0, 0], axis=-1)
            crack_mask = ~is_black_bg
            intersection = black_mask & crack_mask
            cv2.imwrite(os.path.join(debug_dir, f"{number}_black_mask.png"), (black_mask*255).astype(np.uint8))
            cv2.imwrite(os.path.join(debug_dir, f"{number}_crack_mask.png"), (crack_mask*255).astype(np.uint8))
            cv2.imwrite(os.path.join(debug_dir, f"{number}_intersection.png"), (intersection*255).astype(np.uint8))

        success += 1

    print(f"处理完成！成功处理 {success} 对图像。")
    print(f"可视化图保存在: {visual_dir}")
    print(f"标签图保存在:   {masks_dir}")


if __name__ == "__main__":
    # 注意：当前 TrainingData_processed 只含 57 张（编号 2-58），但 TrainingData 中
    # 有 99 对 input_/label_ 可处理。重新运行本脚本会生成全部 99 张 visual+mask，
    # 阶段一训练数据量随之翻倍（训练脚本只会使用真实存在的配对，缺失不再静默清零）。
    input_dir = r"D:\[1]doctor\PD_PRO\Material_Crack_Segmentation\U_Net3Plus\TrainingData"
    output_dir = r"D:\[1]doctor\PD_PRO\Material_Crack_Segmentation\U_Net3Plus\TrainingData_processed"

    # 设置 save_debug=True 可输出中间掩码图
    batch_process(input_dir, output_dir, black_threshold=30, save_debug=True)