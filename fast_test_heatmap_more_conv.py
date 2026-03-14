import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

from transformers import pipeline
from transformers.image_utils import load_image

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from dinov3.hub.backbones import dinov3_convnext_large, dinov3_vitb16, dinov3_vitl16
from safetensors.torch import load_file

def compute_convnext_similarity_heatmap(feature_map, target_pixel_coord, target_img_size=(224, 224)):
    """
    计算 ConvNeXt 特征图中某像素位置与其他位置的余弦相似性，生成像素级热力图
    
    Args:
        feature_map: 特征图, shape (1, C, H, W)
        target_pixel_coord: 目标像素坐标 (h, w) in [0, H_feat) x [0, W_feat)
        target_img_size: 上采样目标尺寸 (orig_H, orig_W)
    
    Returns:
        feat_heatmap: 特征图分辨率热力图 (H, W)
        pixel_heatmap: 上采样到 target_img_size 的热力图
    """
    C, H, W = feature_map.shape[1], feature_map.shape[2], feature_map.shape[3]
    h_idx, w_idx = target_pixel_coord

    if h_idx >= H or w_idx >= W:
        raise ValueError(f"目标坐标 ({h_idx}, {w_idx}) 超出特征图范围 ({H}, {W})")

    # 归一化特征图 (C, H, W)
    feat_flat = feature_map.squeeze(0).permute(1, 2, 0)  # (H, W, C)
    feat_flat_norm = F.normalize(feat_flat, p=2, dim=-1)  # (H, W, C)

    # 提取目标位置特征
    target_feat = feat_flat_norm[h_idx, w_idx]  # (C,)

    # 计算余弦相似性：逐像素
    # (H, W, C) · (C,) → (H, W)
    similarities = torch.sum(feat_flat_norm * target_feat, dim=-1)  # 等价于 cosine_similarity

    # 温度缩放（可选）
    temperature = 0.1
    similarities = similarities / temperature

    feat_heatmap = similarities.cpu().numpy()  # (H, W)

    # 上采样到原始图像尺寸
    heatmap_tensor = torch.tensor(feat_heatmap).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    pixel_heatmap = F.interpolate(
        heatmap_tensor,
        size=target_img_size,
        mode='bilinear',
        align_corners=False
    ).squeeze().numpy()

    return feat_heatmap, pixel_heatmap

def plot_pixel_similarity_heatmap(pixel_heatmap, target_pixel_coord, original_img, save_path=None):
    img_np = original_img.squeeze().permute(1,2,0).cpu().numpy()
    img_np = np.clip(img_np, 0, 1)
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(img_np)
    im = ax.imshow(pixel_heatmap, cmap='viridis', alpha=0.5)
    ax.plot(target_pixel_coord[1], target_pixel_coord[0], 'ro', markersize=8,
            markeredgecolor='white', markeredgewidth=2)
    ax.set_title(f"ConvNeXt Feature Similarity - Target {target_pixel_coord}")
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Cosine Similarity')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

# ===================== 主流程 =====================
# 1. 加载图像
url = "/data/badcase/eye/helmet_clean/close_imgs/IMG_4775_frame_42.jpg"
image = load_image(url)
print(f"原始图像信息: {image}")

# 2. 图像预处理（resize到224×224）
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # 转换为Tensor (0-1范围)
    # 如需标准化可取消注释（需对应调整plot中的像素还原）
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
tensor_image = transform(image).unsqueeze(0)
image = tensor_image.cuda()  # 传入GPU

# # 3. 加载模型（dinov3_convnext_large）
# === 替换整个模型加载部分 ===
# 手动构建映射（适用于 dinov3_convnext_large）
key_mapping = {}

# Top-level norm
key_mapping["layer_norm.weight"] = "norm.weight"
key_mapping["layer_norm.bias"] = "norm.bias"

# Downsample layers (4 stages)
for i in range(4):
    # downsample layer 0: Conv2d or LayerNorm
    key_mapping[f"stages.{i}.downsample_layers.0.weight"] = f"downsample_layers.{i}.0.weight"
    key_mapping[f"stages.{i}.downsample_layers.0.bias"] = f"downsample_layers.{i}.0.bias"
    # downsample layer 1: LayerNorm + Conv2d (for i>=1, stage0 可能没有？但你的结构显示有)
    key_mapping[f"stages.{i}.downsample_layers.1.weight"] = f"downsample_layers.{i}.1.weight"
    key_mapping[f"stages.{i}.downsample_layers.1.bias"] = f"downsample_layers.{i}.1.bias"

# Main blocks
# Stage 0: 3 blocks
for j in range(3):
    key_mapping[f"stages.0.layers.{j}.depthwise_conv.weight"] = f"stages.0.{j}.dwconv.weight"
    key_mapping[f"stages.0.layers.{j}.depthwise_conv.bias"] = f"stages.0.{j}.dwconv.bias"
    key_mapping[f"stages.0.layers.{j}.layer_norm.weight"] = f"stages.0.{j}.norm.weight"
    key_mapping[f"stages.0.layers.{j}.layer_norm.bias"] = f"stages.0.{j}.norm.bias"
    key_mapping[f"stages.0.layers.{j}.pointwise_conv1.weight"] = f"stages.0.{j}.pwconv1.weight"
    key_mapping[f"stages.0.layers.{j}.pointwise_conv1.bias"] = f"stages.0.{j}.pwconv1.bias"
    key_mapping[f"stages.0.layers.{j}.pointwise_conv2.weight"] = f"stages.0.{j}.pwconv2.weight"
    key_mapping[f"stages.0.layers.{j}.pointwise_conv2.bias"] = f"stages.0.{j}.pwconv2.bias"
    key_mapping[f"stages.0.layers.{j}.gamma"] = f"stages.0.{j}.gamma"

# Stage 1: 3 blocks
for j in range(3):
    key_mapping[f"stages.1.layers.{j}.depthwise_conv.weight"] = f"stages.1.{j}.dwconv.weight"
    key_mapping[f"stages.1.layers.{j}.depthwise_conv.bias"] = f"stages.1.{j}.dwconv.bias"
    key_mapping[f"stages.1.layers.{j}.layer_norm.weight"] = f"stages.1.{j}.norm.weight"
    key_mapping[f"stages.1.layers.{j}.layer_norm.bias"] = f"stages.1.{j}.norm.bias"
    key_mapping[f"stages.1.layers.{j}.pointwise_conv1.weight"] = f"stages.1.{j}.pwconv1.weight"
    key_mapping[f"stages.1.layers.{j}.pointwise_conv1.bias"] = f"stages.1.{j}.pwconv1.bias"
    key_mapping[f"stages.1.layers.{j}.pointwise_conv2.weight"] = f"stages.1.{j}.pwconv2.weight"
    key_mapping[f"stages.1.layers.{j}.pointwise_conv2.bias"] = f"stages.1.{j}.pwconv2.bias"
    key_mapping[f"stages.1.layers.{j}.gamma"] = f"stages.1.{j}.gamma"

# Stage 2: 27 blocks (0 to 26)
for j in range(27):
    key_mapping[f"stages.2.layers.{j}.depthwise_conv.weight"] = f"stages.2.{j}.dwconv.weight"
    key_mapping[f"stages.2.layers.{j}.depthwise_conv.bias"] = f"stages.2.{j}.dwconv.bias"
    key_mapping[f"stages.2.layers.{j}.layer_norm.weight"] = f"stages.2.{j}.norm.weight"
    key_mapping[f"stages.2.layers.{j}.layer_norm.bias"] = f"stages.2.{j}.norm.bias"
    key_mapping[f"stages.2.layers.{j}.pointwise_conv1.weight"] = f"stages.2.{j}.pwconv1.weight"
    key_mapping[f"stages.2.layers.{j}.pointwise_conv1.bias"] = f"stages.2.{j}.pwconv1.bias"
    key_mapping[f"stages.2.layers.{j}.pointwise_conv2.weight"] = f"stages.2.{j}.pwconv2.weight"
    key_mapping[f"stages.2.layers.{j}.pointwise_conv2.bias"] = f"stages.2.{j}.pwconv2.bias"
    key_mapping[f"stages.2.layers.{j}.gamma"] = f"stages.2.{j}.gamma"

# Stage 3: 3 blocks
for j in range(3):
    key_mapping[f"stages.3.layers.{j}.depthwise_conv.weight"] = f"stages.3.{j}.dwconv.weight"
    key_mapping[f"stages.3.layers.{j}.depthwise_conv.bias"] = f"stages.3.{j}.dwconv.bias"
    key_mapping[f"stages.3.layers.{j}.layer_norm.weight"] = f"stages.3.{j}.norm.weight"
    key_mapping[f"stages.3.layers.{j}.layer_norm.bias"] = f"stages.3.{j}.norm.bias"
    key_mapping[f"stages.3.layers.{j}.pointwise_conv1.weight"] = f"stages.3.{j}.pwconv1.weight"
    key_mapping[f"stages.3.layers.{j}.pointwise_conv1.bias"] = f"stages.3.{j}.pwconv1.bias"
    key_mapping[f"stages.3.layers.{j}.pointwise_conv2.weight"] = f"stages.3.{j}.pwconv2.weight"
    key_mapping[f"stages.3.layers.{j}.pointwise_conv2.bias"] = f"stages.3.{j}.pwconv2.bias"
    key_mapping[f"stages.3.layers.{j}.gamma"] = f"stages.3.{j}.gamma"
model = dinov3_convnext_large(pretrained=False)
dinov3_weight_path = "/data/aaa_code_base/models/facebook/dinov3-convnext-large-pretrain-lvd1689m/model.safetensors"
state_dict = load_file(dinov3_weight_path)
# 构建新 state dict
new_state_dict = {}
for old_key, new_key in key_mapping.items():
    if old_key in state_dict:
        new_state_dict[new_key] = state_dict[old_key]

# ConvNeXt 通常不需要复杂的 key mapping（尝试直接加载）
# 如果报错，再打印 mismatched keys，但一般官方实现是匹配的
missing, unexpected = model.load_state_safe(new_state_dict) if hasattr(model, 'load_state_safe') else model.load_state_dict(new_state_dict, strict=False)
print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
if missing:
    print("\n❌ Missing keys (in model but not in checkpoint):")
    for k in missing:
        print(f"  - {k}")

if unexpected:
    print("\n⚠️ Unexpected keys (in checkpoint but not in model):")
    for k in unexpected:
        print(f"  - {k}")

model.cuda()
model.eval()
print("✅ Teacher model dinov3_convnext_large loaded.")

# 保存模型结构和权重键名到txt
with open("convnext_model_and_state_dict.txt", "w", encoding="utf-8") as f:
    # 写入模型结构
    f.write("="*50 + "\n")
    f.write("模型结构 (model)\n")
    f.write("="*50 + "\n")
    f.write(str(model) + "\n\n")
    
    # 写入状态字典键名
    f.write("="*50 + "\n")
    f.write("状态字典键名 (state_dict keys)\n")
    f.write("="*50 + "\n")
    for key in state_dict.keys():
        f.write(f"{key}\n")

# 5. 特征提取与热力图计算
# 特征提取
with torch.inference_mode():
    features_dict = model.forward_features(image)
    
    # 对于 ConvNeXt，通常输出是 'x_norm' 或直接是特征图
    # 检查实际 keys:
    print("Available keys in features_dict:", features_dict.keys())
    
    # DINOv3 ConvNeXt 通常输出:
    # - 'x_norm_clstoken': (1, D)  # 可能不存在
    # - 'x_norm_regtokens': (1, N_reg, D)
    # - 'x_norm_patchtokens': None 或 (1, D, H, W) ? 取决于实现
    
    # 更可靠的方式：使用主干特征
    # 假设模型有 get_intermediate_layers 或直接输出特征图
    # 如果没有，可尝试：
    if 'x_norm' in features_dict:
        feat_map = features_dict['x_norm']  # 可能是 (1, C, H, W)
    else:
        # fallback: 用模型的 forward 返回特征图
        feat_map = model.get_intermediate_layers(image, n=1, reshape=True)[0]  # if supported
        # 或直接：
        # feat_map = model.backbone(image)  # 根据实际模型结构

    # 确保 feat_map 是 (1, C, H, W)
    print(f"Feature map shape: {feat_map.shape}")

    C, H_feat, W_feat = feat_map.shape[1], feat_map.shape[2], feat_map.shape[3]
    
    # 选择目标位置（例如中心）
    target_feat_coord = (H_feat // 2, W_feat // 2)
    
    # 计算热力图
    feat_heatmap, pixel_heatmap = compute_convnext_similarity_heatmap(
        feat_map, target_feat_coord, target_img_size=(224, 224)
    )
    
    # 注意：plot 函数需要知道原图和目标像素位置
    # 将特征图坐标映射回原图像素（近似）
    scale_h = 224 / H_feat
    scale_w = 224 / W_feat
    target_pixel_h = int(target_feat_coord[0] * scale_h)
    target_pixel_w = int(target_feat_coord[1] * scale_w)
    
    # 修改 plot 调用（不再有 patch 级热力图）
    # 我们只画像素级热力图 + 原图
    plot_pixel_similarity_heatmap(
        pixel_heatmap, 
        (target_pixel_h, target_pixel_w), 
        original_img=tensor_image,
        save_path="./convnext_pixel_similarity_heatmap.png"
    )