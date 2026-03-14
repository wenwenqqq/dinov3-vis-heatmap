import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

from transformers import pipeline
from transformers.image_utils import load_image

from modelscope import AutoImageProcessor, AutoModel

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from dinov3.hub.backbones import dinov3_convnext_large, dinov3_vitb16, dinov3_vitl16
from safetensors.torch import load_file

def compute_convnext_similarity_heatmap(feature_map, target_pixel_coord, target_img_size=(512, 512)):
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

# 2. 使用 AutoImageProcessor 预处理（更兼容 Hugging Face 模型）
pretrained_model_name = "facebook/dinov3-convnext-large-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
model = AutoModel.from_pretrained(pretrained_model_name, device_map="auto")
model.eval()
print("✅ Teacher model dinov3_convnext_large loaded.")

# 3. 预处理图像（processor 会自动 resize + normalize）
inputs = processor(images=image, return_tensors="pt")
pixel_values = inputs["pixel_values"].cuda()  # shape: (1, 3, 224, 224)

# 4. 前向推理
with torch.inference_mode():
    outputs = model(pixel_values, output_hidden_states=False)  # 不需要 hidden_states
    print("Model outputs keys:", outputs.keys())

    hidden = outputs.last_hidden_state  # shape: [1, 50, 1536]
    print(f"last_hidden_state shape: {hidden.shape}")

    # 跳过 cls token（第0个），取后49个
    spatial_tokens = hidden[:, 1:, :]  # shape: [1, 49, 1536]

    # reshape 为特征图: [1, 1536, 7, 7]
    feat_map = spatial_tokens.permute(0, 2, 1).view(1, 1536, 7, 7)

    print(f"Feature map shape: {feat_map.shape}")
    C, H_feat, W_feat = feat_map.shape[1], feat_map.shape[2], feat_map.shape[3]

    # 5. 选择目标位置（特征图中心）
    target_feat_coord = (H_feat // 2, W_feat // 2)  # (3, 3)

    # 6. 计算热力图
    feat_heatmap, pixel_heatmap = compute_convnext_similarity_heatmap(
        feat_map, target_feat_coord, target_img_size=(512, 512)
    )

    # 7. 映射回像素坐标（中心对齐）
    scale = 512 / H_feat  # = 32
    target_pixel_h = int((target_feat_coord[0] + 0.5) * scale)
    target_pixel_w = int((target_feat_coord[1] + 0.5) * scale)

    # 8. 可视化：反归一化图像
    img_tensor = pixel_values.cpu()
    mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
    img_vis = (img_tensor * std + mean).clip(0, 1)

    plot_pixel_similarity_heatmap(
        pixel_heatmap,
        (target_pixel_h, target_pixel_w),
        original_img=img_vis,
        save_path="./convnext_pixel_similarity_heatmap.png"
    )