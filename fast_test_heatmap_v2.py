import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

from transformers import pipeline
from transformers.image_utils import load_image

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from dinov3.hub.backbones import dinov3_convnext_large, dinov3_vitb16
from safetensors.torch import load_file

def compute_patch_similarity_heatmap(patch_features, H, W, target_patch_coord):
    """
    计算指定patch与其他所有patch的余弦相似性，并生成热力图
    
    Args:
        patch_features: patch特征张量, shape (1, num_patches, feature_dim)
        H: patch网格高度
        W: patch网格宽度  
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)
    
    Returns:
        heatmap: 相似性热力图, shape (H, W)
    """
    
    num_patches = H * W
    assert patch_features.shape[1] == num_patches, f"特征数量{num_patches}与网格大小{H}x{W}不匹配"
    
    # 边界检查
    if target_patch_coord[0] >= H or target_patch_coord[1] >= W:
        raise ValueError(f"目标patch坐标 {target_patch_coord} 超出范围 [0,{H-1}]x[0,{W-1}]")
    
    # 提取目标patch的特征
    target_idx = target_patch_coord[0] * W + target_patch_coord[1]
    target_feature = patch_features[0, target_idx]  # shape (feature_dim,)
    
    # 计算余弦相似性
    similarities = F.cosine_similarity(
        target_feature.unsqueeze(0),  # shape (1, feature_dim)
        patch_features[0],            # shape (num_patches, feature_dim)
        dim=1
    )
    
    # 重塑为2D热力图
    heatmap = similarities.reshape(H, W).cpu().numpy()
    
    return heatmap

def plot_similarity_heatmap(heatmap, target_patch_coord, save_path=None):
    """
    绘制相似性热力图，并在目标patch位置显示红点
    
    Args:
        heatmap: 相似性热力图, shape (H, W)
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)
        original_img_size: 原始图像尺寸 (可选，用于调整显示比例)
        patch_size: 每个patch的像素大小
    """
    H, W = heatmap.shape
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # 显示热力图
    im = ax.imshow(heatmap, cmap='viridis', aspect='equal')
    
    # 在目标patch位置添加红点
    target_h, target_w = target_patch_coord
    ax.plot(target_w, target_h, 'ro', markersize=10, markeredgecolor='white', markeredgewidth=2)
    
    # 添加颜色条
    plt.colorbar(im, ax=ax, label='Cosine Similarity')
    
    # 设置坐标轴标签
    ax.set_xlabel('Width (patch index)')
    ax.set_ylabel('Height (patch index)')
    ax.set_title(f'Cosine Similarity to Patch at ({target_h}, {target_w})')
    
    # 设置网格线
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=0.5)
    ax.tick_params(which="minor", size=0)
    
    # 设置主刻度
    ax.set_xticks(np.arange(0, W, max(1, W//10)))
    ax.set_yticks(np.arange(0, H, max(1, H//10)))
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')  # 保存到指定路径
    plt.show()
    
    return fig, ax

# 你的图像的位置
url = "/data/badcase/eye/helmet_clean/close_imgs/IMG_4775_frame_42.jpg"
image = load_image(url)
print(image)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # 将PIL图像转换为Tensor (0-1范围)
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 可选：标准化
])
tensor_image = transform(image).unsqueeze(0)
image = tensor_image.cuda()

# pretrained_model_path = "/data/aaa_code_base/models/facebook/dinov3-convnext-large-pretrain-lvd1689m/model.safetensors"
# # 首先创建模型但不加载预训练权重
# model = dinov3_convnext_large(pretrained=False)
# model.cuda()

# # 使用safetensors加载权重
# state_dict = load_file(pretrained_model_path)
# model.load_state_dict(state_dict, strict=False)
# print(model)

pretrained_model_path = "/data/aaa_code_base/models/facebook/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"
model = dinov3_vitb16(pretrained=False)
# print(model)
model.cuda()

# 使用safetensors加载权重
state_dict = load_file(pretrained_model_path)
# print(state_dict)
# 保存模型结构和权重键名到txt
# with open("model_and_state_dict.txt", "w", encoding="utf-8") as f:
#     # 写入模型结构
#     f.write("="*50 + "\n")
#     f.write("模型结构 (model)\n")
#     f.write("="*50 + "\n")
#     f.write(str(model) + "\n\n")
    
#     # 写入状态字典键名
#     f.write("="*50 + "\n")
#     f.write("状态字典键名 (state_dict keys)\n")
#     f.write("="*50 + "\n")
#     for key in state_dict.keys():
#         f.write(f"{key}\n")

# print("模型结构和状态字典键名已保存到 model_and_state_dict.txt")

model.load_state_dict(state_dict, strict=False)
# print(model)

all_attributes = dir(model)
print("所有属性和方法:")
for attr in all_attributes:
    print(attr)
print("\n只显示方法（函数）:")
methods = [attr for attr in all_attributes if callable(getattr(model, attr))]
for method in methods:
    print(method)

# ... （前面所有代码不变）...

with torch.inference_mode():
    tokens, (H, W) = model.prepare_tokens_with_masks(image)
    print(f"Patch 分辨率: 高度 {H} patches, 宽度 {W} patches")
    
    features_dict = model.forward_features(image)
    patch_features = features_dict["x_norm_patchtokens"]
    print("patch_features.shape: ", patch_features.shape)
    
    target_patch_coord = (7, 7)  # 中心位置
    
    # 边界检查
    if target_patch_coord[0] >= H or target_patch_coord[1] >= W:
        print(f"错误：目标patch坐标 {target_patch_coord} 超出范围 [0,{H-1}]x[0,{W-1}]")
        target_patch_coord = (min(H-1, 7), min(W-1, 7))
        print(f"已自动调整为：{target_patch_coord}")
    
    heatmap = compute_patch_similarity_heatmap(patch_features, H, W, target_patch_coord)

    # === 修改开始：替换可视化 ===
    # 确保 image 是 PIL.Image
    if isinstance(image, torch.Tensor):
        image_pil = transforms.ToPILImage()(image.squeeze(0).cpu())
    else:
        image_pil = image

    def plot_similarity_heatmap_overlay(heatmap, target_patch_coord, original_image_pil, save_path=None):
        H, W = heatmap.shape
        original_size = original_image_pil.size
        from PIL import Image
        heatmap_up = np.array(
            Image.fromarray(heatmap).resize(original_size, Image.BICUBIC)
        )
        heatmap_up = (heatmap_up - heatmap_up.min()) / (heatmap_up.max() - heatmap_up.min())

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(original_image_pil)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(original_image_pil)
        axes[1].imshow(heatmap_up, cmap="jet", alpha=0.5)
        axes[1].set_title(f"Similarity to Patch at {target_patch_coord}")
        axes[1].axis("off")

        # 标记目标 patch 位置
        patch_h_pixel = int(target_patch_coord[0] * (original_size[1] / H))
        patch_w_pixel = int(target_patch_coord[1] * (original_size[0] / W))
        circle = patches.Circle((patch_w_pixel, patch_h_pixel), radius=10, 
                               edgecolor='red', facecolor='none', linewidth=2)
        axes[1].add_patch(circle)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1)
        plt.show()
        return fig, axes

    plot_similarity_heatmap_overlay(
        heatmap, 
        target_patch_coord, 
        image_pil, 
        save_path="./similarity_heatmap_overlay_v2.png"
    )
    # === 修改结束 ===