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

def compute_patch_similarity_heatmap(patch_features, H, W, target_patch_coord, target_img_size=(224, 224)):
    """
    计算指定patch与其他所有patch的余弦相似性，生成patch级热力图并上采样到像素级
    
    Args:
        patch_features: patch特征张量, shape (1, num_patches, feature_dim)
        H: patch网格高度
        W: patch网格宽度  
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)
        target_img_size: 目标像素级尺寸 (height, width)
    
    Returns:
        patch_heatmap: patch级热力图, shape (H, W)
        pixel_heatmap: 像素级热力图, shape (target_img_size[0], target_img_size[1])
    """
    
    num_patches = H * W
    assert patch_features.shape[1] == num_patches, f"特征数量{num_patches}与网格大小{H}x{W}不匹配"
    
    # 边界检查
    if target_patch_coord[0] >= H or target_patch_coord[1] >= W:
        raise ValueError(f"目标patch坐标 {target_patch_coord} 超出范围 [0,{H-1}]x[0,{W-1}]")
    
    # 特征L2归一化（提升相似性计算稳定性）
    patch_features = F.normalize(patch_features, p=2, dim=-1)
    
    # 提取目标patch的特征
    target_idx = target_patch_coord[0] * W + target_patch_coord[1]
    target_feature = patch_features[0, target_idx]  # shape (feature_dim,)
    
    # 计算余弦相似性 + 温度缩放（增强区分度）
    similarities = F.cosine_similarity(
        target_feature.unsqueeze(0),  # shape (1, feature_dim)
        patch_features[0],            # shape (num_patches, feature_dim)
        dim=1
    )
    temperature = 0.1  # 越小，相似性差异越明显
    similarities = similarities / temperature
    
    # 重塑为2D patch级热力图
    patch_heatmap = similarities.reshape(H, W).cpu().numpy()
    
    # 上采样到像素级（双线性插值，保留细节）
    patch_heatmap_tensor = torch.tensor(patch_heatmap).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    pixel_heatmap = F.interpolate(
        patch_heatmap_tensor,
        size=target_img_size,
        mode='bilinear',
        align_corners=False
    ).squeeze().numpy()  # [target_h, target_w]
    
    return patch_heatmap, pixel_heatmap

def plot_similarity_heatmap(patch_heatmap, pixel_heatmap, target_patch_coord, original_img, 
                            patch_size=16, save_path=None):
    """
    绘制双图：patch级热力图 + 像素级热力图（叠加原图）
    
    Args:
        patch_heatmap: patch级热力图, shape (H, W)
        pixel_heatmap: 像素级热力图, shape (224, 224)
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)
        original_img: resize后的原图Tensor, shape (1,3,224,224)
        patch_size: 每个patch的像素大小（默认16）
        save_path: 保存路径（None则不保存）
    """
    # 转换原图格式（Tensor→numpy）
    img_np = original_img.squeeze().permute(1,2,0).cpu().numpy()
    # 还原像素范围到0-1（如果做了标准化需要注释掉下面两行）
    # img_np = (img_np * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406])
    img_np = np.clip(img_np, 0, 1)
    
    # 计算目标patch对应的像素坐标（中心位置）
    target_pixel_h = target_patch_coord[0] * patch_size + patch_size // 2
    target_pixel_w = target_patch_coord[1] * patch_size + patch_size // 2
    
    # 创建2行1列的子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 16))
    
    # --------------------- 子图1：Patch级热力图 ---------------------
    H, W = patch_heatmap.shape
    ax1.imshow(patch_heatmap, cmap='viridis', aspect='equal')
    # 标记目标patch
    target_h, target_w = target_patch_coord
    ax1.plot(target_w, target_h, 'ro', markersize=10, markeredgecolor='white', markeredgewidth=2)
    # 样式设置
    ax1.set_xlabel('Width (patch index)')
    ax1.set_ylabel('Height (patch index)')
    ax1.set_title(f'Patch-Level Similarity (14×14) - Target ({target_h}, {target_w})')
    ax1.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle='-', linewidth=0.5)
    ax1.tick_params(which="minor", size=0)
    ax1.set_xticks(np.arange(0, W, max(1, W//10)))
    ax1.set_yticks(np.arange(0, H, max(1, H//10)))
    plt.colorbar(ax1.imshow(patch_heatmap, cmap='viridis'), ax=ax1, label='Cosine Similarity')
    
    # --------------------- 子图2：像素级热力图（叠加原图） ---------------------
    ax2.imshow(img_np)  # 显示原图
    # 叠加热力图（半透明）
    im = ax2.imshow(pixel_heatmap, cmap='viridis', alpha=0.5, interpolation='bilinear')
    # 标记目标像素
    ax2.plot(target_pixel_w, target_pixel_h, 'ro', markersize=8, 
             markeredgecolor='white', markeredgewidth=2)
    # 样式设置
    ax2.set_xlabel('Width (pixel)')
    ax2.set_ylabel('Height (pixel)')
    ax2.set_title(f'Pixel-Level Similarity (224×224) - Target ({target_pixel_h}, {target_pixel_w})')
    ax2.axis('off')  # 隐藏坐标轴，聚焦图像
    plt.colorbar(im, ax=ax2, label='Cosine Similarity')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)  # 高分辨率保存
    plt.show()
    
    return fig, (ax1, ax2)

# ===================== 主流程 =====================
# 1. 加载图像
# url = "/data/badcase/eye/helmet_clean/close_imgs/IMG_4775_frame_42.jpg"
url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
# url = "/data/aaa_code_base/dinov3/pexels-724211268-35246545.jpg"
image = load_image(url)
print(f"原始图像信息: {image}")

# 2. 图像预处理（resize到224×224）
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    # transforms.Resize((3584, 3584)),
    transforms.ToTensor(),  # 转换为Tensor (0-1范围)
    # 如需标准化可取消注释（需对应调整plot中的像素还原）
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
tensor_image = transform(image).unsqueeze(0)
image = tensor_image.cuda()  # 传入GPU

# # 3. 加载模型（ViT-B/16）
# pretrained_model_path = "/data/aaa_code_base/models/facebook/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"
# # pretrained_model_path = "/data/aaa_code_base/models/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
# model = dinov3_vitb16(pretrained=False)
# print(model)
# # model = dinov3_vitl16(pretrained=False)
# model.cuda()

# # 4. 加载权重（非严格模式，兼容小差异）
# state_dict = load_file(pretrained_model_path)
# model.load_state_dict(state_dict, strict=False)
model = dinov3_vitb16(pretrained=False)
# 2. 加载DINOv3预训练权重（safetensors格式）
dinov3_weight_path = "/data/aaa_code_base/models/facebook/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"  # 你的权重路径
state_dict = load_file(dinov3_weight_path)
# 保存模型结构和权重键名到txt
with open("vitb16_model_and_state_dict.txt", "w", encoding="utf-8") as f:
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
# 3. 权重键名映射（适配DINOv3 ViT与学生网络的特征层命名）
# 构建键名映射字典（修复mask_token和qkv.bias问题）
key_mapping = {
    # 嵌入层相关（修复mask_token映射，后续处理形状）
    "embeddings.cls_token": "cls_token",
    "embeddings.mask_token": "mask_token",  # 先映射，后续压缩维度
    "embeddings.register_tokens": "storage_tokens",
    "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
    "embeddings.patch_embeddings.bias": "patch_embed.proj.bias",
    # 最终归一化层
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}

# Transformer块映射（12层）：仅映射非QKV的其他参数
for i in range(12):
    # 输出投影层
    key_mapping[f"layer.{i}.attention.o_proj.weight"] = f"blocks.{i}.attn.proj.weight"
    key_mapping[f"layer.{i}.attention.o_proj.bias"] = f"blocks.{i}.attn.proj.bias"
    # 归一化层
    key_mapping[f"layer.{i}.norm1.weight"] = f"blocks.{i}.norm1.weight"
    key_mapping[f"layer.{i}.norm1.bias"] = f"blocks.{i}.norm1.bias"
    key_mapping[f"layer.{i}.norm2.weight"] = f"blocks.{i}.norm2.weight"
    key_mapping[f"layer.{i}.norm2.bias"] = f"blocks.{i}.norm2.bias"
    # MLP层
    key_mapping[f"layer.{i}.mlp.up_proj.weight"] = f"blocks.{i}.mlp.fc1.weight"
    key_mapping[f"layer.{i}.mlp.up_proj.bias"] = f"blocks.{i}.mlp.fc1.bias"
    key_mapping[f"layer.{i}.mlp.down_proj.weight"] = f"blocks.{i}.mlp.fc2.weight"
    key_mapping[f"layer.{i}.mlp.down_proj.bias"] = f"blocks.{i}.mlp.fc2.bias"
    # LayerScale层（适配gamma参数名）
    key_mapping[f"layer.{i}.layer_scale1.lambda1"] = f"blocks.{i}.ls1.gamma"
    key_mapping[f"layer.{i}.layer_scale2.lambda1"] = f"blocks.{i}.ls2.gamma"

# 第一步：过滤并构建基础新状态字典（不含QKV权重）
new_state_dict = {}
for old_key, new_key in key_mapping.items():
    if new_key is not None and old_key in state_dict:
        new_state_dict[new_key] = state_dict[old_key]

# 第二步：修复mask_token形状（从[1,1,768]压缩为[1,768]）
if "mask_token" in new_state_dict:
    new_state_dict["mask_token"] = new_state_dict["mask_token"].squeeze(1)  # 移除中间冗余维度

# 第三步：手动拼接Q/K/V权重和偏置（核心修复：768→2304）
for i in range(12):
    # 处理QKV权重（shape: [768,768] ×3 → [2304,768]）
    q_weight = state_dict.get(f"layer.{i}.attention.q_proj.weight")  # (768,768)
    k_weight = state_dict.get(f"layer.{i}.attention.k_proj.weight")  # (768,768)
    v_weight = state_dict.get(f"layer.{i}.attention.v_proj.weight")  # (768,768)
    if q_weight is not None and k_weight is not None and v_weight is not None:
        # 按输出维度拼接（Q→K→V，最终shape: [2304, 768]）
        qkv_weight = torch.cat([q_weight, k_weight, v_weight], dim=0)
        new_state_dict[f"blocks.{i}.attn.qkv.weight"] = qkv_weight

    # 处理QKV偏置（shape: [768] ×3 → [2304]）
    q_bias = state_dict.get(f"layer.{i}.attention.q_proj.bias")  # (768,)
    k_bias = state_dict.get(f"layer.{i}.attention.k_proj.bias")  # (768,)
    v_bias = state_dict.get(f"layer.{i}.attention.v_proj.bias")  # (768,)
    if q_bias is not None and k_bias is not None and v_bias is not None:
        # 按维度拼接（Q→K→V，最终shape: [2304]）
        qkv_bias = torch.cat([q_bias, k_bias, v_bias], dim=0)
        new_state_dict[f"blocks.{i}.attn.qkv.bias"] = qkv_bias

# 加载修复后的权重（strict=False兼容少量无关参数）
missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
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
model.eval()  # 冻结教师模型，仅用于特征提取
print("✅ Teacher model DINOv3 ViT-B/16 loaded.")

# 5. 特征提取与热力图计算
with torch.inference_mode():
    # 获取patch令牌和网格尺寸（14×14 for 224×224 + 16×16 patch）
    tokens, (H, W) = model.prepare_tokens_with_masks(image)
    print(f"Patch 分辨率: 高度 {H} patches, 宽度 {W} patches")
    print(f"总共 {H * W} 个 patches")
    
    # 提取归一化的patch特征
    features_dict = model.forward_features(image)
    patch_features = features_dict["x_norm_patchtokens"]
    print(f"Patch特征形状: {patch_features.shape}")
    
    # 选择目标patch坐标（14×14网格的中心）
    target_patch_coord = (16, 16)
    # target_patch_coord = (223, 223)
    
    # 边界检查与自动调整
    if target_patch_coord[0] >= H or target_patch_coord[1] >= W:
        print(f"错误：目标patch坐标 {target_patch_coord} 超出范围 [0,{H-1}]x[0,{W-1}]")
        target_patch_coord = (min(H-1, 32), min(W-1, 32))
        print(f"已自动调整为：{target_patch_coord}")
    
    # 计算patch级 + 像素级热力图
    patch_heatmap, pixel_heatmap = compute_patch_similarity_heatmap(
        patch_features, H, W, target_patch_coord,
        target_img_size=(512, 512)  # 上采样到224×224像素
    )
    
    # 绘制并保存热力图
    plot_similarity_heatmap(
        patch_heatmap, pixel_heatmap, target_patch_coord,
        original_img=tensor_image,  # 传入resize后的原图
        patch_size=16,  # ViT-B/16的patch大小为16×16
        # save_path="./vitl16_pixel_level_similarity_heatmap.png"
        save_path="./cat_pixel_level_similarity_heatmap.png"
    )