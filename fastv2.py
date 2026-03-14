import torch
import numpy as np
from modelscope import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image
import matplotlib.pyplot as plt
from PIL import Image
import requests
from io import BytesIO

# 1. 加载图像
url = "/data/badcase/eye/helmet_clean/close_imgs/IMG_4775_frame_42.jpg"
image = load_image(url)  # PIL.Image

# 2. 加载模型和 processor
pretrained_model_name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
model = AutoModel.from_pretrained(
    pretrained_model_name, 
    device_map="auto"
)

# 3. 预处理和推理
inputs = processor(images=image, return_tensors="pt").to(model.device)
with torch.inference_mode():
    outputs = model(**inputs, output_hidden_states=True)

# 在推理之后，获取 patch tokens
# === 替换从 "patch_tokens = outputs.last_hidden_state" 开始的代码 ===

patch_tokens = outputs.last_hidden_state  # [1, num_tokens, embed_dim]
num_tokens = patch_tokens.shape[1]

print(f"Total tokens: {num_tokens}")

# 尝试常见配置
# 情况1: 标准 DINOv3 (518x518, patch=14) -> 1369 + 4 = 1373
# 情况2: ViT-B/16 on 224x224 -> 196 patches
# 情况3: 196 patches + 5 extra tokens (如 class + 4 registers) -> 201

# 先尝试移除可能的 register tokens（常见为 4 或 5）
candidate_patch_counts = [196, 784, 1369]  # 14x14, 28x28, 37x37

grid_size = None
clean_patch_tokens = None

for base_count in candidate_patch_counts:
    if num_tokens == base_count:
        # 无额外 tokens
        clean_patch_tokens = patch_tokens
        grid_size = int(base_count ** 0.5)
        break
    elif num_tokens == base_count + 4:
        # 4 register tokens
        clean_patch_tokens = patch_tokens[:, :-4, :]
        grid_size = int(base_count ** 0.5)
        break
    elif num_tokens == base_count + 5:
        # 1 class + 4 registers (或 5 registers)
        clean_patch_tokens = patch_tokens[:, :base_count, :]  # 取前 base_count 个
        grid_size = int(base_count ** 0.5)
        break

if grid_size is None:
    # fallback: 假设是 square，忽略 extra tokens
    grid_size = int((num_tokens) ** 0.5)
    effective_tokens = grid_size * grid_size
    clean_patch_tokens = patch_tokens[:, :effective_tokens, :]
    print(f"Fallback: using first {effective_tokens} tokens as {grid_size}x{grid_size} grid")

print(f"Using grid size: {grid_size}x{grid_size}")

# 现在使用 clean_patch_tokens
patch_tokens = clean_patch_tokens.squeeze(0)  # [N, D]

# # 计算相似度（以中心 patch 为 query）
# h_patches = w_patches = grid_size
# center_idx = (h_patches // 2) * w_patches + (w_patches // 2)
# query = patch_tokens[center_idx]
# query = torch.nn.functional.normalize(query, dim=-1)
# patch_tokens_norm = torch.nn.functional.normalize(patch_tokens, dim=-1)
# similarity = torch.matmul(patch_tokens_norm, query)  # [N]

# 假设 patch_tokens 是 [196, D]
patch_tokens = patch_tokens  # 已经是 [196, embed_dim]

# 方法：使用所有 patch 的平均向量作为 query（更具全局语义）
avg_token = torch.mean(patch_tokens, dim=0)  # [D]

# 归一化
avg_token = torch.nn.functional.normalize(avg_token, dim=-1)
patch_tokens_norm = torch.nn.functional.normalize(patch_tokens, dim=-1)

# 计算每个 patch 与平均语义的相似度
similarity = torch.matmul(patch_tokens_norm, avg_token)  # [196]

# 转为 numpy 并 reshape
similarity = similarity.cpu().numpy()
heatmap = similarity.reshape(grid_size, grid_size)

# 5. 上采样 heatmap 到原图尺寸
original_size = image.size  # (width, height)
heatmap_up = np.array(
    Image.fromarray(heatmap).resize(original_size, Image.BICUBIC)
)

# 6. 归一化到 [0, 1]
heatmap_up = (heatmap_up - heatmap_up.min()) / (heatmap_up.max() - heatmap_up.min())

# 7. 叠加热力图到原图
plt.figure(figsize=(12, 6))

# 原图
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

# 热力图叠加
plt.subplot(1, 2, 2)
plt.imshow(image)
plt.imshow(heatmap_up, cmap="jet", alpha=0.5)
plt.title("DINOv3 Feature Similarity Heatmap")
plt.axis("off")

# 8. 保存结果
output_path = "dinov3_heatmap_overlay.png"
plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
plt.close()
print(f"Heatmap saved to {output_path}")