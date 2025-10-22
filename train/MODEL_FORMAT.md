# QwenIllustrious Model Save/Load Format

本文档说明QwenIllustrious模型的保存和加载格式。

## 模型保存格式

训练完成后，模型将以以下结构保存：

```
qwen_illustrious_output/
├── adapter/
│   └── adapter.safetensors          # Adapter权重 (safetensor格式)
├── lora_weights/
│   ├── lora_weights.safetensors     # LoRA权重 (safetensor格式)
│   └── adapter_config.json         # LoRA配置文件
├── unet_fused/
│   ├── diffusion_pytorch_model.safetensors  # 融合LoRA的完整UNet
│   └── config.json                  # UNet配置文件
└── training_config.json             # 训练配置文件
```

## 保存的组件说明

### 1. Adapter权重 (`adapter/adapter.safetensors`)
- **内容**: QwenEmbeddingAdapter的权重
- **格式**: SafeTensor
- **用途**: 将Qwen嵌入映射到SDXL嵌入空间
- **大小**: 约几MB

### 2. LoRA权重 (`lora_weights/lora_weights.safetensors`)
- **内容**: 仅LoRA权重，不包含基础UNet权重
- **格式**: SafeTensor
- **用途**: 可以应用到任何兼容的SDXL UNet上
- **大小**: 取决于LoRA rank，通常几十MB
- **优势**: 
  - 文件小
  - 可以与其他LoRA组合
  - 便于分享和存储

### 3. 融合UNet (`unet_fused/`)
- **内容**: LoRA权重已合并到UNet中的完整模型
- **格式**: SafeTensor
- **用途**: 可以直接作为标准UNet使用
- **大小**: 完整UNet大小 (~5GB)
- **优势**:
  - 推理时无需额外的LoRA加载
  - 推理速度可能稍快
  - 兼容更多推理工具

## 加载方式

### 方式1: 使用LoRA权重

```python
from arch import QwenIllustriousInference

pipeline = QwenIllustriousInference(
    # 基础模型
    qwen_model_path="models/Qwen3-Embedding-0.6B",
    unet_path="models/sdxl_base",  # 原始SDXL模型
    vae_path="models/sdxl_base",
    
    # 训练后的组件
    adapter_path="qwen_illustrious_output/adapter/adapter.safetensors",
    lora_weights_path="qwen_illustrious_output/lora_weights/lora_weights.safetensors",
    lora_config_path="qwen_illustrious_output/lora_weights",
    
    device="cuda"
)
```

### 方式2: 使用融合UNet

```python
from arch import QwenIllustriousInference

pipeline = QwenIllustriousInference(
    # 基础模型
    qwen_model_path="models/Qwen3-Embedding-0.6B",
    vae_path="models/sdxl_base",
    
    # 训练后的组件
    adapter_path="qwen_illustrious_output/adapter/adapter.safetensors",
    use_fused_unet=True,
    fused_unet_path="qwen_illustrious_output/unet_fused",
    
    device="cuda"
)
```

## 命令行推理

### 使用LoRA权重
```bash
python inference_updated.py \
  --prompt "A beautiful anime girl in a garden" \
  --adapter_path qwen_illustrious_output/adapter/adapter.safetensors \
  --lora_weights_path qwen_illustrious_output/lora_weights/lora_weights.safetensors \
  --lora_config_path qwen_illustrious_output/lora_weights \
  --output my_image.png
```

### 使用融合UNet
```bash
python inference_updated.py \
  --prompt "A beautiful anime girl in a garden" \
  --adapter_path qwen_illustrious_output/adapter/adapter.safetensors \
  --use_fused_unet \
  --fused_unet_path qwen_illustrious_output/unet_fused \
  --output my_image.png
```

## SafeTensor格式优势

1. **安全性**: 不能包含恶意代码
2. **速度**: 加载速度比pickle快
3. **跨平台**: 在不同平台间兼容性好
4. **元数据**: 支持存储模型元信息
5. **内存效率**: 支持惰性加载

## 兼容性说明

- **Adapter**: 总是需要加载，因为它是我们模型的核心组件
- **LoRA vs Fused**: 两种方式功能等价，根据需求选择：
  - LoRA权重：适合实验、组合、分享
  - 融合模型：适合生产、部署、简化推理

## 文件大小对比

| 组件 | 大小 (估计) | 说明 |
|------|------------|------|
| adapter.safetensors | ~10MB | Adapter权重 |
| lora_weights.safetensors | ~50MB | LoRA权重 (rank=64) |
| unet_fused/ | ~5GB | 完整UNet模型 |

总存储需求约5GB，但实际使用时只需要选择一种UNet格式。
