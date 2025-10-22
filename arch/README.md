# Qwen-SDXL Architecture Components

本目录包含了 Qwen-SDXL 项目的解耦架构组件，便于训练和推理的模块化使用。

## 📁 组件结构

```
arch/
├── __init__.py              # 组件导入和导出
├── adapter.py               # Qwen 嵌入适配器
├── text_encoder.py          # Qwen 文本编码器
├── model_loader.py          # 模型加载工具
├── pipeline.py              # 推理管道
├── training.py              # 训练工具和损失函数
├── data_loader.py           # 数据加载器
├── example_train.py         # 示例训练脚本
└── README.md               # 本文件
```

## 🧩 核心组件

### 1. QwenEmbeddingAdapter (`adapter.py`)
将 Qwen3 的 1024 维嵌入投影到 SDXL 兼容的维度：
- 文本嵌入: 1024 → 2048 (用于 encoder_hidden_states)
- 池化嵌入: 1024 → 1280 (用于 text_embeds)

```python
from arch import QwenEmbeddingAdapter

adapter = QwenEmbeddingAdapter()
text_embeddings = adapter.forward_text_embeddings(qwen_embeddings)
pooled_embeddings = adapter.forward_pooled_embeddings(qwen_pooled)
```

### 2. QwenTextEncoder (`text_encoder.py`)
封装 Qwen3 模型的文本编码功能：

```python
from arch import QwenTextEncoder

text_encoder = QwenTextEncoder(model_path="path/to/qwen3")
text_emb, pooled_emb = text_encoder.encode_prompts(
    ["a beautiful landscape"], 
    ["low quality"]
)
```

### 3. 模型加载器 (`model_loader.py`)
提供各种模型组件的加载功能：

```python
from arch import load_unet_from_safetensors, load_vae_from_safetensors

unet = load_unet_from_safetensors("unet.safetensors", "unet_config.json")
vae = load_vae_from_safetensors("vae.safetensors", "vae_config.json")
```

### 4. 推理管道 (`pipeline.py`)
完整的 Qwen-SDXL 推理管道：

```python
from arch import QwenSDXLInference

pipeline = QwenSDXLInference(
    qwen_model_path="path/to/qwen3",
    adapter_path="path/to/trained/adapter.safetensors"  # 可选
)

images = pipeline.generate(
    prompt="a beautiful landscape",
    height=1024,
    width=1024
)
```

## 🎓 训练组件

### 1. DiffusionLoss (`training.py`)
扩散训练损失函数，支持多种损失类型和 SNR 加权：

```python
from arch import DiffusionLoss

loss_fn = DiffusionLoss(
    noise_scheduler=scheduler,
    loss_type="mse",
    snr_gamma=5.0  # Min-SNR weighting
)
```

### 2. AdapterTrainingStep (`training.py`)
适配器训练步骤，自动处理前向传播和损失计算：

```python
from arch import AdapterTrainingStep

training_step = AdapterTrainingStep(
    unet=unet,
    vae=vae,
    text_encoder=text_encoder,
    adapter=adapter,
    noise_scheduler=scheduler,
    loss_fn=loss_fn
)

result = training_step.training_step(images, prompts)
loss = result["loss"]
```

### 3. 数据加载器 (`data_loader.py`)

#### 基础数据集
```python
from arch import ImageCaptionDataset, create_dataloader

dataset = ImageCaptionDataset(
    data_root="/path/to/images",
    annotations_file="captions.jsonl"
)

dataloader = create_dataloader(dataset, batch_size=4)
```

#### 多长宽比数据集
```python
from arch import MultiAspectDataset

dataset = MultiAspectDataset(
    data_root="/path/to/images",
    annotations_file="captions.jsonl",
    aspect_ratios=[(1024, 1024), (1152, 896), (896, 1152)]
)
```

## 🚀 使用示例

### 1. 快速推理

```python
from arch import QwenSDXLInference

# 初始化管道
pipeline = QwenSDXLInference()

# 生成图像
images = pipeline.generate(
    prompt="a serene mountain landscape at sunset",
    negative_prompt="low quality, blurry",
    height=1024,
    width=1024,
    num_inference_steps=50,
    guidance_scale=7.5
)

# 保存图像
images[0].save("generated_image.png")
```

### 2. 训练适配器

参考 `example_train.py` 中的完整训练脚本：

```bash
python arch/example_train.py \
    --data_root /path/to/images \
    --annotations_file /path/to/captions.jsonl \
    --batch_size 4 \
    --learning_rate 1e-4 \
    --num_epochs 10 \
    --output_dir ./checkpoints \
    --use_wandb
```

### 3. 使用训练好的适配器

```python
from arch import QwenSDXLInference

# 加载带有训练好的适配器的管道
pipeline = QwenSDXLInference(
    adapter_path="checkpoints/adapter_epoch_10_step_5000.safetensors"
)

images = pipeline.generate("your prompt here")
```

## 📊 训练配置

### 推荐的训练设置

- **学习率**: 1e-4 (AdamW)
- **批量大小**: 4-8 (根据 GPU 内存调整)
- **梯度累积**: 如果内存不足可使用
- **损失函数**: MSE 或 Huber
- **SNR 加权**: gamma=5.0 (Min-SNR)
- **EMA**: decay=0.9999
- **学习率调度**: 余弦退火 + 预热

### 数据格式

支持 JSON 和 JSONL 格式的标注文件：

```jsonl
{"image": "image1.jpg", "caption": "A beautiful landscape"}
{"image": "image2.jpg", "caption": "A cute cat"}
```

## 🔧 自定义和扩展

### 1. 自定义适配器架构

修改 `adapter.py` 中的 `QwenEmbeddingAdapter` 类：

```python
class CustomAdapter(QwenEmbeddingAdapter):
    def __init__(self, qwen_dim=1024, sdxl_text_dim=2048, sdxl_pooled_dim=1280):
        super().__init__(qwen_dim, sdxl_text_dim, sdxl_pooled_dim)
        # 添加自定义层
        self.custom_layer = nn.Linear(sdxl_text_dim, sdxl_text_dim)
```

### 2. 自定义损失函数

继承 `DiffusionLoss` 类：

```python
class CustomLoss(DiffusionLoss):
    def forward(self, model_pred, target, timesteps, mask=None):
        # 自定义损失计算
        base_loss = super().forward(model_pred, target, timesteps, mask)
        # 添加额外的正则化项
        return base_loss + custom_regularization
```

### 3. 自定义数据加载

继承数据集类：

```python
class CustomDataset(ImageCaptionDataset):
    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        # 添加自定义数据增强或预处理
        return sample
```

## ⚠️ 注意事项

1. **内存管理**: 使用大模型时注意 GPU 内存使用
2. **数据类型**: 推荐使用 bfloat16 以平衡性能和精度
3. **检查点保存**: 定期保存检查点以防止训练中断
4. **验证集**: 使用验证集监控训练进度
5. **梯度裁剪**: 防止梯度爆炸

## 🐛 故障排除

### 常见问题

1. **CUDA 内存不足**: 减小批量大小或使用梯度累积
2. **模型加载失败**: 检查模型路径和配置文件
3. **生成图像质量差**: 调整学习率、损失函数或训练更多步数
4. **训练不稳定**: 使用梯度裁剪和 EMA

### 调试模式

可以在各个组件中启用调试输出：

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📚 参考资料

- [Stable Diffusion XL](https://arxiv.org/abs/2307.01952)
- [Qwen3 Embedding](https://github.com/QwenLM/Qwen)
- [Diffusers Library](https://github.com/huggingface/diffusers)
