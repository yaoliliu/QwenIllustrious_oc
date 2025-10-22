# VAE和UNet组件提取工具

本目录包含从Stable Diffusion XL模型文件中提取VAE和UNet组件的工具脚本。

## 脚本说明

### 1. `extract_wai_components.py` (推荐)
专门用于提取 `waiNSFWIllustrious_v140.safetensors` 模型的VAE和UNet组件的简化脚本。

**特点：**
- 针对特定模型优化
- 自动设置输入输出路径
- 友好的中文界面
- 显示详细的提取进度

**使用方法：**
```bash
cd prepare_tool
python extract_wai_components.py
```

### 2. `extract_vae_unet.py` (通用版)
通用的VAE和UNet提取工具，支持任意Stable Diffusion XL模型文件。

**特点：**
- 支持任意SDXL模型文件
- 灵活的命令行参数
- 可自定义输出目录
- 支持仅查看模型信息模式

**使用方法：**
```bash
# 基础用法
python extract_vae_unet.py ../models/waiNSFWIllustrious_v140.safetensors

# 指定输出目录
python extract_vae_unet.py ../models/waiNSFWIllustrious_v140.safetensors --output-dir ./my_components

# 仅查看模型信息
python extract_vae_unet.py ../models/waiNSFWIllustrious_v140.safetensors --info-only

# 查看帮助
python extract_vae_unet.py --help
```

## 输出文件

提取完成后，将生成以下文件：

```
models/extracted_components/
├── waiNSFWIllustrious_v140_vae.safetensors      # VAE权重文件
├── waiNSFWIllustrious_v140_vae_config.json      # VAE配置文件
├── waiNSFWIllustrious_v140_unet.safetensors     # UNet权重文件
└── waiNSFWIllustrious_v140_unet_config.json     # UNet配置文件
```

## 文件说明

- **VAE (变分自编码器)**: 负责在像素空间和潜在空间之间进行转换
- **UNet (去噪神经网络)**: 在潜在空间中执行去噪操作，是扩散模型的核心
- **配置文件**: 包含模型的架构参数，用于重新加载模型时使用

## 系统要求

- Python 3.8+
- PyTorch
- diffusers库
- safetensors库
- transformers库

## 使用场景

这些提取的组件可以用于：

1. **模型微调**: 单独对VAE或UNet进行微调
2. **模型组合**: 将不同模型的VAE和UNet进行组合
3. **模型分析**: 分析特定组件的参数和结构
4. **存储优化**: 节省存储空间，避免重复存储相同的组件
5. **推理优化**: 只加载需要的组件，减少内存占用

## 注意事项

1. **内存要求**: 加载完整模型需要大量内存，建议至少16GB RAM
2. **存储空间**: 提取的组件文件总大小约为原文件的80-90%
3. **精度保持**: 组件按原始精度保存（通常为float16），节省存储空间
4. **GPU内存**: 如果系统有GPU，脚本会在处理完成后清理GPU内存

## 故障排除

### 内存不足
如果遇到内存不足的错误：
- 关闭其他占用内存的程序
- 考虑使用内存更大的机器
- 模型已经以较低精度(float16)加载以节省内存

### 模型加载失败
- 确认模型文件完整且未损坏
- 检查diffusers库版本是否兼容
- 确认模型格式为safetensors

### 路径问题
- 确保脚本在正确的目录下运行
- 检查模型文件路径是否正确
- 确认有足够的磁盘空间用于输出文件
