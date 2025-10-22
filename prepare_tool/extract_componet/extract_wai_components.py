#!/usr/bin/env python3
"""
专用脚本：提取waiNSFWIllustrious_v140.safetensors的VAE和UNet组件

这        unet_state_dict = {k: v.cpu() for k, v in unet.state_dict().items()}一个针对特定模型的简化版本的提取脚本。
"""

import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
import json

# 添加diffusers到Python路径
script_dir = Path(__file__).parent.absolute()
diffusers_src = script_dir.parent / "diffusers" / "src"
sys.path.insert(0, str(diffusers_src))

from diffusers import StableDiffusionXLPipeline


def main():
    # 设置路径
    base_dir = script_dir.parent.parent
    model_path = base_dir / "models" / "waiNSFWIllustrious_v140.safetensors"
    output_dir = base_dir / "models" / "extracted_components"
    
    # 检查模型文件
    if not model_path.exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print(f"📁 模型文件: {model_path}")
    print(f"📂 输出目录: {output_dir}")
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n🔄 正在加载Stable Diffusion XL模型...")
    print("   这可能需要几分钟时间，请耐心等待...")
    
    try:
        # 加载pipeline
        pipeline = StableDiffusionXLPipeline.from_single_file(
            str(model_path),
            torch_dtype=torch.float16,
            use_safetensors=True,
        )
        print("✅ 模型加载成功!")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 提取和保存VAE
    print("\n🎨 正在提取VAE (变分自编码器)...")
    try:
        vae = pipeline.vae
        vae_state_dict = {k: v.cpu() for k, v in vae.state_dict().items()}
        
        vae_path = output_dir / "waiNSFWIllustrious_v140_vae.safetensors"
        save_file(vae_state_dict, str(vae_path))
        print(f"✅ VAE已保存: {vae_path}")
        
        # 保存VAE配置
        vae_config_path = output_dir / "waiNSFWIllustrious_v140_vae_config.json"
        with open(vae_config_path, 'w', encoding='utf-8') as f:
            json.dump(vae.config, f, indent=2, ensure_ascii=False)
        print(f"✅ VAE配置已保存: {vae_config_path}")
        
        # 显示VAE信息
        total_params = sum(p.numel() for p in vae.parameters())
        print(f"   📊 VAE参数数量: {total_params:,}")
        
    except Exception as e:
        print(f"❌ VAE提取失败: {e}")
        return
    
    # 提取和保存UNet
    print("\n🧠 正在提取UNet (去噪神经网络)...")
    try:
        unet = pipeline.unet
        unet_state_dict = {k: v.cpu() for k, v in unet.state_dict().items()}
        
        unet_path = output_dir / "waiNSFWIllustrious_v140_unet.safetensors"
        save_file(unet_state_dict, str(unet_path))
        print(f"✅ UNet已保存: {unet_path}")
        
        # 保存UNet配置
        unet_config_path = output_dir / "waiNSFWIllustrious_v140_unet_config.json"
        with open(unet_config_path, 'w', encoding='utf-8') as f:
            json.dump(unet.config, f, indent=2, ensure_ascii=False)
        print(f"✅ UNet配置已保存: {unet_config_path}")
        
        # 显示UNet信息
        total_params = sum(p.numel() for p in unet.parameters())
        print(f"   📊 UNet参数数量: {total_params:,}")
        
    except Exception as e:
        print(f"❌ UNet提取失败: {e}")
        return
    
    # 清理内存
    del pipeline, vae, unet
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("\n🎉 提取完成! 生成的文件:")
    print(f"   📄 waiNSFWIllustrious_v140_vae.safetensors")
    print(f"   📄 waiNSFWIllustrious_v140_vae_config.json")
    print(f"   📄 waiNSFWIllustrious_v140_unet.safetensors")
    print(f"   📄 waiNSFWIllustrious_v140_unet_config.json")
    
    print(f"\n📂 所有文件保存在: {output_dir}")
    print("\n💡 使用提示:")
    print("   - VAE用于在像素空间和潜在空间之间转换")
    print("   - UNet用于在潜在空间中进行去噪")
    print("   - 配置文件包含了模型的架构参数")


if __name__ == "__main__":
    main()
