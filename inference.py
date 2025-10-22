"""
Qwen-SDXL Inference Script
基于 Qwen3 Embedding 的 SDXL 推理管道
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union, Dict, Any, Tuple
import json
import numpy as np
from PIL import Image
import safetensors.torch


class QwenEmbeddingAdapter(nn.Module):
    """
    Adapter layer to project Qwen3 embeddings to SDXL-compatible dimensions
    将 Qwen3 嵌入维度投影到 SDXL 兼容维度
    - Text embeddings: 1024 -> 2048 (for encoder_hidden_states)
    - Pooled embeddings: 1024 -> 1280 (for text_embeds in added_cond_kwargs)
    """
    def __init__(self, qwen_dim=1024, sdxl_text_dim=2048, sdxl_pooled_dim=1280):
        super().__init__()
        # Text embeddings projection (for encoder_hidden_states)
        self.text_projection = nn.Linear(qwen_dim, sdxl_text_dim)
        self.text_layer_norm = nn.LayerNorm(sdxl_text_dim)
        self.text_activation = nn.GELU()
        
        # Pooled embeddings MLP (for text_embeds in added_cond_kwargs)
        self.pooled_mlp = nn.Sequential(
            nn.Linear(qwen_dim, qwen_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(qwen_dim * 2, sdxl_pooled_dim),
            nn.LayerNorm(sdxl_pooled_dim)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        # Text projection initialization
        nn.init.xavier_uniform_(self.text_projection.weight)
        nn.init.zeros_(self.text_projection.bias)
        
        # Pooled MLP initialization
        for module in self.pooled_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
    def forward_text_embeddings(self, qwen_embeddings):
        """
        Project text embeddings for encoder_hidden_states
        Args:
            qwen_embeddings: tensor of shape [batch_size, seq_len, 1024]
        Returns:
            text_embeddings: tensor of shape [batch_size, seq_len, 2048]
        """
        projected = self.text_projection(qwen_embeddings)
        projected = self.text_activation(projected)
        return self.text_layer_norm(projected)
    
    def forward_pooled_embeddings(self, qwen_embeddings):
        """
        Project pooled embeddings for text_embeds (using MLP)
        Args:
            qwen_embeddings: tensor of shape [batch_size, 1024]
        Returns:
            pooled_embeddings: tensor of shape [batch_size, 1280]
        """
        return self.pooled_mlp(qwen_embeddings)


def load_qwen_model(model_path: str, device: str = "cuda"):
    """
    Load Qwen3 embedding model
    加载 Qwen3 嵌入模型
    """
    try:
        # from sentence_transformers import SentenceTransformer
        from sentence_transformers import QwenIllustriousSentenceTransformer
        model = QwenIllustriousSentenceTransformer(model_path)
        model.to(device)
        return model
    except ImportError:
        print("Warning: sentence-transformers not available. Using mock embeddings.")
        return None


def encode_text_with_qwen(
    qwen_model, 
    texts: List[str], 
    device: str = "cuda",
    max_length: int = 512,
    use_query_mode: bool = False
) -> torch.Tensor:
    """
    Encode text using Qwen3 model
    使用 Qwen3 模型编码文本
    Args:
        qwen_model: Qwen3 embedding model
        texts: List of text strings to encode
        device: Device to run on
        max_length: Maximum sequence length
        use_query_mode: Whether to use query prompt for better understanding
    """
    if qwen_model is None:
        # Mock embeddings for testing when sentence-transformers is not available
        batch_size = len(texts)
        return torch.randn(batch_size, 1024, device=device, dtype=torch.float32)
    
    with torch.no_grad():
        # Use query prompt for better text understanding when specified
        embeddings = qwen_model.encode(
            texts, 
            prompt_name="query" if use_query_mode else None,
            convert_to_tensor=True,
            max_length=max_length,
            device=device
        )
    
    return embeddings


def load_unet_from_safetensors(unet_path: str, config_path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """
    Load UNet from safetensors file
    从 safetensors 文件加载 UNet
    """
    try:
        from diffusers import UNet2DConditionModel
        
        # Load config
        with open(config_path, 'r') as f:
            unet_config = json.load(f)
        
        # Create UNet
        unet = UNet2DConditionModel.from_config(unet_config)
        
        # Load weights
        state_dict = safetensors.torch.load_file(unet_path)
        unet.load_state_dict(state_dict)
        unet.to(device, dtype)
        
        return unet
    except Exception as e:
        print(f"Error loading UNet: {e}")
        return None


def load_vae_from_safetensors(vae_path: str, config_path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """
    Load VAE from safetensors file
    从 safetensors 文件加载 VAE
    """
    try:
        from diffusers import AutoencoderKL
        
        # Load config
        with open(config_path, 'r') as f:
            vae_config = json.load(f)
        
        # Create VAE
        vae = AutoencoderKL.from_config(vae_config)
        
        # Load weights
        state_dict = safetensors.torch.load_file(vae_path)
        vae.load_state_dict(state_dict)
        vae.to(device, dtype)
        
        return vae
    except Exception as e:
        print(f"Error loading VAE: {e}")
        return None


def create_scheduler():
    """
    Create DDPM scheduler
    创建 DDPM 调度器
    """
    try:
        from diffusers import DDPMScheduler
        scheduler = DDPMScheduler.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="scheduler")
        return scheduler
    except Exception as e:
        print(f"Error creating scheduler: {e}")
        return None


class QwenSDXLInference:
    """
    Qwen-SDXL 推理管道
    使用 Qwen3 嵌入模型替代 CLIP 文本编码器的 SDXL 推理管道
    """
    
    def __init__(
        self,
        qwen_model_path: str = "models/Qwen3-Embedding-0.6B",
        unet_path: str = "models/extracted_components/waiNSFWIllustrious_v140_unet.safetensors",
        unet_config_path: str = "models/extracted_components/waiNSFWIllustrious_v140_unet_config.json",
        vae_path: str = "models/extracted_components/waiNSFWIllustrious_v140_vae.safetensors",
        vae_config_path: str = "models/extracted_components/waiNSFWIllustrious_v140_vae_config.json",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16
    ):
        self.device = device
        self.dtype = dtype
        self.vae_scale_factor = 8  # SDXL default
        
        print("🚀 初始化 Qwen-SDXL 推理管道...")
        
        # Load Qwen3 embedding model
        print("📝 加载 Qwen3 嵌入模型...")
        self.qwen_model = load_qwen_model(qwen_model_path, device)
        
        # Initialize adapter layer
        print("🔧 初始化适配器层...")
        self.adapter = QwenEmbeddingAdapter()
        self.adapter.to(device, dtype)
        
        # Load UNet
        print("🏗️ 加载 UNet 模型...")
        self.unet = load_unet_from_safetensors(unet_path, unet_config_path, device, dtype)
        
        # Load VAE
        print("🎨 加载 VAE 模型...")
        self.vae = load_vae_from_safetensors(vae_path, vae_config_path, device, dtype)
        
        # Initialize scheduler
        print("⏰ 创建调度器...")
        self.scheduler = create_scheduler()
        
        # Check if all components loaded successfully
        self.is_ready = all([
            self.adapter is not None,
            self.unet is not None, 
            self.vae is not None,
            self.scheduler is not None
        ])
        
        if self.is_ready:
            print("✅ 管道初始化完成！")
        else:
            print("❌ 管道初始化失败，某些组件加载失败")
    
    def encode_prompts(
        self,
        prompts: List[str],
        negative_prompts: Optional[List[str]] = None,
        do_classifier_free_guidance: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode prompts using Qwen3 + adapter
        使用 Qwen3 + 适配器编码提示词
        """
        batch_size = len(prompts)
        
        # Encode positive prompts for text embeddings (normal mode)
        qwen_text_embeddings = encode_text_with_qwen(
            self.qwen_model, prompts, self.device, use_query_mode=False
        )
        
        # Encode positive prompts for pooled embeddings (query mode)
        qwen_pooled_embeddings = encode_text_with_qwen(
            self.qwen_model, prompts, self.device, use_query_mode=True
        )

        # Add sequence dimension for text embeddings (CLIP uses 512 tokens for SDXL)
        seq_len = 512
        qwen_text_embeddings = qwen_text_embeddings.unsqueeze(1).expand(-1, seq_len, -1)  # [B, 512, 1024]

        # Project to SDXL dimensions
        prompt_embeds = self.adapter.forward_text_embeddings(qwen_text_embeddings.to(self.dtype))  # [B, 77, 2048]

        # Project pooled embeddings to 1280 dimensions
        pooled_prompt_embeds = self.adapter.forward_pooled_embeddings(qwen_pooled_embeddings.to(self.dtype))  # [B, 1280]
        
        # Handle negative prompts
        if do_classifier_free_guidance:
            if negative_prompts is None:
                negative_prompts = [""] * batch_size
            
            # Encode negative prompts for text embeddings (normal mode)
            negative_qwen_text_embeddings = encode_text_with_qwen(
                self.qwen_model, negative_prompts, self.device, use_query_mode=False
            )
            
            # Encode negative prompts for pooled embeddings (query mode)
            negative_qwen_pooled_embeddings = encode_text_with_qwen(
                self.qwen_model, negative_prompts, self.device, use_query_mode=True
            )
            
            negative_qwen_text_embeddings = negative_qwen_text_embeddings.unsqueeze(1).expand(-1, seq_len, -1)
            negative_prompt_embeds = self.adapter.forward_text_embeddings(negative_qwen_text_embeddings.to(self.dtype))
            negative_pooled_prompt_embeds = self.adapter.forward_pooled_embeddings(negative_qwen_pooled_embeddings.to(self.dtype))
            
            # Concatenate for classifier-free guidance
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
        
        return prompt_embeds, pooled_prompt_embeds
    
    def prepare_latents(
        self, 
        batch_size: int, 
        height: int, 
        width: int, 
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        Prepare initial latents
        准备初始潜在变量
        """
        if self.unet is None:
            # Mock latents for testing
            shape = (batch_size, 4, height // self.vae_scale_factor, width // self.vae_scale_factor)
            return torch.randn(shape, device=self.device, dtype=self.dtype)
        
        shape = (
            batch_size,
            self.unet.config.in_channels,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )
        
        try:
            from diffusers.utils import randn_tensor
            latents = randn_tensor(shape, generator=generator, device=self.device, dtype=self.dtype)
        except ImportError:
            latents = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)
        
        # Scale initial noise
        if self.scheduler is not None:
            latents = latents * self.scheduler.init_noise_sigma
        
        return latents
    
    def get_time_ids(
        self,
        height: int,
        width: int,
        original_size: Tuple[int, int],
        crops_coords_top_left: Tuple[int, int] = (0, 0),
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Get SDXL time IDs for micro-conditioning
        获取 SDXL 时间 ID 用于微调节
        """
        if target_size is None:
            target_size = (height, width)
        
        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        add_time_ids = torch.tensor([add_time_ids], dtype=self.dtype, device=self.device)
        
        return add_time_ids
    
    def _get_add_time_ids(
        self, original_size, crops_coords_top_left, target_size, dtype, text_encoder_projection_dim=None
    ):
        add_time_ids = list(original_size + crops_coords_top_left + target_size)

        passed_add_embed_dim = (
            self.unet.config.addition_time_embed_dim * len(add_time_ids) + text_encoder_projection_dim
        )
        expected_add_embed_dim = self.unet.add_embedding.linear_1.in_features

        if expected_add_embed_dim != passed_add_embed_dim:
            raise ValueError(
                f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
            )

        add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
        return add_time_ids
    
    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        generator: Optional[torch.Generator] = None,
        return_type: str = "pil"
    ) -> List[Image.Image]:
        """
        Generate images using Qwen-SDXL pipeline
        使用 Qwen-SDXL 管道生成图像
        """
        if not self.is_ready:
            print("❌ 管道未准备就绪，无法生成图像")
            return []
        
        # Prepare prompts
        if isinstance(prompt, str):
            prompt = [prompt]
        if isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt]
        
        batch_size = len(prompt)
        do_classifier_free_guidance = guidance_scale > 1.0
        
        print(f"🎯 开始生成 {batch_size} 张图像...")
        print(f"📏 尺寸: {width}x{height}")
        print(f"🔄 推理步数: {num_inference_steps}")
        print(f"🎚️ 引导强度: {guidance_scale}")
        
        # 1. Encode prompts
        print("📝 编码提示词...")
        prompt_embeds, pooled_prompt_embeds = self.encode_prompts(
            prompt, negative_prompt, do_classifier_free_guidance
        )
        
        # 2. Prepare timesteps
        print("⏰ 准备时间步...")
        if self.scheduler is not None:
            self.scheduler.set_timesteps(num_inference_steps, device=self.device)
            timesteps = self.scheduler.timesteps
        else:
            timesteps = torch.linspace(1000, 0, num_inference_steps, device=self.device)
        
        # 3. Prepare latents
        print("🌀 准备潜在变量...")
        latents = self.prepare_latents(batch_size, height, width, generator)
        
        # 4. Prepare time IDs
        original_size = (height, width)
        target_size = (height, width)
        add_time_ids = self.get_time_ids(height, width, original_size, target_size=target_size)
        
        if do_classifier_free_guidance:
            add_time_ids = add_time_ids.repeat(2, 1)
        add_time_ids = add_time_ids.repeat(batch_size, 1)
        
        # 5. Denoising loop
        print("🔄 开始去噪过程...")
        for i, t in enumerate(timesteps):
            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            
            if self.scheduler is not None:
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict noise
            if self.unet is not None:
                added_cond_kwargs = {
                    "text_embeds": pooled_prompt_embeds,
                    "time_ids": add_time_ids
                }
                
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]
                
                # Classifier-free guidance
                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                # Scheduler step
                if self.scheduler is not None:
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            
            if (i + 1) % 5 == 0:
                print(f"   步骤 {i+1}/{len(timesteps)} 完成")
        
        # 6. Decode latents
        print("🎨 解码生成图像...")
        if self.vae is not None:
            latents = latents / self.vae.config.scaling_factor
            images = self.vae.decode(latents, return_dict=False)[0]
        else:
            # Mock image generation for testing
            images = torch.randn(batch_size, 3, height, width, device=self.device)
        
        # 7. Convert to PIL images
        images = (images / 2 + 0.5).clamp(0, 1)
        images = images.cpu().permute(0, 2, 3, 1).float().numpy()
        
        if return_type == "pil":
            images = [Image.fromarray((img * 255).astype(np.uint8)) for img in images]
        
        print("✅ 图像生成完成！")
        return images


def test_qwen_sdxl_inference():
    """
    Test the Qwen-SDXL inference pipeline
    测试 Qwen-SDXL 推理管道
    """
    print("🧪 测试 Qwen-SDXL 推理管道")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = QwenSDXLInference(
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    )
    
    if not pipeline.is_ready:
        print("⚠️ 管道未准备就绪，使用模拟模式进行测试")
    
    # Test prompts
    test_prompts = [
        "A beautiful landscape with mountains and rivers, oil painting style",
        "A cute cat wearing a red hat, anime style, high quality",
    ]
    
    negative_prompt = "low quality, blurry, distorted, watermark"
    
    # Generate images
    for i, prompt in enumerate(test_prompts):
        print(f"\n🎨 生成测试图像 {i+1}")
        print(f"📝 提示词: {prompt}")
        
        # try:
        images = pipeline.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=512,  # 使用较小尺寸进行测试
            width=512,
            num_inference_steps=50,  # 较少步数用于快速测试
            guidance_scale=7.5,
        )
        
        if images:
            output_path = f"test_qwen_sdxl_{i+1}.png"
            images[0].save(output_path)
            print(f"💾 已保存: {output_path}")
        else:
            print("❌ 图像生成失败")
                
        # except Exception as e:
            
        #     print(f"❌ 生成过程中发生错误: {e}")
    
    print("\n🎉 测试完成！")


if __name__ == "__main__":
    test_qwen_sdxl_inference()
