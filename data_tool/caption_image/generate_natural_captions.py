#!/usr/bin/env python3
"""
Natural Language Caption Generation Script
使用 Qwen-VL 对生成的图像进行自然语言描述，并更新metadata
"""

import os
import json
import gc
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from PIL import Image
import logging

# Configure logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('natural_caption_generation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

import torch
try:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
except ImportError:
    # 兼容不同的transformers版本
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as Qwen2VLForConditionalGeneration
        from transformers import AutoTokenizer, AutoProcessor
    except ImportError:
        logger.error("Failed to import Qwen2VL models. Please check your transformers version.")
        raise

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    logger.error("qwen_vl_utils not found. Please install qwen-vl-utils package.")
    raise

class NaturalCaptionGenerator:
    """使用 Qwen-VL 生成自然语言图像描述"""
    
    def __init__(self, model_name: str = "models/Qwen2.5-VL-7B-Instruct"):
        """
        初始化Qwen-VL模型
        
        Args:
            model_name: Qwen-VL模型路径
        """
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.load_model()
    
    def load_model(self):
        """加载Qwen-VL模型"""
        logger.info(f"Loading Qwen-VL model from {self.model_name}...")
        try:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            logger.info("Qwen-VL model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Qwen-VL model: {e}")
            raise
    
    def generate_caption(self, image_path: str, positive_prompt: str, negative_prompt: str) -> str:
        """
        根据图像和prompt生成自然语言描述
        
        Args:
            image_path: 图像文件路径
            positive_prompt: 正面提示词
            negative_prompt: 负面提示词
            
        Returns:
            自然语言描述文本
        """
        prompt = f"""You are an expert art critic and image analyst. Please analyze this AI-generated image and provide a natural language description.

The image was generated using these prompts:
Positive prompt: {positive_prompt}
Negative prompt: {negative_prompt}

Please provide a natural, flowing description of what you see in the image. Focus on:
1. The main subject(s) and their appearance
2. The setting/background
3. The artistic style and visual quality
4. The mood and atmosphere
5. Notable details and elements

Write your description as if you're describing the image to someone who cannot see it. Be descriptive but concise, using natural language rather than technical tags or keywords. Aim for 2-3 sentences that capture the essence of the image.

Example format: "A [description of main subject] [action/pose] in [setting]. The image features [notable visual elements] with [artistic style description]. The overall atmosphere is [mood description]."

Please respond with only the natural description, no additional formatting or explanations."""

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": prompt}
                    ],
                }
            ]
            
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=256, temperature=0.7)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            
            # 清理响应文本
            caption = response.strip()
            # 移除可能的引号
            if caption.startswith('"') and caption.endswith('"'):
                caption = caption[1:-1]
            
            logger.info(f"Generated caption for {image_path}: {caption}")
            return caption
            
        except Exception as e:
            logger.error(f"Error generating caption for {image_path}: {e}")
            return f"Failed to generate caption: {str(e)}"
    
    def clear_memory(self):
        """清理GPU内存"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        torch.cuda.empty_cache()
        gc.collect()

def process_metadata_files(
    metadata_dir: str = "illustrious_generated/metadata",
    images_dir: str = "illustrious_generated",
    model_name: str = "models/Qwen2.5-VL-7B-Instruct",
    skip_existing: bool = True,
    batch_size: int = 10
):
    """
    处理所有metadata文件，生成自然语言描述
    
    Args:
        metadata_dir: metadata文件目录
        images_dir: 图像文件目录  
        model_name: Qwen-VL模型路径
        skip_existing: 是否跳过已有natural_caption_data的文件
        batch_size: 每批处理的文件数量，用于内存管理
    """
    metadata_path = Path(metadata_dir)
    images_path = Path(images_dir)
    
    if not metadata_path.exists():
        logger.error(f"Metadata directory not found: {metadata_path}")
        return
    
    if not images_path.exists():
        logger.error(f"Images directory not found: {images_path}")
        return
    
    # 获取所有metadata文件
    metadata_files = list(metadata_path.glob("*.json"))
    logger.info(f"Found {len(metadata_files)} metadata files")
    
    if not metadata_files:
        logger.warning("No metadata files found")
        return
    
    # 初始化caption生成器
    caption_generator = NaturalCaptionGenerator(model_name)
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    try:
        for i, metadata_file in enumerate(metadata_files):
            try:
                # 读取metadata
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                # 检查是否已经有natural_caption_data
                if skip_existing and 'natural_caption_data' in metadata:
                    skipped_count += 1
                    logger.debug(f"Skipping {metadata_file.name} - already has natural_caption_data")
                    continue
                
                # 构建图像路径
                filename_hash = metadata.get('filename_hash')
                if not filename_hash:
                    logger.warning(f"No filename_hash in {metadata_file.name}")
                    error_count += 1
                    continue
                
                image_path = images_path / f"{filename_hash}.png"
                if not image_path.exists():
                    logger.warning(f"Image file not found: {image_path}")
                    error_count += 1
                    continue
                
                # 获取prompts
                original_prompt_data = metadata.get('original_prompt_data', {})
                positive_prompt = original_prompt_data.get('positive_prompt', '')
                negative_prompt = original_prompt_data.get('negative_prompt', '')
                
                if not positive_prompt:
                    logger.warning(f"No positive_prompt in {metadata_file.name}")
                    error_count += 1
                    continue
                
                # 生成自然语言描述
                logger.info(f"Processing {filename_hash} ({i+1}/{len(metadata_files)})")
                natural_caption = caption_generator.generate_caption(
                    str(image_path), positive_prompt, negative_prompt
                )
                
                # 添加natural_caption_data到metadata
                metadata['natural_caption_data'] = {
                    'natural_caption': natural_caption,
                    'generation_timestamp': time.time(),
                    'model_used': model_name,
                    'source_prompts': {
                        'positive_prompt': positive_prompt,
                        'negative_prompt': negative_prompt,
                        'multi_character_focus': original_prompt_data.get('multi_character_focus', False),
                        'generation_attempt': original_prompt_data.get('generation_attempt', 0),
                        'sample_sources': original_prompt_data.get('sample_sources', [])
                    }
                }
                
                # 保存更新后的metadata
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)
                
                processed_count += 1
                logger.info(f"Successfully processed {filename_hash}")
                
                # 每处理batch_size个文件后清理一次内存
                if (i + 1) % batch_size == 0:
                    logger.info(f"Processed {i + 1} files, clearing memory...")
                    torch.cuda.empty_cache()
                    gc.collect()
                    time.sleep(1)  # 短暂休息
                
            except Exception as e:
                logger.error(f"Error processing {metadata_file.name}: {e}")
                error_count += 1
                continue
    
    finally:
        # 清理资源
        caption_generator.clear_memory()
        logger.info(f"Processing completed. Processed: {processed_count}, Skipped: {skipped_count}, Errors: {error_count}")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate natural language captions for images using Qwen-VL")
    parser.add_argument("--metadata_dir", default="illustrious_generated/metadata", 
                       help="Directory containing metadata JSON files")
    parser.add_argument("--images_dir", default="illustrious_generated",
                       help="Directory containing image files")
    parser.add_argument("--model_name", default="models/Qwen2.5-VL-7B-Instruct",
                       help="Path to Qwen-VL model")
    parser.add_argument("--no_skip_existing", action="store_true",
                       help="Process all files, even those with existing captions")
    parser.add_argument("--batch_size", type=int, default=10,
                       help="Number of files to process before clearing memory")
    
    args = parser.parse_args()
    
    # 确保路径存在
    if not os.path.exists(args.metadata_dir):
        logger.error(f"Metadata directory does not exist: {args.metadata_dir}")
        return
    
    if not os.path.exists(args.images_dir):
        logger.error(f"Images directory does not exist: {args.images_dir}")
        return
    
    # 检查模型路径
    if not os.path.exists(args.model_name):
        logger.warning(f"Model path does not exist locally: {args.model_name}")
        logger.info("Will try to download from Hugging Face Hub")
    
    logger.info("Starting natural language caption generation...")
    logger.info(f"Metadata directory: {args.metadata_dir}")
    logger.info(f"Images directory: {args.images_dir}")
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Skip existing: {not args.no_skip_existing}")
    logger.info(f"Batch size: {args.batch_size}")
    
    process_metadata_files(
        metadata_dir=args.metadata_dir,
        images_dir=args.images_dir,
        model_name=args.model_name,
        skip_existing=not args.no_skip_existing,
        batch_size=args.batch_size
    )
    
    logger.info("Caption generation completed!")

if __name__ == "__main__":
    main()
