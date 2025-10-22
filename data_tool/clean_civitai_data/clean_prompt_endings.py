#!/usr/bin/env python3
"""
数据清理脚本：移除prompt和neg prompt中末尾的"Show less"、"Show more"和"..."
"""

import pandas as pd
import os
import sys
import re
from pathlib import Path

def clean_prompt_endings(input_file, output_file=None):
    """
    清理prompt和neg prompt列，移除末尾的"Show less"、"Show more"和"..."
    
    Args:
        input_file (str): 输入CSV文件路径
        output_file (str, optional): 输出CSV文件路径，如果不指定则覆盖原文件
    """
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        return False
    
    try:
        # 读取CSV文件
        print(f"正在读取文件: {input_file}")
        df = pd.read_csv(input_file)
        
        print(f"原始数据行数: {len(df)}")
        print(f"原始数据列数: {len(df.columns)}")
        print(f"列名: {list(df.columns)}")
        
        # 检查是否存在必要的列
        if 'prompt' not in df.columns or 'neg prompt' not in df.columns:
            print("错误: CSV文件中缺少'prompt'或'neg prompt'列")
            return False
        
        # 定义清理函数
        def clean_text_endings(text):
            """清理文本末尾的特定后缀"""
            if pd.isna(text) or text == '':
                return text
            
            text = str(text).strip()
            
            # 移除末尾的"Show less"、"Show more"和"..."
            # 使用正则表达式匹配这些模式
            patterns = [
                r'Show\s+less\s*$',     # "Show less" (可能有空格)
                r'Show\s+more\s*$',     # "Show more" (可能有空格)
                r'\.{3,}\s*$',          # 三个或更多点 (...)
                r'…\s*$'                # 省略号字符
            ]
            
            for pattern in patterns:
                text = re.sub(pattern, '', text, flags=re.IGNORECASE)
                text = text.strip()
            
            return text
        
        # 统计清理前的情况
        prompt_show_less_before = df['prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show less')
        ).sum()
        
        prompt_show_more_before = df['prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show more')
        ).sum()
        
        prompt_dots_before = df['prompt'].apply(
            lambda x: pd.notna(x) and (str(x).strip().endswith('...') or str(x).strip().endswith('…'))
        ).sum()
        
        neg_prompt_show_less_before = df['neg prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show less')
        ).sum()
        
        neg_prompt_show_more_before = df['neg prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show more')
        ).sum()
        
        neg_prompt_dots_before = df['neg prompt'].apply(
            lambda x: pd.notna(x) and (str(x).strip().endswith('...') or str(x).strip().endswith('…'))
        ).sum()
        
        print(f"\n清理前统计:")
        print(f"Prompt列:")
        print(f"  - 以'Show less'结尾的行数: {prompt_show_less_before}")
        print(f"  - 以'Show more'结尾的行数: {prompt_show_more_before}")
        print(f"  - 以'...'或'…'结尾的行数: {prompt_dots_before}")
        print(f"Neg prompt列:")
        print(f"  - 以'Show less'结尾的行数: {neg_prompt_show_less_before}")
        print(f"  - 以'Show more'结尾的行数: {neg_prompt_show_more_before}")
        print(f"  - 以'...'或'…'结尾的行数: {neg_prompt_dots_before}")
        
        # 创建清理后的数据副本
        cleaned_df = df.copy()
        
        # 清理prompt列
        cleaned_df['prompt'] = cleaned_df['prompt'].apply(clean_text_endings)
        
        # 清理neg prompt列
        cleaned_df['neg prompt'] = cleaned_df['neg prompt'].apply(clean_text_endings)
        
        # 统计清理后的情况
        prompt_show_less_after = cleaned_df['prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show less')
        ).sum()
        
        prompt_show_more_after = cleaned_df['prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show more')
        ).sum()
        
        prompt_dots_after = cleaned_df['prompt'].apply(
            lambda x: pd.notna(x) and (str(x).strip().endswith('...') or str(x).strip().endswith('…'))
        ).sum()
        
        neg_prompt_show_less_after = cleaned_df['neg prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show less')
        ).sum()
        
        neg_prompt_show_more_after = cleaned_df['neg prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show more')
        ).sum()
        
        neg_prompt_dots_after = cleaned_df['neg prompt'].apply(
            lambda x: pd.notna(x) and (str(x).strip().endswith('...') or str(x).strip().endswith('…'))
        ).sum()
        
        print(f"\n清理后统计:")
        print(f"Prompt列:")
        print(f"  - 以'Show less'结尾的行数: {prompt_show_less_after}")
        print(f"  - 以'Show more'结尾的行数: {prompt_show_more_after}")
        print(f"  - 以'...'或'…'结尾的行数: {prompt_dots_after}")
        print(f"Neg prompt列:")
        print(f"  - 以'Show less'结尾的行数: {neg_prompt_show_less_after}")
        print(f"  - 以'Show more'结尾的行数: {neg_prompt_show_more_after}")
        print(f"  - 以'...'或'…'结尾的行数: {neg_prompt_dots_after}")
        
        # 计算清理的总数
        total_cleaned = (
            (prompt_show_less_before - prompt_show_less_after) +
            (prompt_show_more_before - prompt_show_more_after) +
            (prompt_dots_before - prompt_dots_after) +
            (neg_prompt_show_less_before - neg_prompt_show_less_after) +
            (neg_prompt_show_more_before - neg_prompt_show_more_after) +
            (neg_prompt_dots_before - neg_prompt_dots_after)
        )
        
        print(f"\n总共清理了 {total_cleaned} 个后缀")
        
        # 确定输出文件路径
        if output_file is None:
            output_file = input_file
            backup_file = input_file + '.backup'
            # 创建备份
            df.to_csv(backup_file, index=False)
            print(f"原始文件已备份到: {backup_file}")
        
        # 保存清理后的数据
        cleaned_df.to_csv(output_file, index=False)
        print(f"清理后的数据已保存到: {output_file}")
        
        # 展示一些清理的例子
        print(f"\n清理示例:")
        
        # 找出被清理的行的例子
        examples_shown = 0
        max_examples = 3
        
        for idx, row in df.iterrows():
            if examples_shown >= max_examples:
                break
                
            original_prompt = str(row['prompt']) if pd.notna(row['prompt']) else ''
            cleaned_prompt = str(cleaned_df.loc[idx, 'prompt']) if pd.notna(cleaned_df.loc[idx, 'prompt']) else ''
            
            original_neg_prompt = str(row['neg prompt']) if pd.notna(row['neg prompt']) else ''
            cleaned_neg_prompt = str(cleaned_df.loc[idx, 'neg prompt']) if pd.notna(cleaned_df.loc[idx, 'neg prompt']) else ''
            
            if original_prompt != cleaned_prompt or original_neg_prompt != cleaned_neg_prompt:
                examples_shown += 1
                print(f"\n示例 {examples_shown}:")
                
                if original_prompt != cleaned_prompt:
                    print(f"  Prompt原文末尾: ...{original_prompt[-50:]}")
                    print(f"  Prompt清理后末尾: ...{cleaned_prompt[-50:]}")
                
                if original_neg_prompt != cleaned_neg_prompt:
                    print(f"  Neg prompt原文末尾: ...{original_neg_prompt[-50:]}")
                    print(f"  Neg prompt清理后末尾: ...{cleaned_neg_prompt[-50:]}")
        
        return True
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        return False

def main():
    """主函数"""
    # 默认输入文件路径
    default_input = "/home/ubuntu/lyl/QwenIllustrious/civitai_image.csv"
    
    # 解析命令行参数
    if len(sys.argv) == 1:
        input_file = default_input
        output_file = None
    elif len(sys.argv) == 2:
        input_file = sys.argv[1]
        output_file = None
    elif len(sys.argv) == 3:
        input_file = sys.argv[1]
        output_file = sys.argv[2]
    else:
        print("使用方法:")
        print("  python clean_prompt_endings.py")
        print("  python clean_prompt_endings.py <input_file>")
        print("  python clean_prompt_endings.py <input_file> <output_file>")
        return
    
    print("=" * 60)
    print("Civitai数据清理工具 - 移除prompt末尾后缀")
    print("=" * 60)
    
    # 执行清理
    success = clean_prompt_endings(input_file, output_file)
    
    if success:
        print("\n✅ 数据清理完成!")
    else:
        print("\n❌ 数据清理失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()
