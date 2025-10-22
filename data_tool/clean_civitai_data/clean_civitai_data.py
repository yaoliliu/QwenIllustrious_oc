#!/usr/bin/env python3
"""
数据清洗脚本：去除civitai_image.csv中prompt和neg prompt都为空的行
"""

import pandas as pd
import os
import sys
from pathlib import Path

def clean_civitai_data(input_file, output_file=None):
    """
    清洗civitai数据，去除prompt和neg prompt都为空的行
    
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
        
        # 清洗前的统计
        empty_prompt_count = df['prompt'].isna().sum() + (df['prompt'] == '').sum()
        empty_neg_prompt_count = df['neg prompt'].isna().sum() + (df['neg prompt'] == '').sum()
        both_empty_count = ((df['prompt'].isna() | (df['prompt'] == '')) & 
                           (df['neg prompt'].isna() | (df['neg prompt'] == ''))).sum()
        
        print(f"\n清洗前统计:")
        print(f"- prompt为空的行数: {empty_prompt_count}")
        print(f"- neg prompt为空的行数: {empty_neg_prompt_count}")
        print(f"- prompt和neg prompt都为空的行数: {both_empty_count}")
        
        # 清洗数据：去除prompt和neg prompt都为空的行
        # 考虑空字符串和NaN值
        mask = ~((df['prompt'].isna() | (df['prompt'] == '')) & 
                (df['neg prompt'].isna() | (df['neg prompt'] == '')))
        
        cleaned_df = df[mask].copy()
        
        # 清洗后的统计
        print(f"\n清洗后统计:")
        print(f"- 保留的行数: {len(cleaned_df)}")
        print(f"- 删除的行数: {len(df) - len(cleaned_df)}")
        print(f"- 数据保留率: {len(cleaned_df)/len(df)*100:.2f}%")
        
        # 确定输出文件路径
        if output_file is None:
            output_file = input_file
            backup_file = input_file + '.backup'
            # 创建备份
            df.to_csv(backup_file, index=False)
            print(f"原始文件已备份到: {backup_file}")
        
        # 保存清洗后的数据
        cleaned_df.to_csv(output_file, index=False)
        print(f"清洗后的数据已保存到: {output_file}")
        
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
        print("  python clean_civitai_data.py")
        print("  python clean_civitai_data.py <input_file>")
        print("  python clean_civitai_data.py <input_file> <output_file>")
        return
    
    print("=" * 60)
    print("Civitai数据清洗工具")
    print("=" * 60)
    
    # 执行清洗
    success = clean_civitai_data(input_file, output_file)
    
    if success:
        print("\n✅ 数据清洗完成!")
    else:
        print("\n❌ 数据清洗失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()
