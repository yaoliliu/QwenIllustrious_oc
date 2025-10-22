#!/usr/bin/env python3
"""
数据去重脚本：按link-href去重，优先保留prompt以"Show less"结尾的行
"""

import pandas as pd
import os
import sys
from pathlib import Path

def deduplicate_by_link_href(input_file, output_file=None):
    """
    按link-href去重，优先保留prompt以"Show less"结尾的行
    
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
        if 'link-href' not in df.columns or 'prompt' not in df.columns:
            print("错误: CSV文件中缺少'link-href'或'prompt'列")
            return False
        
        # 去重前的统计
        unique_links_before = df['link-href'].nunique()
        duplicate_count = len(df) - unique_links_before
        
        print(f"\n去重前统计:")
        print(f"- 总行数: {len(df)}")
        print(f"- 唯一link-href数量: {unique_links_before}")
        print(f"- 重复行数: {duplicate_count}")
        
        # 创建一个优先级列，用于排序
        # prompt以"Show less"结尾的行优先级为1，其他为2
        df['_priority'] = df['prompt'].apply(
            lambda x: 1 if pd.notna(x) and str(x).strip().endswith('Show less') else 2
        )
        
        # 按link-href分组，然后按优先级排序，保留每组的第一行
        # 首先按priority排序（1优先于2），然后按原始顺序排序（保持稳定性）
        df_sorted = df.sort_values(['link-href', '_priority'], kind='stable')
        
        # 按link-href去重，保留每组的第一行（即优先级最高的行）
        deduplicated_df = df_sorted.drop_duplicates(subset=['link-href'], keep='first')
        
        # 删除临时的优先级列
        deduplicated_df = deduplicated_df.drop('_priority', axis=1)
        
        # 按原始顺序重新排序（基于索引）
        deduplicated_df = deduplicated_df.sort_index()
        
        # 去重后的统计
        print(f"\n去重后统计:")
        print(f"- 保留的行数: {len(deduplicated_df)}")
        print(f"- 删除的行数: {len(df) - len(deduplicated_df)}")
        print(f"- 数据保留率: {len(deduplicated_df)/len(df)*100:.2f}%")
        print(f"- 唯一link-href数量: {deduplicated_df['link-href'].nunique()}")
        
        # 统计优先保留的"Show less"行数
        show_less_count = deduplicated_df['prompt'].apply(
            lambda x: pd.notna(x) and str(x).strip().endswith('Show less')
        ).sum()
        print(f"- 其中以'Show less'结尾的行数: {show_less_count}")
        
        # 确定输出文件路径
        if output_file is None:
            output_file = input_file
            backup_file = input_file + '.backup'
            # 创建备份
            df.to_csv(backup_file, index=False)
            print(f"原始文件已备份到: {backup_file}")
        
        # 保存去重后的数据
        deduplicated_df.to_csv(output_file, index=False)
        print(f"去重后的数据已保存到: {output_file}")
        
        # 展示一些去重的例子
        print(f"\n去重处理示例:")
        
        # 找出有重复的link-href
        duplicate_links = df[df.duplicated(subset=['link-href'], keep=False)]['link-href'].unique()
        
        if len(duplicate_links) > 0:
            # 展示前3个重复的例子
            for i, link in enumerate(duplicate_links[:3]):
                print(f"\n示例 {i+1}: {link}")
                original_rows = df[df['link-href'] == link]
                kept_row = deduplicated_df[deduplicated_df['link-href'] == link]
                
                print(f"  原始行数: {len(original_rows)}")
                print(f"  保留行的prompt结尾: {'Show less' if kept_row.iloc[0]['prompt'] and str(kept_row.iloc[0]['prompt']).strip().endswith('Show less') else '其他'}")
        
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
        print("  python deduplicate_by_link.py")
        print("  python deduplicate_by_link.py <input_file>")
        print("  python deduplicate_by_link.py <input_file> <output_file>")
        return
    
    print("=" * 60)
    print("Civitai数据去重工具 - 按link-href去重")
    print("=" * 60)
    
    # 执行去重
    success = deduplicate_by_link_href(input_file, output_file)
    
    if success:
        print("\n✅ 数据去重完成!")
    else:
        print("\n❌ 数据去重失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()
