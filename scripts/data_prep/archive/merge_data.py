import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def merge_datasets():
    print("--- 开始合并中英文数据集 ---")

    zh_path = PROJECT_ROOT / 'data/raw/maritime_nlu.csv'
    en_path = PROJECT_ROOT / 'data/raw/combined_maritime_nlu.csv'

    df_zh = pd.read_csv(zh_path)
    df_en = pd.read_csv(en_path)

    print(f"中文数据: {len(df_zh)} 行标注")
    print(f"英文数据: {len(df_en)} 行标注")

    # 为了防止中英文的 sentence_id 重复（比如中文的第 1 句和英文的第 1 句冲突）
    # 我们把英文数据的 sentence_id 接在中文数据后面
    max_zh_id = df_zh['sentence_id'].max()
    df_en['sentence_id'] = df_en['sentence_id'] + max_zh_id + 1

    # 上下合并两张表
    df_merged = pd.concat([df_zh, df_en], ignore_index=True)

    # 保存为终极数据集
    output_path = PROJECT_ROOT / 'data/raw/multilingual_maritime_nlu.csv'
    df_merged.to_csv(output_path, index=False)

    print(f"--- 合并成功！总数据量: {len(df_merged)} 行 ---")
    print(f"多语言数据集已保存为: {output_path}")


if __name__ == '__main__':
    merge_datasets()
