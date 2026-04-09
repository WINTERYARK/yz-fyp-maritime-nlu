import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_and_process_data(data_path: Path):
    """
    读取 CSV 数据并按句子进行聚合。
    返回: 聚合后的数据列表, 意图集合, 实体标签集合
    """
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path, encoding='utf-8')

    # 按 sentence_id 聚合数据
    # 取第一行的 sentence 和 intent（因为同一个句子的这些值是一样的）
    # 把 BIO_label 和 char 聚合成列表
    data_grouped = df.groupby('sentence_id').apply(lambda x: {
        'sentence': x['sentence'].iloc[0],
        'intent': x['intent'].iloc[0],
        'ner_tags': x['BIO_label'].tolist(),
        'chars': x['char'].tolist()  # 保留单字/字母列表供参考
    })

    processed_data = data_grouped.tolist()
    all_intents = set(df['intent'])
    all_ner_tags = set(df['BIO_label'])

    return processed_data, all_intents, all_ner_tags


class MaritimeDataset(Dataset):
    """PyTorch Dataset for Maritime NLU task (支持多语言动态对齐)."""

    def __init__(self, processed_data, tokenizer, intent2id, ner2id, max_len):
        self.data = processed_data
        self.tokenizer = tokenizer
        self.intent2id = intent2id
        self.ner2id = ner2id
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sentence = str(item['sentence'])  # 获取完整的句子字符串
        intent_label_str = item['intent']
        ner_labels_str = item['ner_tags']  # 字符级别的 BIO 标签列表

        # 1. 对完整句子进行 Tokenize，并开启 offset_mapping（核心超能力！）
        # 注意这里不要用 is_split_into_words=True 了
        encoding = self.tokenizer(
            sentence,
            return_offsets_mapping=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_len
        )

        # 提取 offset_mapping，必须从字典中 pop 掉 mapping，否则张量转换会报错
        offset_mapping = encoding.pop('offset_mapping')
        offset_starts = []
        offset_ends = []
        valid_token_mask = []

        # 2. 动态标签对齐 (Align labels)
        aligned_labels = []

        for i, (start_char, end_char) in enumerate(offset_mapping):
            start_char, end_char = offset_mapping[i]
            offset_starts.append(start_char)
            offset_ends.append(end_char)
            is_valid_token = int(start_char < end_char)
            valid_token_mask.append(is_valid_token)

            if not is_valid_token:
                # 特殊 Token ([CLS], [SEP], [PAD])，计算 Loss 时忽略
                aligned_labels.append(-100)
            else:
                # 用 token 起始字符位置对齐 BIO 标签，避免依赖 tokenizer 的 word_ids 语义
                # 安全检查：防止分词器处理特殊空白符时索引越界
                if start_char < len(ner_labels_str):
                    char_tag = ner_labels_str[start_char]  # 拿着位置去原标签列表里找对应的 BIO 标签
                    aligned_labels.append(self.ner2id[char_tag])
                else:
                    aligned_labels.append(-100)

        # 3. 转换为 PyTorch Tensors
        item_tensors = {key: torch.as_tensor(val) for key, val in encoding.items()}
        item_tensors['intent_label'] = torch.as_tensor(self.intent2id[intent_label_str])
        item_tensors['labels'] = torch.as_tensor(aligned_labels)
        item_tensors['offset_starts'] = torch.as_tensor(offset_starts)
        item_tensors['offset_ends'] = torch.as_tensor(offset_ends)
        item_tensors['valid_token_mask'] = torch.as_tensor(valid_token_mask)
        item_tensors['sample_index'] = torch.as_tensor(idx)

        return item_tensors


if __name__ == '__main__':
    # 简单的本地测试逻辑，用来验证对齐是否成功
    data_file_path = PROJECT_ROOT / 'data/training/original.csv'

    if not data_file_path.exists():
        print(f"Test file not found: {data_file_path}. Please check the path.")
    else:
        data, intent_labels, ner_labels = load_and_process_data(data_file_path)
        print(f"Successfully processed {len(data)} sentences.")

        intent2id = {label: i for i, label in enumerate(sorted(list(intent_labels)))}
        id2intent = {i: label for label, i in intent2id.items()}

        ner_labels_list = sorted(list(ner_labels))
        ner2id = {label: i for i, label in enumerate(ner_labels_list)}
        id2ner = {i: label for label, i in ner2id.items()}

        print("\n--- Testing Tokenizer Alignment ---")
        # 测试多语言模型的分词器
        MODEL_NAME = 'bert-base-multilingual-cased'
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

        dataset = MaritimeDataset(data, tokenizer, intent2id, ner2id, max_len=128)

        # 打印第一条数据来肉眼验证
        sample_item = dataset[0]
        tokens = tokenizer.convert_ids_to_tokens(sample_item['input_ids'])
        decoded_ner_ids = sample_item['labels'].tolist()

        print(f"\n{'Token':<15} | {'NER Label ID':<15} | NER Label")
        print("-" * 50)
        for token, ner_id in zip(tokens, decoded_ner_ids):
            if token not in ('[CLS]', '[SEP]', '[PAD]'):
                label_str = id2ner.get(ner_id, 'IGNORE (-100)') if ner_id != -100 else 'IGNORE (-100)'
                print(f"{token:<15} | {ner_id:<15} | {label_str}")
