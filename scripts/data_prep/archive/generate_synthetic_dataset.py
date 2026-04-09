import argparse
import json
import math
import os
import random
import ssl
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import certifi

from synthetic_data_utils import (
    build_seed_catalog,
    extract_json_object,
    load_bio_sentence_records,
    normalize_text,
    validate_record,
    write_jsonl,
)


PROMPT_VERSION = "v1"
DEFAULT_LANGUAGE_MIX = {"zh": 0.4, "en": 0.4, "mixed": 0.2}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="使用 Kimi 批量生成海事 NLU 合成数据。")
    parser.add_argument(
        "--existing-bio-path",
        type=Path,
        default=PROJECT_ROOT / "data/raw/multilingual_maritime_nlu.csv",
        help="现有 BIO 数据集，用于提取 intent、few-shot 示例和去重。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/generated/synthetic_kimi_raw.jsonl",
        help="原始合成样本输出路径。",
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/synthetic_kimi_rejected.jsonl",
        help="未通过校验的样本输出路径。",
    )
    parser.add_argument("--target-total", type=int, default=1000, help="目标句子总数。")
    parser.add_argument("--batch-size", type=int, default=8, help="每次请求期望生成的句子数。")
    parser.add_argument("--temperature", type=float, default=0.4, help="Kimi 采样温度。")
    parser.add_argument("--max-tokens", type=int, default=4096, help="单次请求最大输出 token。")
    parser.add_argument("--max-rounds", type=int, default=400, help="最多请求轮数，防止死循环。")
    parser.add_argument("--sleep-seconds", type=float, default=0.8, help="请求间隔秒数。")
    parser.add_argument(
        "--model",
        default=os.getenv("KIMI_MODEL") or "moonshot-v1-8k",
        help="Kimi 模型名。默认使用更适合结构化抽取的 moonshot-v1-8k。",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("KIMI_BASE_URL") or "https://api.moonshot.cn/v1",
        help="Kimi API Base URL。",
    )
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        help="自定义 CA 证书文件路径。适用于公司代理/抓包工具签发的证书。",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="跳过 TLS 证书校验，仅用于本地排障，不建议长期使用。",
    )
    parser.add_argument(
        "--language-mix",
        default="zh:0.4,en:0.4,mixed:0.2",
        help="语言比例，例如 zh:0.4,en:0.4,mixed:0.2。",
    )
    parser.add_argument(
        "--examples-per-intent",
        type=int,
        default=2,
        help="每个 prompt 注入的 few-shot 示例数量。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，保证词表示例和任务分配可复现。",
    )
    return parser.parse_args()


def parse_language_mix(raw: str):
    mix = {}
    for part in raw.split(","):
        language, ratio = part.split(":", maxsplit=1)
        mix[language.strip()] = float(ratio)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("language-mix 总和必须大于 0。")
    return {key: value / total for key, value in mix.items()}


def allocate_counts(total: int, buckets):
    if total <= 0:
        return {key: 0 for key in buckets}

    raw = {key: total * ratio for key, ratio in buckets.items()}
    counts = {key: int(math.floor(value)) for key, value in raw.items()}
    remainder = total - sum(counts.values())
    order = sorted(raw, key=lambda key: raw[key] - counts[key], reverse=True)

    for index in range(remainder):
        counts[order[index % len(order)]] += 1
    return counts


def build_generation_plan(intents, target_total, language_mix):
    per_intent = allocate_counts(target_total, {intent: 1 / len(intents) for intent in intents})
    plan = {}
    for intent, total in per_intent.items():
        plan[intent] = allocate_counts(total, language_mix)
    return plan


class KimiClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float,
        max_tokens: int,
        ssl_context: ssl.SSLContext,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ssl_context = ssl_context

    def create_samples(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120, context=self.ssl_context) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Kimi API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Kimi API 连接失败: {exc}") from exc

        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        return extract_json_object(content)


def select_seed_examples(seed_catalog, intent, limit):
    examples = seed_catalog["examples_by_intent"].get(intent, [])
    return examples[:limit]


def sample_lexicons(seed_catalog, rng):
    result = {}
    for entity_type, values in seed_catalog["lexicon_by_type"].items():
        if len(values) <= 10:
            result[entity_type] = values
            continue
        result[entity_type] = rng.sample(values, 10)
    return result


def build_messages(intent, language, batch_size, seed_catalog, allowed_entity_types, examples_per_intent, rng):
    examples = select_seed_examples(seed_catalog, intent, examples_per_intent)
    lexicons = sample_lexicons(seed_catalog, rng)

    system_prompt = (
        "你是海事通信 NLU 数据生成器。"
        "目标是生成可用于 intent classification 和 NER 的合成训练样本。"
        "只输出合法 JSON，不要输出解释、Markdown 或代码块。"
    )

    user_payload = {
        "task": "generate_maritime_nlu_samples",
        "target_intent": intent,
        "target_language": language,
        "sample_count": batch_size,
        "schema": {
            "samples": [
                {
                    "sentence": "海事指令原句",
                    "intent": intent,
                    "language": language,
                    "entities": [
                        {"text": "原句中的实体子串", "type": "vessel|location|area_type|action_modifier"}
                    ],
                }
            ]
        },
        "hard_rules": [
            "intent 必须完全等于 target_intent。",
            "language 必须完全等于 target_language。",
            "entities 里的 text 必须逐字出现在 sentence 中。",
            "不要生成完全重复的句子，不要照抄 few-shot 示例。",
            "句子必须是 VTS 或船舶对讲场景，避免泛化成普通聊天。",
            "只允许使用这些实体类型: " + ", ".join(allowed_entity_types),
            "单句只生成 0 到 3 个实体；如果该意图自然不需要实体，可以返回空列表。",
            "不要编造危险、违法、军事或敏感内容。",
        ],
        "style_guidance": [
            "中文样本控制在 12 到 35 个字符左右。",
            "英文样本控制在 6 到 22 个单词左右。",
            "mixed 样本必须同时含中文和英文。",
            "尽量覆盖请求、报告、确认、避让、等待、联系等海事调度表达。",
        ],
        "few_shot_examples": examples,
        "lexicon_candidates": lexicons,
    }

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_ssl_context(args):
    ca_bundle = (
        args.ca_bundle
        or os.getenv("KIMI_CA_BUNDLE")
        or os.getenv("REQUESTS_CA_BUNDLE")
        or os.getenv("SSL_CERT_FILE")
        or os.getenv("CURL_CA_BUNDLE")
    )
    insecure = args.insecure or os.getenv("KIMI_SKIP_SSL_VERIFY") == "1"

    if insecure:
        context = ssl._create_unverified_context()
        print(">>> TLS 证书校验已关闭，仅用于本地排障。<<<")
        return context

    if ca_bundle:
        ca_path = Path(ca_bundle).expanduser()
        if not ca_path.exists():
            raise SystemExit(f"指定的 CA bundle 不存在: {ca_path}")
        print(f">>> 使用自定义 CA bundle: {ca_path}")
        return ssl.create_default_context(cafile=str(ca_path))

    certifi_path = certifi.where()
    print(f">>> 使用 certifi CA bundle: {certifi_path}")
    return ssl.create_default_context(cafile=certifi_path)


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    api_key = os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 KIMI_API_KEY 或 MOONSHOT_API_KEY。")

    records = load_bio_sentence_records(args.existing_bio_path)
    intents = sorted({record["intent"] for record in records})
    if not intents:
        raise SystemExit(f"在 {args.existing_bio_path} 中没有找到任何 intent。")

    allowed_entity_types = sorted(
        {
            entity["type"]
            for record in records
            for entity in record["entities"]
        }
    )
    language_mix = parse_language_mix(args.language_mix)
    plan = build_generation_plan(intents, args.target_total, language_mix)
    seed_catalog = build_seed_catalog(records)
    client = KimiClient(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        ssl_context=build_ssl_context(args),
    )

    existing_sentences = {normalize_text(record["sentence"]) for record in records}
    accepted = []
    rejected = []
    counts = Counter()
    rounds = 0

    while sum(sum(language_counts.values()) for language_counts in plan.values()) > 0:
        rounds += 1
        if rounds > args.max_rounds:
            break

        next_task = max(
            (
                (intent, language, remaining)
                for intent, language_counts in plan.items()
                for language, remaining in language_counts.items()
                if remaining > 0
            ),
            key=lambda item: item[2],
        )
        intent, language, remaining = next_task
        batch_size = min(args.batch_size, remaining)

        messages = build_messages(
            intent=intent,
            language=language,
            batch_size=batch_size,
            seed_catalog=seed_catalog,
            allowed_entity_types=allowed_entity_types,
            examples_per_intent=args.examples_per_intent,
            rng=rng,
        )

        print(f"[round {rounds}] 请求生成 intent={intent} language={language} count={batch_size}")
        try:
            response = client.create_samples(messages)
        except Exception as exc:
            print(f"  请求失败: {exc}")
            time.sleep(args.sleep_seconds)
            continue

        raw_samples = response.get("samples", [])
        if not isinstance(raw_samples, list):
            print("  返回格式错误: 顶层缺少 samples 列表。")
            time.sleep(args.sleep_seconds)
            continue

        accepted_this_round = 0
        for sample in raw_samples:
            sample["generator_model"] = args.model
            sample["prompt_version"] = PROMPT_VERSION
            sample["source"] = "synthetic_kimi"
            clean_record, errors = validate_record(
                record=sample,
                allowed_intents=intents,
                allowed_entity_types=allowed_entity_types,
                existing_sentences=existing_sentences,
            )
            if clean_record["intent"] != intent:
                errors.append(f"intent 偏离目标批次: 期望 {intent}，实际 {clean_record['intent']}")
            if clean_record["language"] != language:
                errors.append(f"language 偏离目标批次: 期望 {language}，实际 {clean_record['language']}")
            if errors:
                rejected.append({"record": sample, "errors": errors})
                continue

            existing_sentences.add(normalize_text(clean_record["sentence"]))
            accepted.append(clean_record)
            counts[(intent, language)] += 1
            accepted_this_round += 1
            plan[intent][language] -= 1

            if plan[intent][language] <= 0:
                break

        print(f"  接收 {accepted_this_round} 条，累计 {len(accepted)} / {args.target_total}")
        time.sleep(args.sleep_seconds)

    write_jsonl(args.output, accepted)
    write_jsonl(args.rejected_output, rejected)

    print("\n--- 生成完成 ---")
    print(f"已接收样本: {len(accepted)}")
    print(f"已拒绝样本: {len(rejected)}")
    print(f"原始输出: {args.output}")
    print(f"拒绝输出: {args.rejected_output}")
    print("按意图/语言接收统计:")
    for intent in intents:
        for language in language_mix:
            value = counts[(intent, language)]
            if value:
                print(f"  {intent:<20} {language:<5} {value}")


if __name__ == "__main__":
    main()
