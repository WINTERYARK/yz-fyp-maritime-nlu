"""
统一的海事 NLU 基础模型架构。
仅保留 v1 / v2 所需的基础联合模型。
"""
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel, PretrainedConfig
from safetensors.torch import load_file as load_safetensors


class MaritimeNLUConfig(PretrainedConfig):
    model_type = "maritime_nlu"

    def __init__(
        self,
        num_intent_labels=2,
        num_ner_labels=2,
        base_model_name="bert-base-multilingual-cased",
        intent_loss_weight=1.0,
        ner_loss_weight=1.0,
        intent_pooling="pooler",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_intent_labels = num_intent_labels
        self.num_ner_labels = num_ner_labels
        self.base_model_name = base_model_name
        self.intent_loss_weight = intent_loss_weight
        self.ner_loss_weight = ner_loss_weight
        self.intent_pooling = intent_pooling


class MaritimeNLUModel(PreTrainedModel):
    config_class = MaritimeNLUConfig

    def __init__(self, config):
        super().__init__(config)
        self.num_intent_labels = config.num_intent_labels
        self.num_ner_labels = config.num_ner_labels

        self.encoder = AutoModel.from_config(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob if hasattr(config, "hidden_dropout_prob") else 0.1)
        self.intent_pooling = getattr(config, "intent_pooling", "pooler")
        self.intent_attention = nn.Linear(config.hidden_size, 1) if self.intent_pooling == "attention" else None
        self.intent_classifier = nn.Linear(config.hidden_size, config.num_intent_labels)
        self.ner_classifier = nn.Linear(config.hidden_size, config.num_ner_labels)

        self.post_init()

    def _encode(self, input_ids=None, attention_mask=None, token_type_ids=None):
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and hasattr(self.config, "type_vocab_size") and self.config.type_vocab_size > 1:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)
        sequence_output = outputs[0]

        if self.intent_pooling == "attention":
            attn_scores = self.intent_attention(sequence_output).squeeze(-1)
            if attention_mask is not None:
                attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
            attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
            pooled_output = torch.sum(sequence_output * attn_weights, dim=1)
        else:
            pooled_output = outputs[1] if len(outputs) > 1 else sequence_output[:, 0, :]

        sequence_output = self.dropout(sequence_output)
        pooled_output = self.dropout(pooled_output)
        intent_logits = self.intent_classifier(pooled_output)
        ner_logits = self.ner_classifier(sequence_output)
        return pooled_output, intent_logits, ner_logits

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, intent_label=None, labels=None, **kwargs):
        _, intent_logits, ner_logits = self._encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        loss = None
        if intent_label is not None or labels is not None:
            loss = intent_logits.new_tensor(0.0)

            if intent_label is not None:
                intent_loss = nn.CrossEntropyLoss()(intent_logits.view(-1, self.num_intent_labels), intent_label.view(-1))
                loss = loss + getattr(self.config, "intent_loss_weight", 1.0) * intent_loss

            if labels is not None:
                loss_fct = nn.CrossEntropyLoss()
                active_loss = attention_mask.view(-1) == 1
                active_logits = ner_logits.view(-1, self.num_ner_labels)
                active_labels = torch.where(
                    active_loss, labels.view(-1), torch.tensor(loss_fct.ignore_index).type_as(labels)
                )
                ner_loss = loss_fct(active_logits, active_labels)
                loss = loss + getattr(self.config, "ner_loss_weight", 1.0) * ner_loss

        return {
            "loss": loss,
            "intent_logits": intent_logits,
            "ner_logits": ner_logits,
        }

    def get_encoder_layers(self):
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            return self.encoder.encoder.layer
        raise AttributeError("无法自动获取编码器层，请检查模型结构。")

    def apply_partial_unfreeze(self, top_n_layers=4):
        for param in self.encoder.parameters():
            param.requires_grad = False

        layers = self.get_encoder_layers()
        total_layers = len(layers)
        for i in range(total_layers - top_n_layers, total_layers):
            for param in layers[i].parameters():
                param.requires_grad = True

        if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
            for param in self.encoder.pooler.parameters():
                param.requires_grad = True

        for param in self.intent_classifier.parameters():
            param.requires_grad = True
        for param in self.ner_classifier.parameters():
            param.requires_grad = True
        if self.intent_attention is not None:
            for param in self.intent_attention.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f">>> 微调策略: 解冻最后 {top_n_layers} 层 | 可训练参数: {trainable:,} / {total:,} ({trainable/total*100:.1f}%) <<<")


def create_model_from_pretrained(pretrained_model_name, num_intent_labels, num_ner_labels, **config_overrides):
    base_config = AutoConfig.from_pretrained(pretrained_model_name)
    base_config.num_intent_labels = num_intent_labels
    base_config.num_ner_labels = num_ner_labels
    base_config.base_model_name = pretrained_model_name
    for key, value in config_overrides.items():
        setattr(base_config, key, value)

    model = MaritimeNLUModel(base_config)
    pretrained_encoder = AutoModel.from_pretrained(pretrained_model_name)
    missing, unexpected = model.encoder.load_state_dict(pretrained_encoder.state_dict(), strict=False)
    if missing:
        print(f"  [Model] 编码器缺失的权重 keys: {missing}")
    if unexpected:
        print(f"  [Model] 编码器多余的权重 keys: {unexpected}")
    print(f"  [Model] 成功加载预训练编码器: {pretrained_model_name}")
    return model, base_config


def load_finetuned_model(model_dir, pretrained_model_name, num_intent_labels, num_ner_labels, **config_overrides):
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if config_path.exists():
        base_config = AutoConfig.from_pretrained(str(model_dir))
        base_config.num_intent_labels = num_intent_labels
        base_config.num_ner_labels = num_ner_labels
        base_config.base_model_name = getattr(base_config, "base_model_name", pretrained_model_name)
        for key, value in config_overrides.items():
            setattr(base_config, key, value)
        model = MaritimeNLUModel(base_config)
    else:
        model, _ = create_model_from_pretrained(
            pretrained_model_name,
            num_intent_labels=num_intent_labels,
            num_ner_labels=num_ner_labels,
            **config_overrides,
        )

    safetensors_path = model_dir / "model.safetensors"
    pytorch_bin_path = model_dir / "pytorch_model.bin"
    if safetensors_path.exists():
        state_dict = load_safetensors(str(safetensors_path))
    elif pytorch_bin_path.exists():
        state_dict = torch.load(pytorch_bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"在 {model_dir} 中找不到模型权重文件。")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [Model] 加载 fine-tuned 权重时缺失 keys: {missing}")
    if unexpected:
        print(f"  [Model] 加载 fine-tuned 权重时多余 keys: {unexpected}")
    print(f"  [Model] 成功加载微调模型权重: {model_dir}")
    return model
