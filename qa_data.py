"""Local spoken-QA inputs and a small, offline model fixture."""

import hashlib
import json
from pathlib import Path


def load_manifest(path):
    """Read UTF-8 JSON Lines and reject cross-split copies of the same recording."""
    path = Path(path)
    seen_ids, recordings = set(), {}
    rows = {"train": [], "validation": []}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON at column {exc.colno}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_no}: expected an object")
            for field in ("id", "audio", "question", "answer", "split"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"Line {line_no}: missing or empty {field}")
            if row["id"] in seen_ids:
                raise ValueError(f"Line {line_no}: duplicate id {row['id']!r}")
            seen_ids.add(row["id"])
            split = row["split"]
            if split not in rows:
                raise ValueError(f"Line {line_no}: use train or validation for split")
            audio = path.parent / row["audio"]
            digest = hashlib.sha256()
            try:
                with audio.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
            except (OSError, ValueError) as exc:
                reason = getattr(exc, "strerror", None) or str(exc)
                raise ValueError(f"Line {line_no}: {row['id']!r} cannot read {row['audio']}: {reason}") from exc
            previous = recordings.setdefault(digest.digest(), split)
            if previous != split:
                raise ValueError(f"Line {line_no}: same recording in train and validation")
            row["_manifest_audio"] = row["audio"]
            row["audio"] = audio
            row["_line_no"] = line_no
            rows[split].append(row)
    if not seen_ids:
        raise ValueError("Manifest is empty")
    return rows


def read_audio(path, target_rate):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    samples = samples.mean(axis=1)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    if rate != target_rate:
        samples = resample_poly(samples, target_rate, rate)
    return samples


def encode(model, samples, answer, question=None):
    import torch

    rate = model.speech_feature_extractor.sampling_rate
    features = model.speech_feature_extractor(samples, sampling_rate=rate, return_tensors="pt")
    parts = []
    with torch.no_grad():
        speech = model.speech_encoder_model(**features.to(model.device)).last_hidden_state
        parts.append({"type": "audio", "array": speech[0].cpu()})
        if question is not None:
            tokens = model.tokenizer(question, return_tensors="pt").to(model.device)
            text = model.nlp_encoder_model(
                input_ids=tokens.input_ids, attention_mask=tokens.attention_mask
            ).last_hidden_state
            parts.append({"type": "text", "array": text[0].cpu()})
    labels = model.tokenizer(answer, add_special_tokens=False).input_ids
    if model.tokenizer.eos_token_id is not None:
        labels.append(model.tokenizer.eos_token_id)
    return {"input_batch": parts, "length": len(samples), "labels": labels}


def read_example_audio(row, target_rate):
    """Attach manifest context to decoder errors in both checks and training."""
    try:
        return read_audio(row["audio"], target_rate)
    except (OSError, ValueError, RuntimeError) as exc:
        line = f"Line {row['_line_no']}: " if "_line_no" in row else ""
        label = row.get("id", "example")
        source = row.get("_manifest_audio", row["audio"])
        reason = getattr(exc, "error_string", None) or getattr(exc, "strerror", None)
        if not reason:
            reason = str(exc).removesuffix(f": {row['audio']}")
        raise ValueError(f"{line}{label!r} cannot decode {source}: {reason}") from exc


def encode_rows(model, rows):
    target = model.speech_feature_extractor.sampling_rate
    return [encode(model, read_example_audio(row, target), row["answer"], row["question"])
            for row in rows]


def tiny_models(root):
    """Create random Wav2Vec2 and BART checkpoints for a CPU smoke test."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        BartConfig, BartForConditionalGeneration, PreTrainedTokenizerFast,
        Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model,
    )

    speech = Path(root) / "speech"
    text = Path(root) / "text"
    config = Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        conv_dim=(8, 8, 8, 8), conv_stride=(5, 4, 4, 4), conv_kernel=(10, 8, 8, 8),
        num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2, mask_time_prob=0,
    )
    Wav2Vec2Model(config).save_pretrained(speech)
    Wav2Vec2FeatureExtractor(sampling_rate=16000).save_pretrained(speech)
    words = ["<pad>", "<s>", "</s>", "<unk>", "which", "tone", "low", "high", "a"]
    base = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    base.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(text)
    config = BartConfig(
        vocab_size=len(words), d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=2,
    )
    BartForConditionalGeneration(config).save_pretrained(text)
    return speech, text


def demo_manifest(root):
    import numpy as np
    import soundfile as sf

    path = Path(root) / "examples.jsonl"
    with path.open("w", encoding="utf8") as f:
        for i, (freq, split) in enumerate(((220, "train"), (660, "train"), (770, "validation"))):
            samples = 0.2 * np.sin(2 * np.pi * freq * np.arange(4000 + i * 800) / 16000)
            filename = f"tone-{i}.wav"
            sf.write(path.parent / filename, samples, 16000)
            row = dict(id=f"q{i}", split=split, audio=filename, question="which tone",
                       answer="a low tone" if freq < 500 else "high")
            f.write(json.dumps(row) + "\n")
    return path
