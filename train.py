"""Train Data2QA on local spoken questions, or use the speech transcription baseline."""

import argparse
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from qa_data import demo_manifest, encode, encode_rows, load_manifest, read_audio, read_example_audio, tiny_models


def parse_args(args):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--qa-jsonl", type=Path, help="Local audio, question and answer manifest")
    source.add_argument("--dataset", type=str, help="Hugging Face speech-to-text dataset (ASR)")
    source.add_argument("--demo", action="store_true", help="One offline step with random tiny models")
    parser.add_argument("--check", action="store_true", help="Inspect --qa-jsonl without loading models")
    parser.add_argument("--max_new_tokens", default=64, type=int, help="Generation limit for evaluation")
    parser.add_argument("--output_dir", help="Training checkpoints (default: data2qa-run)")
    parser.add_argument("--speech_model_config", type=str)
    parser.add_argument("--nlp_model_config", type=str)
    parser.add_argument("--cv_model_config", type=str)
    parser.add_argument("--cache", action='store_true')
    parser.add_argument("--field", type=str)
    parser.add_argument("--train_split", type=str)
    parser.add_argument("--test_split", type=str)
    parser.add_argument("--notes", type=str)
    parser.add_argument("--grad_accum", default=3, type=int)
    parser.add_argument("--logging_steps", default=10, type=int)
    parser.add_argument("--warmup_steps", default=0, type=int)
    parser.add_argument("--unfreeze_warmup_steps", default=1000, type=int)
    parser.add_argument("--save_total_limit", default=2, type=int)
    parser.add_argument("--max_grad_norm", default=10, type=int)
    parser.add_argument("--worker", default=0, type=int)
    parser.add_argument("--batch", default=2, type=int)
    parser.add_argument("--epoch", default=1, type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--eval_step", default=None, type=int)
    parser.add_argument('--share_layer_ratio', default=0, type=float)
    parser.add_argument('--down_scale', default=8, type=int)
    parser.add_argument('--weighted_sum', action='store_true')
    parser.add_argument('--fixed_parameters', action='store_true')
    parser.add_argument('--fixed_except', nargs='+',
                        default=["layer_norm", "encoder_attn", 'enc_to_dec_proj', 'length_adapter',
                                 "layernorm_embedding", 'attention', 'encoder'])
    parser.add_argument("--fp16", action='store_true')
    parser.add_argument("--wandb", action='store_true')

    parsed = parser.parse_args(args)
    if parsed.check and not parsed.qa_jsonl:
        parser.error("--check needs --qa-jsonl FILE")
    if parsed.dataset:
        if not parsed.train_split or not parsed.test_split or parsed.train_split == parsed.test_split:
            parser.error("ASR requires distinct --train_split and --test_split")
    if not parsed.demo and not parsed.check and not (parsed.speech_model_config and parsed.nlp_model_config):
        parser.error("Specify --speech_model_config and --nlp_model_config")
    if parsed.max_new_tokens < 1:
        parser.error("--max_new_tokens must be positive")
    if min(parsed.batch, parsed.epoch, parsed.grad_accum) < 1:
        parser.error("Batch, epoch and gradient accumulation must be positive")
    return parsed


def collate(examples):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    labels = [torch.as_tensor(item["labels"], dtype=torch.long) for item in examples]
    return {
        "input_batch": [item["input_batch"] for item in examples],
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def check_manifest(path):
    rows = load_manifest(path)
    for split, examples in rows.items():
        print(f"{split}: {len(examples)}")
        for i, row in enumerate(examples):
            samples = read_example_audio(row, 16000)
            if i == 0:
                print(f"  {row['id']}: {len(samples)} mono samples at 16000 Hz + question -> answer")
    print("Checked audio and fields only. No models loaded.")
    if not all(rows.values()):
        print("For training, add at least one example to each split.")


def asr_data(args, model):
    from datasets import Audio, load_dataset

    def prepare(row):
        source = row["audio"]
        stream = io.BytesIO(source["bytes"]) if source.get("bytes") is not None else source["path"]
        audio = read_audio(stream, model.speech_feature_extractor.sampling_rate)
        transcript = row.get("text") or row.get("sentence")
        if not transcript:
            raise ValueError("ASR needs text or sentence transcripts")
        return encode(model, audio, transcript.lower())

    def build(split):
        ds = load_dataset(args.dataset, args.field, split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        return ds.map(prepare, remove_columns=ds.column_names, load_from_cache_file=args.cache)

    return build(args.train_split), build(args.test_split)


def train(args):
    rows = load_manifest(args.qa_jsonl) if args.qa_jsonl else None
    if rows and not all(rows.values()):
        raise ValueError("Training needs both train and validation examples. Use --check for one row.")
    import torch
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
    from data2qa import Data2QA

    output = Path(args.output_dir or "data2qa-run")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose a new --output_dir. {output} is not empty.")
    set_seed(42)
    model = Data2QA(
        speech_model_config=args.speech_model_config, nlp_model_config=args.nlp_model_config,
        cv_model_config=args.cv_model_config, share_layer_ratio=args.share_layer_ratio,
        device="cpu" if args.demo else None,
        down_scale_speech=args.down_scale, weighted_sum=args.weighted_sum,
        fixed_parameters=args.fixed_parameters, fixed_except=args.fixed_except,
    )
    if rows:
        train_ds = encode_rows(model, rows["train"])
        valid_ds = encode_rows(model, rows["validation"])
    else:
        train_ds, valid_ds = asr_data(args, model)
    print(f"Encoded {len(train_ds)} training and {len(valid_ds)} validation examples")

    def compute_metrics(pred):
        from jiwer import cer, wer

        def decode(batch):
            ids = [row[row != -100] for row in batch]
            return model.tokenizer.batch_decode(ids, skip_special_tokens=True)

        truth, predicted = decode(pred.label_ids), decode(pred.predictions)
        return {"cer": cer(truth, predicted), "wer": wer(truth, predicted)}

    class AnswerTrainer(Trainer):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            if prediction_loss_only:
                return super().prediction_step(model, inputs, True, ignore_keys)
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                outputs = model(**inputs, generate_tokens=args.max_new_tokens)
            return outputs["loss"].mean().detach(), outputs["logits"], inputs["labels"]

    strategy = "steps" if args.eval_step else "epoch"
    settings = TrainingArguments(
        # Keep Trainer and the precomputed features on the same backend.
        # MPS may abort the process during the Conv1d backward pass.
        use_cpu=not torch.cuda.is_available() or args.demo,
        dataloader_pin_memory=torch.cuda.is_available() and not args.demo,
        output_dir=str(output), disable_tqdm=args.demo,
        run_name=args.notes, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, eval_accumulation_steps=2, optim="adafactor",
        eval_strategy=strategy, save_strategy=strategy, load_best_model_at_end=True,
        eval_steps=args.eval_step, save_steps=args.eval_step or 700, logging_steps=args.logging_steps,
        max_grad_norm=args.max_grad_norm, learning_rate=args.lr or 5e-4, warmup_steps=args.warmup_steps,
        num_train_epochs=args.epoch, fp16=args.fp16, save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.worker, report_to="wandb" if args.wandb else "none",
        remove_unused_columns=False,
        # The wrapper exposes tied encoder and decoder parameters under several names.
        save_safetensors=False,
    )
    trainer = AnswerTrainer(
        model=model, args=settings, compute_metrics=None if args.demo else compute_metrics, train_dataset=train_ds,
        eval_dataset=valid_ds, data_collator=collate, processing_class=model.tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=20)],
    )
    trainer.train()


def main(arg=None):
    args = parse_args(arg)
    try:
        if args.check:
            check_manifest(args.qa_jsonl)
        elif args.demo:
            import torch
            torch.manual_seed(42)
            with TemporaryDirectory() as folder:
                args.qa_jsonl = demo_manifest(folder)
                args.speech_model_config, args.nlp_model_config = map(str, tiny_models(folder))
                args.batch, args.epoch, args.grad_accum, args.eval_step = 2, 1, 1, 1
                args.worker, args.warmup_steps, args.logging_steps = 0, 0, 1
                args.wandb, args.fp16, args.cv_model_config = False, False, None
                args.output_dir = str(Path(folder) / "output")
                train(args)
                print("Offline demo complete. Random weights and tones test the pipeline only.")
        else:
            train(args)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Data2QA: {exc}") from exc


if __name__ == "__main__":
    main()
