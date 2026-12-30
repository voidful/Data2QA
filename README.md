# Data2QA

Train an encoder-decoder to answer a text question about an audio clip.
The speech and question encoders provide separate sequences. The answer
supplies the target labels. A separate transcription baseline is also available.

[Dependencies](requirements.txt) · [Training script](train.py)

## Try one step offline

Use a fresh Python environment. Tested with Python 3.12, PyTorch 2.10 and
Transformers 4.57.6.

```sh
python -m pip install -r requirements.txt
python train.py --demo
```

The demo generates three short tones and tiny random Wav2Vec2 and BART
models in a temporary directory. It trains on two examples, evaluates on
one and removes the temporary checkpoints. Expect `eval_loss` and
`Offline demo complete`. No model account, downloads or GPU are needed
after installation. This checks the pipeline only.

## Check one of your own questions

Create `qa.jsonl` as UTF-8, one JSON object per line. Put an actual audio
file at each relative path. For example, the first recording might be a
station announcement and the second a weather report.

```jsonl
{"id":"line-a","audio":"clips/announcement.wav","question":"列車會停在哪一站？","answer":"台北","split":"train"}
{"id":"line-b","audio":"clips/weather.flac","question":"明天會下雨嗎？","answer":"會","split":"validation"}
```

```sh
python train.py --qa-jsonl qa.jsonl --check
```

You can check a single row. Paths are relative to the manifest. This
command decodes every clip, mixes channels to mono and checks conversion
to 16 kHz without loading models. All five fields are required. IDs must
be unique. Byte-identical recordings in both splits are rejected, even
under different filenames. Separate speakers and re-encoded copies when
preparing your splits as the byte check cannot detect them.

## Train a small batch

Provide both splits and a new output directory. Use a local Wav2Vec2,
HuBERT or WavLM checkpoint with its feature extractor and a BART-style
sequence-to-sequence model with a tokenizer suitable for your language.

```sh
python train.py --qa-jsonl qa.jsonl \
  --speech_model_config /models/wavlm \
  --nlp_model_config /models/bart \
  --batch 2 --grad_accum 1 --epoch 1 --output_dir runs/first
```

The training script precomputes features in memory at the speech
extractor's sample rate. The speech and question encoders are frozen.
Short questions retain a time dimension and padding is masked. Validation
error rates compare generated answers with references, using up to
`--max_new_tokens` (default 64). WER splits on whitespace. For unsegmented
Chinese, inspect CER and individual answers. Neither measures semantic
equivalence. The script uses CUDA when available and otherwise CPU.
Checkpoints are written at each epoch or every `--eval_step N` steps.

## Transcription baseline

Use `--dataset` for a Hugging Face dataset with `audio` and `text` or
`sentence`. Here the transcript is the target and there is no question.
A remote dataset or model ID may download files. Supply distinct,
non-overlapping splits. Identical split names are rejected.

```sh
python train.py --dataset /data/my-audio-folder \
  --train_split train --test_split validation \
  --speech_model_config /models/wavlm --nlp_model_config /models/bart \
  --batch 2 --epoch 1 --output_dir runs/asr
```

Use `python -m unittest -v test_qa` for offline tests of manifest
validation, masking, label-independent generation and gradients.
