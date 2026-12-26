import math
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer
from transformers import ViTImageProcessor, ViTModel, Wav2Vec2FeatureExtractor


def handle_decoder_input_none(decoder_config, batch=1, device='cpu'):
    return torch.tensor([[decoder_config.decoder_start_token_id]] * batch).to(device)


def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int):
    shifted_input_ids = input_ids.new_zeros(input_ids.shape)
    shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
    shifted_input_ids[:, 0] = decoder_start_token_id

    assert pad_token_id is not None, "self.model.config.pad_token_id has to be defined."
    # replace possible -100 values in labels by `pad_token_id`
    shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)
    return shifted_input_ids


class Data2QA(nn.Module):
    def __init__(self, speech_model_config, nlp_model_config, cv_model_config='google/vit-base-patch16-224-in21k',
                 share_layer_ratio=0.3,
                 down_scale_speech=8,
                 down_scale_nlp=4,
                 down_scale_cv=8,
                 weighted_sum=False,
                 fixed_parameters=False,
                 fixed_except=["layer_norm", "encoder_attn", 'enc_to_dec_proj', 'length_adapter',
                               "layernorm_embedding", 'attention', 'encoder'], **kwargs):
        super(Data2QA, self).__init__()

        self.device = torch.device(kwargs.pop("device", None) or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not 0 <= share_layer_ratio < 1:
            raise ValueError("share_layer_ratio must be in [0, 1)")
        for scale in (down_scale_speech, down_scale_nlp, down_scale_cv):
            if not isinstance(scale, int) or scale < 1 or scale & (scale - 1):
                raise ValueError("Downsampling factors must be positive powers of two")
        self.speech_model = AutoModel
        self.seq2seq_model = AutoModelForSeq2SeqLM.from_pretrained(nlp_model_config).to(self.device)
        self.nlp_encoder_model = self.seq2seq_model.base_model.encoder.to(self.device)
        self.decoder_model = self.seq2seq_model.base_model.decoder.to(self.device)
        self.speech_encoder_model = self.speech_model.from_pretrained(speech_model_config).to(self.device)
        self.cv_encoder_model = (
            ViTModel.from_pretrained(cv_model_config).to(self.device) if cv_model_config else None
        )
        self.speech_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(speech_model_config)
        self.cv_feature_extractor = ViTImageProcessor.from_pretrained(cv_model_config) if cv_model_config else None
        self.tokenizer = AutoTokenizer.from_pretrained(nlp_model_config)
        self.weighted_sum = weighted_sum
        num_nlp_encoder_layers = 0
        if hasattr(self.seq2seq_model.base_model.encoder, 'layers'):
            num_nlp_encoder_layers = len(self.seq2seq_model.base_model.encoder.layers)
        elif hasattr(self.seq2seq_model.base_model.encoder, 'block'):
            num_nlp_encoder_layers = len(self.seq2seq_model.base_model.encoder.block)
        speech_layers = self.speech_encoder_model.encoder.layers
        self.num_speech_encoder_layers = len(speech_layers) - int(len(speech_layers) * share_layer_ratio)
        self.speech_encoder_model.encoder.layers = speech_layers[:self.num_speech_encoder_layers]
        self.num_cv_encoder_layers = 0
        if self.cv_encoder_model is not None:
            layers = self.cv_encoder_model.encoder.layer
            self.num_cv_encoder_layers = len(layers) - int(len(layers) * share_layer_ratio)
            self.cv_encoder_model.encoder.layer = layers[:self.num_cv_encoder_layers]

        # length downscale - nlp
        self.downsize_nlp = down_scale_nlp
        self.downloop_nlp = int(math.log(self.downsize_nlp, 2))
        if self.downsize_nlp > 1:
            self.length_adapters_nlp = nn.Sequential(
                *[nn.Conv1d(in_channels=self.nlp_encoder_model.config.hidden_size,
                            out_channels=self.nlp_encoder_model.config.hidden_size,
                            kernel_size=2,
                            stride=2) for _ in range(self.downloop_nlp)]).to(self.device)
        else:
            self.length_adapters_nlp = nn.Sequential(nn.Identity()).to(self.device)

        # length downscale - speech
        self.downsize_speech = down_scale_speech
        self.downloop_speech = int(math.log(self.downsize_speech, 2))
        if self.downsize_speech > 1:
            self.length_adapters_speech = nn.Sequential(
                *[nn.Conv1d(in_channels=self.speech_encoder_model.config.hidden_size,
                            out_channels=self.speech_encoder_model.config.hidden_size,
                            kernel_size=2,
                            stride=2) for _ in range(self.downloop_speech)]).to(self.device)
        else:
            self.length_adapters_speech = nn.Sequential(nn.Identity()).to(self.device)

        # length downscale - cv
        self.downsize_cv = down_scale_cv
        self.downloop_cv = int(math.log(self.downsize_cv, 2))
        if self.cv_encoder_model is not None and self.downsize_cv > 1:
            self.length_adapters_cv = nn.Sequential(
                *[nn.Conv1d(in_channels=self.cv_encoder_model.config.hidden_size,
                            out_channels=self.cv_encoder_model.config.hidden_size,
                            kernel_size=2,
                            stride=2) for _ in range(self.downloop_cv)]).to(self.device)
        else:
            self.length_adapters_cv = nn.Sequential(nn.Identity()).to(self.device)

        self.weights_sum = nn.Parameter(torch.zeros(self.num_speech_encoder_layers + 1)).to(self.device)
        self.enc_to_dec_proj_speech = nn.Linear(self.speech_encoder_model.config.hidden_size,
                                                self.decoder_model.config.hidden_size).to(self.device)
        self.enc_to_dec_proj_nlp = nn.Linear(self.nlp_encoder_model.config.hidden_size,
                                             self.decoder_model.config.hidden_size).to(self.device)
        self.enc_to_dec_proj_cv = None
        if self.cv_encoder_model is not None:
            self.enc_to_dec_proj_cv = nn.Linear(
                self.cv_encoder_model.config.hidden_size, self.decoder_model.config.hidden_size
            ).to(self.device)
        self.custom_modules(**kwargs)
        for encoder in (self.speech_encoder_model, self.nlp_encoder_model, self.cv_encoder_model):
            if encoder is not None:
                encoder.eval()
                encoder.requires_grad_(False)

        list_no_grad = []
        list_grad = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                list_grad.append(name)
            else:
                list_no_grad.append(name)

        self.speech_encoder_layer = len(self.speech_encoder_model.encoder.layers)
        self.cv_encoder_layer = self.num_cv_encoder_layers
        self.nlp_encoder_layer = num_nlp_encoder_layers
        self.list_grad = list_grad
        self.list_no_grad = list_no_grad

    def custom_modules(self, **kwargs):
        return None

    def cal_loss(self, inputs_embeds, attention_mask=None, labels=None):
        output = self.seq2seq_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
        return output

    def _project(self, part):
        kind = part["type"]
        if kind == "audio":
            adapter, projection = self.length_adapters_speech, self.enc_to_dec_proj_speech
        elif kind == "text":
            adapter, projection = self.length_adapters_nlp, self.enc_to_dec_proj_nlp
        elif kind == "image" and self.enc_to_dec_proj_cv is not None:
            adapter, projection = self.length_adapters_cv, self.enc_to_dec_proj_cv
        else:
            raise ValueError(f"Unsupported or disabled input modality: {kind}")
        values = torch.as_tensor(part["array"], device=projection.weight.device, dtype=projection.weight.dtype)
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.ndim != 3 or values.size(0) != 1 or not values.size(1):
            raise ValueError(f"Expected one nonempty {kind} sequence per example")
        values = values.transpose(1, 2)
        # A one-word question can be shorter than the combined stride.
        for layer in adapter:
            if isinstance(layer, nn.Conv1d) and values.size(-1) < layer.kernel_size[0]:
                values = nn.functional.pad(values, (0, layer.kernel_size[0] - values.size(-1)))
            values = layer(values)
        # Keep the sequence dimension even when only one frame remains.
        return projection(values.transpose(1, 2)).squeeze(0)

    def prepare_inputs(self, input_batch):
        sequences = []
        for example in input_batch:
            if not example:
                raise ValueError("Every example needs an input sequence")
            sequences.append(torch.cat([self._project(part) for part in example], dim=0))
        if not sequences:
            raise ValueError("Empty input batch")
        embeddings = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        lengths = embeddings.new_tensor([len(seq) for seq in sequences], dtype=torch.long)
        mask = torch.arange(embeddings.size(1), device=embeddings.device) < lengths[:, None]
        return embeddings, mask.long()

    def forward(self, input_batch, labels=None, return_model_detail=False, generate_tokens=0):
        embeddings, mask = self.prepare_inputs(input_batch)
        outputs = self.cal_loss(inputs_embeds=embeddings, attention_mask=mask, labels=labels)
        if return_model_detail:
            return outputs
        if generate_tokens:
            # Evaluation must not use ground-truth answers as decoder prompts.
            predictions = self.seq2seq_model.generate(
                inputs_embeds=embeddings, attention_mask=mask, do_sample=False,
                max_new_tokens=generate_tokens,
            )
        else:
            predictions = torch.argmax(outputs["logits"], -1)
        result = {"logits": predictions}
        if "loss" in outputs:
            result["loss"] = outputs["loss"]
        return result
