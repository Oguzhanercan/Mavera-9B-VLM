"""Prompt assembly, backbone loading, vision encoding and greedy generation for Mavera-9B-VLM."""
from collections import namedtuple
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

BASE = {"model": "BILGEM-AI/Bilge-9B-base", "revision": "80a1afcddd45b33cebad7924d3233316d33dde88"}
VISION = {"model": "google/siglip2-base-patch16-256", "revision": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"}
SYSTEM = ("Sen Türkçe ve İngilizce yanıt verebilen bir asistansın. Soruyu istenen biçimde, kısa ve doğru "
          "yanıtla. Görsel sorularda yalnızca görünen bilgilere dayan.")
Prompt = namedtuple("Prompt", ["prefix", "image_at"])


def prompt_parts(question):
    """Text before and after the visual prefix. The image is inserted right after the user header."""
    begin = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    end = f"{question.strip()}<|im_end|>\n<|im_start|>assistant\n"
    return begin, end


def encode(tokenizer, question):
    begin, end = prompt_parts(question)
    before = tokenizer.encode(begin, add_special_tokens=False)
    after = tokenizer.encode(end, add_special_tokens=False)
    return Prompt(before + after, len(before))


def _config_digest(model, revision):
    path = Path(model)
    if path.is_dir():
        return sha256((path / "config.json").read_bytes()).hexdigest()
    from huggingface_hub import hf_hub_download

    return sha256(Path(hf_hub_download(model, "config.json", revision=revision)).read_bytes()).hexdigest()


def load_backbone(adapter, base=BASE["model"], revision=BASE["revision"], expected_config_sha256=None):
    """Load Bilge-9B-base in NF4 with the Mavera LoRA adapter (the configuration used for every reported result)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    revision = None if Path(base).is_dir() else revision
    if expected_config_sha256 and _config_digest(base, revision) != expected_config_sha256:
        raise ValueError("The Bilge base configuration differs from the release backbone")
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        base, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=quantization)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.requires_grad_(False)
    return model.eval(), tokenizer


def pool_patches(patches, side):
    """Average-pool the native 16x16 SigLIP2 patch grid to side x side tokens (row-major)."""
    if patches.shape[1] != 256:
        raise ValueError("Expected native 16x16 SigLIP2 patches")
    if side == 16:
        return patches
    grid = patches.unflatten(1, (16, 16)).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(grid, (side, side)).flatten(2).transpose(1, 2).contiguous()


class VisionEncoder:
    """Frozen SigLIP2 Base/16 at 256 px; final-layer patch states, pooled to a spatial grid."""

    def __init__(self, side, config=VISION):
        from transformers import AutoImageProcessor, SiglipVisionModel

        self.side = side
        self.processor = AutoImageProcessor.from_pretrained(config["model"], revision=config["revision"])
        self.model = SiglipVisionModel.from_pretrained(
            config["model"], revision=config["revision"], dtype=torch.bfloat16,
            attn_implementation="sdpa").cuda().eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, images):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values
        visual = self.model(pixel_values=pixels.cuda().bfloat16()).last_hidden_state
        return pool_patches(visual, self.side)


@torch.inference_mode()
def generate(model, tokenizer, prompts, visual=None, budget=64):
    """Greedy decoding with left padding and explicit position IDs.

    The full sequence is re-encoded at every step (no KV cache). This is the exact decoding path used for
    all reported results; cached decoding was not validated for this release.
    """
    device = model.get_input_embeddings().weight.device
    width = max(len(item.prefix) for item in prompts)
    pads = [width - len(item.prefix) for item in prompts]
    ids = torch.tensor([[tokenizer.pad_token_id] * pad + item.prefix for item, pad in zip(prompts, pads)],
                       device=device)
    embeds = model.get_input_embeddings()(ids)
    mask = (torch.arange(width, device=device)[None] >= torch.tensor(pads, device=device)[:, None]).long()
    if visual is not None:
        offsets = [item.image_at + pad for item, pad in zip(prompts, pads)]
        embeds = torch.stack([torch.cat((emb[:at], val.to(emb.dtype), emb[at:]))
                              for emb, val, at in zip(embeds, visual, offsets)])
        mask = torch.stack([torch.cat((row[:at], row.new_ones(visual.shape[1]), row[at:]))
                            for row, at in zip(mask, offsets)])
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    generated = []
    for _ in range(budget):
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        logits = model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=1).logits[:, -1]
        token = torch.where(finished, tokenizer.pad_token_id, logits.argmax(-1))
        generated.append(token)
        finished |= token.eq(tokenizer.eos_token_id)
        if finished.all():
            break
        embeds = torch.cat((embeds, model.get_input_embeddings()(token[:, None])), dim=1)
        mask = torch.cat((mask, mask.new_ones((len(mask), 1))), dim=1)
    ids = torch.stack(generated, dim=1).tolist()
    return [{"text": text.strip(), "eos": tokenizer.eos_token_id in tokens,
             "new_tokens": (tokens.index(tokenizer.eos_token_id) + 1
                            if tokenizer.eos_token_id in tokens else len(tokens))}
            for text, tokens in zip(tokenizer.batch_decode(ids, skip_special_tokens=True), ids)]
