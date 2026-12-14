"""CPU-only checks of the inference interface (no model download)."""
import math

import torch

from mavera_vlm.model import Prompt, encode, generate, pool_patches
from mavera_vlm.projector import SpatialProjector


class CharTokenizer:
    eos_token_id, pad_token_id = 1, 2

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 50) for c in text]

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(chr(97 + (t % 26)) for t in row if t > 2) for row in ids]


def test_visual_tokens_follow_the_user_header():
    tokenizer = CharTokenizer()
    prompt = encode(tokenizer, "  Soru?  ")
    header = "<|im_start|>system\n"
    assert prompt.image_at > len(header)
    assert len(prompt.prefix) > prompt.image_at


def test_pooling_is_row_major_8x8():
    patches = torch.arange(256, dtype=torch.float32)[None, :, None].repeat(1, 1, 2)
    pooled = pool_patches(patches, 8)
    assert pooled.shape == (1, 64, 2)
    grid = torch.arange(256, dtype=torch.float32).view(16, 16)
    expected = grid.view(8, 2, 8, 2).mean((1, 3)).flatten()
    assert torch.allclose(pooled[0, :, 0], expected)


def test_projector_output_norm_matches_fixed_gain():
    projector = SpatialProjector(channels=12, hidden=64, side=2)
    target = 1.83
    with torch.no_grad():
        projector.norm.weight.fill_(target / math.sqrt(64))
        projector.norm.bias.zero_()
    out = projector(torch.randn(3, 4, 12))
    assert out.shape == (3, 4, 64) and out.dtype == torch.float32
    assert torch.allclose(out.norm(dim=-1), torch.full((3, 4), target), atol=1e-3)


def test_projector_state_dict_keys_match_release_weights():
    keys = set(SpatialProjector(768, 4096, 8).state_dict())
    assert keys == {"row", "col", "first.weight", "first.bias", "second.weight", "second.bias",
                    "norm.weight", "norm.bias"}


class EchoModel(torch.nn.Module):
    """Predicts token 7 twice, then EOS; records the last attention mask and positions."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(60, 4)
        self.calls = []

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, attention_mask, position_ids, use_cache, logits_to_keep):
        self.calls.append((attention_mask.clone(), position_ids.clone()))
        logits = torch.zeros(len(inputs_embeds), 1, 60)
        logits[:, -1, 7 if len(self.calls) < 3 else 1] = 1
        return type("Out", (), {"logits": logits})()


def test_generation_masks_left_padding_and_inserts_visual_tokens():
    model, tokenizer = EchoModel(), CharTokenizer()
    prompts = [Prompt([5, 6, 7, 8], 2), Prompt([5, 6], 1)]
    visual = torch.zeros(2, 3, 4)
    out = generate(model, tokenizer, prompts, visual=visual, budget=5)
    mask, positions = model.calls[0]
    assert mask.tolist() == [[1] * 7, [0, 0, 1, 1, 1, 1, 1]]
    assert positions[1].tolist() == [0, 0, 0, 1, 2, 3, 4]
    assert [o["eos"] for o in out] == [True, True] and out[0]["new_tokens"] == 3
