from __future__ import annotations

import pytest
import torch
import comfy.nested_tensor

from ComfyUI_H3_Continuum_Join.driving_audio import (
    apply_driving_audio,
    apply_exact_audio,
    encode_driving_audio,
    prepare_driving_audio_source,
)
from ComfyUI_H3_Continuum_Join.v3.driving_nodes import H3ContinuumSamplerV39


def _latent(audio_t=20, noise_mask=None):
    video = torch.zeros((1, 4, 6, 2, 2))
    audio = torch.zeros((1, 32, 2, audio_t))
    latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}
    if noise_mask is not None:
        latent["noise_mask"] = noise_mask
    return latent


def _track(length=100):
    return torch.arange(1, length + 1, dtype=torch.float32).expand(1, 32, 2, length).clone()


def _streams(latent):
    return latent["samples"].unbind(), latent["noise_mask"].unbind()


@pytest.mark.parametrize("source_frame,start", [(0, 0), (1, 2), (2, 3), (3, 5)])
def test_writes_the_track_at_the_chunk_position_and_locks_it(source_frame, start):
    result = apply_exact_audio(_latent(), _track(), source_frame=source_frame, fps=24)
    (video, audio), (video_mask, audio_mask) = _streams(result)
    assert audio[0, 0, 0].tolist() == list(range(start + 1, start + 21))
    assert torch.count_nonzero(audio_mask) == 0
    assert torch.all(video_mask == 1) and torch.count_nonzero(video) == 0


def test_steps_past_the_end_of_the_track_stay_generated():
    result = apply_exact_audio(_latent(), _track(8), source_frame=0, fps=24)
    (_, audio), (_, audio_mask) = _streams(result)
    assert audio_mask[0, 0, 0].tolist() == [0] * 8 + [1] * 12
    assert torch.count_nonzero(audio[..., 8:]) == 0


def test_a_track_that_ends_before_the_chunk_changes_nothing():
    latent = _latent()
    assert apply_exact_audio(latent, _track(8), source_frame=240, fps=24) is latent
    assert apply_exact_audio(latent, None, source_frame=0, fps=24) is latent


def test_a_track_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="audio latent"):
        apply_exact_audio(_latent(), torch.zeros((1, 16, 2, 40)), source_frame=0, fps=24)


def test_existing_masks_are_kept_and_inputs_are_not_mutated():
    video_mask = torch.ones((1, 1, 6, 2, 2))
    video_mask[:, :, :2] = 0
    audio_mask = torch.ones((1, 1, 2, 20))
    audio_mask[..., :4] = 0
    latent = _latent(noise_mask=comfy.nested_tensor.NestedTensor((video_mask, audio_mask)))
    result = apply_exact_audio(latent, _track(10), source_frame=0, fps=24)
    (_, audio), (new_video_mask, new_audio_mask) = _streams(result)
    assert torch.equal(new_video_mask, video_mask)
    assert new_audio_mask[0, 0, 0].tolist() == [0] * 10 + [1] * 10
    assert audio[0, 0, 0, :4].tolist() == [1, 2, 3, 4]
    assert audio_mask[0, 0, 0].tolist() == [0] * 4 + [1] * 16
    assert torch.count_nonzero(latent["samples"].unbind()[1]) == 0


class _VAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        return torch.ones((1, 32, 2, 100))


def _source(**kwargs):
    audio = {"waveform": torch.zeros((1, 2, 32000)), "sample_rate": 32000}
    return prepare_driving_audio_source(audio, _VAE(), target_frames=48, fps=24, **kwargs)


def test_guide_identity_is_unchanged_and_exact_has_its_own():
    guide, exact = _source(), _source(exact=True)
    assert guide.exact is False and "driving_audio_mode" not in guide.contract
    assert exact.exact is True and exact.contract["driving_audio_mode"] == "exact"
    assert exact.combined_hash != guide.combined_hash


def _apply(source):
    assets = encode_driving_audio(source, _VAE())
    conditioning = [["tokens", {}]]
    latent = _latent()
    return latent, conditioning, apply_driving_audio(
        assets, conditioning, latent, cumulative_retained_before=0, total_frames=12, trim_frames=0, fps=24
    )


def test_guide_mode_attaches_a_keyframe_and_leaves_the_latent_alone():
    latent, _, (conditioning, result) = _apply(_source())
    assert result is latent
    assert "minimax_keyframes" in conditioning[0][1]


def test_exact_mode_locks_the_latent_and_attaches_no_guide():
    _, before, (conditioning, result) = _apply(_source(exact=True))
    assert conditioning is before
    assert torch.count_nonzero(result["noise_mask"].unbind()[1]) == 0


def test_the_public_sampler_offers_the_mode_last_and_off():
    optional = H3ContinuumSamplerV39.INPUT_TYPES()["optional"]
    assert list(optional)[-1] == "driving_audio_mode"
    assert optional["driving_audio_mode"][0] == ["guide", "exact"]
    assert optional["driving_audio_mode"][1]["default"] == "guide"
