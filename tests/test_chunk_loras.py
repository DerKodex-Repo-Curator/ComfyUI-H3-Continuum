from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join import chunk_loras
from ComfyUI_H3_Continuum_Join.run_storage import build_sampling_contract
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v3.driving_nodes import H3ContinuumSamplerV39

# Reuse the Run Storage fakes; tests/ is not importable as a package.
_spec = importlib.util.spec_from_file_location(
    "_run_storage_fakes", Path(__file__).with_name("test_v31_run_storage.py")
)
_fakes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fakes)
_Clip, _Model, _Sampler, _VideoVAE = _fakes._Clip, _fakes._Model, _fakes._Sampler, _fakes._VideoVAE


@pytest.fixture
def loras(tmp_path, monkeypatch):
    for name in ("freeze.safetensors", "grow.safetensors"):
        (tmp_path / name).write_bytes(name.encode())

    def resolve(name):
        path = tmp_path / name
        return str(path) if path.exists() else None

    monkeypatch.setattr(chunk_loras, "_resolve_path", resolve)
    return tmp_path


def _plan(text, chunks=3):
    return chunk_loras.build_plan(text, chunks=chunks)


def test_empty_text_means_no_plan(loras):
    assert _plan("") is None
    assert _plan("  \n# only a comment\n") is None


def test_lines_are_grouped_by_chunk_in_order(loras):
    plan = _plan("2: freeze.safetensors:0.8\n# note\n2: grow.safetensors:1.0\n3: grow.safetensors:-0.5")
    assert plan.stack(1) == ()
    assert plan.stack(2) == (("freeze.safetensors", 0.8), ("grow.safetensors", 1.0))
    assert plan.stack(3) == (("grow.safetensors", -0.5),)


@pytest.mark.parametrize(
    "text,named",
    [
        ("freeze.safetensors:1", "freeze.safetensors:1"),
        ("4: freeze.safetensors:1", "4"),
        ("0: freeze.safetensors:1", "0"),
        ("1: freeze.safetensors:strong", "strong"),
        ("1: missing.safetensors:1", "missing.safetensors"),
    ],
)
def test_bad_lines_fail_and_name_the_value(loras, text, named):
    with pytest.raises(ValueError, match=named.replace(".", r"\.")):
        _plan(text)


def test_only_the_configured_chunk_gets_a_patched_model(loras, monkeypatch):
    applied = []
    monkeypatch.setattr(
        chunk_loras, "_apply", lambda model, path, strength: applied.append(strength) or f"{model}+{strength}"
    )
    plan = _plan("2: freeze.safetensors:0.8\n2: grow.safetensors:0.5")
    with chunk_loras.active(plan):
        assert chunk_loras.model_for_chunk("base", 1) == "base"
        assert chunk_loras.model_for_chunk("base", 2) == "base+0.8+0.5"
    assert chunk_loras.model_for_chunk("base", 2) == "base"
    assert applied == [0.8, 0.5]


def test_a_merged_group_with_different_stacks_is_refused(loras):
    plan = _plan("2: freeze.safetensors:1")
    with chunk_loras.active(plan):
        with pytest.raises(ValueError, match="2 and 3"):
            chunk_loras.model_for_chunk("base", 2, 3)


def _contract(parts):
    model, clip, video_vae = parts
    value, _, _ = build_sampling_contract(
        model=model, model_fingerprint_value="f" * 64, clip=clip, video_vae=video_vae,
        sampler=_Sampler(), sigmas=torch.tensor([1.0, 0.0]),
        prompt_plan={"chunks": 3, "hashes": ["1" * 64, "2" * 64, "3" * 64], "mode": "list"},
        width=96, height=64, chunk_seconds=5.0, continuity="Balanced", audio_continuity=True,
        base_seed=1, reroll_from_chunk=0, reroll_nonce=0, first_frame_hash="", last_frame_hash="",
        strict_compatibility=True,
    )
    return value


def test_identity_changes_only_from_the_chunk_that_has_a_stack(loras):
    parts = (_Model(), _Clip(), _VideoVAE())
    plain = _contract(parts)
    with chunk_loras.active(_plan("2: freeze.safetensors:1")):
        patched = _contract(parts)
    (loras / "freeze.safetensors").write_bytes(b"another file")
    with chunk_loras.active(_plan("2: freeze.safetensors:1")):
        replaced = _contract(parts)

    assert "chunk_lora_contracts" not in plain
    old, new = plain["chunk_contract_hashes"], patched["chunk_contract_hashes"]
    assert new[0] == old[0] and new[1] != old[1] and new[2] == old[2]
    assert replaced["chunk_contract_hashes"][1] != new[1]
    assert patched["global"] == plain["global"]
    assert patched["nonce_lineage_sha256"] != plain["nonce_lineage_sha256"]


def test_session_reuse_stops_where_the_stack_changed(loras):
    with chunk_loras.active(_plan("2: freeze.safetensors:1")):
        current = chunk_loras.active_contracts()
    assert chunk_loras.reusable_prefix({}, limit=3) == 3
    assert chunk_loras.reusable_prefix({"chunk_lora_contracts": current}, limit=3) == 0 + 1
    with chunk_loras.active(_plan("2: freeze.safetensors:1")):
        assert chunk_loras.reusable_prefix({"chunk_lora_contracts": current}, limit=3) == 3
        assert chunk_loras.reusable_prefix({}, limit=3) == 1
        assert chunk_loras.reusable_prefix({"run_storage_validated_prefix": True}, limit=3) == 3
    assert sequence.chunk_loras is chunk_loras


def test_the_public_sampler_offers_the_field_last_and_empty():
    optional = H3ContinuumSamplerV39.INPUT_TYPES()["optional"]
    assert list(optional)[-1] == "chunk_loras"
    assert optional["chunk_loras"][0] == "STRING"
    assert optional["chunk_loras"][1]["default"] == ""
    assert optional["chunk_loras"][1]["multiline"] is True


_harness_spec = importlib.util.spec_from_file_location(
    "_sequence_harness", Path(__file__).with_name("test_v38_review_execution_cap.py")
)
_harness = importlib.util.module_from_spec(_harness_spec)
_harness_spec.loader.exec_module(_harness)


def _sampled_stacks(monkeypatch, text, *, keyframes):
    """Run the real sequence loop and return the stack each sample was built from."""
    first = torch.zeros(1, 64, 96, 3) if keyframes else None
    last = torch.ones(1, 64, 96, 3) if keyframes else None
    runtime = _harness._install_fake_runtime(monkeypatch, first_frame=first, last_frame=last)
    used = []
    monkeypatch.setattr(
        chunk_loras,
        "_apply",
        lambda model, path, strength: SimpleNamespace(
            **{**vars(model), "stack": getattr(model, "stack", ()) + (strength,)}
        ),
    )
    monkeypatch.setattr(
        sequence,
        "clone_model_for_chunk",
        lambda model, **_kwargs: used.append(getattr(model, "stack", ())) or model,
    )
    with chunk_loras.active(_plan(text)):
        _harness._run_sequence(runtime, chunks=3, first_frame=first, last_frame=last)
    return used


def test_the_sequence_samples_each_chunk_with_its_own_stack(loras, monkeypatch):
    text = "2: freeze.safetensors:0.8\n3: grow.safetensors:0.5"
    assert _sampled_stacks(monkeypatch, text, keyframes=False) == [(), (0.8,), (0.5,)]


def test_the_terminal_pair_is_sampled_once_with_the_shared_stack(loras, monkeypatch):
    text = "2: freeze.safetensors:0.8\n3: freeze.safetensors:0.8"
    assert _sampled_stacks(monkeypatch, text, keyframes=True) == [(), (0.8,)]


def test_the_terminal_pair_refuses_different_stacks(loras, monkeypatch):
    with pytest.raises(ValueError, match="2 and 3"):
        _sampled_stacks(monkeypatch, "3: grow.safetensors:0.5", keyframes=True)
