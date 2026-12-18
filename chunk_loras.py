"""Per-chunk LoRA stacks.

The sampler node activates a plan for the duration of one run; the sequence loop
asks it for each chunk's model and Run Storage asks it for each chunk's identity.
With no plan active every function leaves today's behaviour untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from typing import Any

_ACTIVE: ContextVar["ChunkLoraPlan | None"] = ContextVar("h3_continuum_chunk_loras", default=None)


@dataclass(frozen=True)
class ChunkLoraPlan:
    chunks: int
    stacks: dict[int, tuple[tuple[str, float], ...]]
    paths: dict[str, str]
    hashes: dict[str, str]

    def stack(self, chunk: int) -> tuple[tuple[str, float], ...]:
        return self.stacks.get(int(chunk), ())

    def contracts(self) -> list[list[dict[str, Any]]]:
        return [
            [
                {"name": name, "strength": strength, "sha256": self.hashes[name]}
                for name, strength in self.stack(chunk)
            ]
            for chunk in range(1, self.chunks + 1)
        ]


def _resolve_path(name: str) -> str | None:
    import folder_paths

    return folder_paths.get_full_path("loras", name)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_plan(text: str, *, chunks: int) -> ChunkLoraPlan | None:
    """Parse `chunk: file:strength` lines and resolve every file before any work."""
    stacks: dict[int, list[tuple[str, float]]] = {}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, separator, rest = line.partition(":")
        name, _, strength = rest.strip().rpartition(":")
        if not separator or not head.strip().isdigit() or not name.strip():
            raise ValueError(f"chunk_loras: expected 'chunk: file:strength', got '{line}'")
        chunk = int(head)
        if not 1 <= chunk <= int(chunks):
            raise ValueError(f"chunk_loras: chunk {chunk} is outside this run of {chunks} chunks")
        try:
            value = float(strength)
        except ValueError:
            raise ValueError(f"chunk_loras: strength '{strength}' is not a number in '{line}'") from None
        stacks.setdefault(chunk, []).append((name.strip(), value))
    if not stacks:
        return None

    paths: dict[str, str] = {}
    for stack in stacks.values():
        for name, _ in stack:
            path = _resolve_path(name)
            if not path:
                raise ValueError(f"chunk_loras: LoRA '{name}' is not in the loras folders")
            paths[name] = path
    return ChunkLoraPlan(
        chunks=int(chunks),
        stacks={chunk: tuple(stack) for chunk, stack in stacks.items()},
        paths=paths,
        hashes={name: _file_sha256(path) for name, path in paths.items()},
    )


@contextmanager
def active(plan: ChunkLoraPlan | None):
    token = _ACTIVE.set(plan)
    try:
        yield plan
    finally:
        _ACTIVE.reset(token)


def _apply(model: Any, path: str, strength: float) -> Any:
    import comfy.sd
    import comfy.utils

    weights = comfy.utils.load_torch_file(path, safe_load=True)
    patched, _ = comfy.sd.load_lora_for_models(model, None, weights, float(strength), 0.0)
    return patched


def model_for_chunk(model: Any, chunk: int, *merged: int) -> Any:
    """The model to sample with; `merged` lists other chunks sharing the same sample."""
    plan = _ACTIVE.get()
    if plan is None:
        return model
    stack = plan.stack(chunk)
    for other in merged:
        if plan.stack(other) != stack:
            raise ValueError(
                f"chunk_loras: chunks {chunk} and {other} are sampled together "
                "and need the same LoRA stack"
            )
    for name, strength in stack:
        model = _apply(model, plan.paths[name], strength)
    return model


def active_contracts() -> list[list[dict[str, Any]]]:
    plan = _ACTIVE.get()
    return [] if plan is None else plan.contracts()


def reusable_prefix(settings: dict[str, Any], *, limit: int) -> int:
    """How many saved chunks still match the active stacks."""
    # Run Storage already validated these chunks against their own contracts.
    if settings.get("run_storage_validated_prefix"):
        return limit
    saved = list(settings.get("chunk_lora_contracts") or [])
    current = active_contracts()
    for index in range(limit):
        before = saved[index] if index < len(saved) else []
        now = current[index] if index < len(current) else []
        if before != now:
            return index
    return limit


def report() -> str:
    plan = _ACTIVE.get()
    if plan is None:
        return ""
    parts = [
        f"chunk {chunk}: " + ", ".join(f"{name} {strength:g}" for name, strength in plan.stack(chunk))
        for chunk in sorted(plan.stacks)
    ]
    return "Chunk LoRAs: " + "; ".join(parts) + ". Second Pass does not apply them."
