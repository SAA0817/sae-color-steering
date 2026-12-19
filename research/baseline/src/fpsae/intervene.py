"""Residual-preserving SAE edits on image-token residuals, applied inside the real model.

For an image-token residual h (column vector in R^d) at block L, a TopK SAE with input
scale s gives z = E(h / s) and h_hat = s (W_d z + b_d). A residual-preserving edit of
feature i replaces z_i by z'_i and writes

    h' = h + s W_d (z' - z) = h + s (z'_i - z_i) W_d[:, i],

so the reconstruction error h - h_hat is kept. The per-token edit norm is
s |z'_i - z_i| because decoder columns have unit norm.

Every edit is a function ``edit(h) -> delta`` on the (n_tokens, d) image-token block of one
image, computed from the live residual inside the forward pass. Tokens outside the
object mask get a zero delta. Arrays store tokens as rows.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    import torch

EditFn = Callable[["torch.Tensor"], "torch.Tensor"]

MASK_THRESHOLD = 0.5


def object_token_mask(coverage: np.ndarray, side: int, threshold: float = MASK_THRESHOLD) -> np.ndarray:
    """Boolean mask over merged image tokens mostly covered by the object on `side`.

    `coverage` is the collection's `merged_coverage`, shape (2, n_tokens), in the same raster
    order as the image tokens in the sequence.
    """
    mask = np.asarray(coverage[side]) >= threshold
    if not mask.any():
        raise ValueError(f"No token reaches coverage {threshold} for side {side}")
    return mask


def _sae_delta_z(sae, h: torch.Tensor, feature: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (z_i per token, scale s) for the live residual block h."""
    z = sae.encode_raw(h.float())
    return z[:, feature], sae.scale.float()


def _column(sae, feature: int) -> torch.Tensor:
    return sae.W_dec[:, feature].float()


def _apply(mask: torch.Tensor, coefficient: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """delta_t = mask_t * coefficient_t * direction for every token t."""
    return (mask.float() * coefficient)[:, None] * direction[None, :]


@dataclass(frozen=True)
class EditSpec:
    """Description of one edit; `build_edit` turns it into a function of the live residual.

    kind:
      identity     delta = 0 (path check)
      recon        delta = h_hat - h on masked tokens (replaces h by the SAE reconstruction)
      remove       z_i -> 0
      insert       z_i -> value (natural magnitude mu_c)
      direction    delta_t = r_t * unit vector `direction` on masked tokens. With `reference`
                   (a remove/insert spec), r_t is that edit's per-token norm on the live
                   residual, so the random-direction control touches the same tokens with the
                   same norms at natural and matched magnitude. Without it, r_t = `norm` on
                   every masked token (raw-concept positive control).
    For remove/insert, `norm` switches to the matched-edit-norm variant: every token whose
    natural edit is nonzero gets per-token edit norm `norm` with the natural sign.
    `nontarget` (remove/insert only) applies the same per-token norms and signs along the
    decoder column of that feature instead of the target's.
    """

    kind: str
    mask: np.ndarray
    feature: int | None = None
    value: float | None = None
    norm: float | None = None
    direction: np.ndarray | None = None
    nontarget: int | None = None
    reference: "EditSpec | None" = None


def build_edit(spec: EditSpec, sae=None) -> EditFn:
    """Return edit(h) -> delta for one image's (n_tokens, d) block."""
    import torch

    mask_np = np.asarray(spec.mask, dtype=bool)

    def mask_on(h: torch.Tensor) -> torch.Tensor:
        if h.shape[0] != mask_np.shape[0]:
            raise ValueError(f"Mask has {mask_np.shape[0]} tokens, residual block has {h.shape[0]}")
        return torch.as_tensor(mask_np, device=h.device)

    if spec.kind == "identity":
        return lambda h: torch.zeros_like(h, dtype=torch.float32)

    if spec.kind == "recon":
        def recon(h):
            h32 = h.float()
            delta = sae.decode_raw(sae.encode_raw(h32)) - h32
            return delta * mask_on(h)[:, None].float()
        return recon

    if spec.kind == "direction":
        if spec.direction is None or (spec.norm is None) == (spec.reference is None):
            raise ValueError("direction edits need `direction` and exactly one of `norm`, `reference`")
        unit = np.asarray(spec.direction, dtype=np.float64)
        unit = unit / np.linalg.norm(unit)
        if spec.reference is not None:
            if spec.reference.kind not in ("remove", "insert"):
                raise ValueError("`reference` must be a remove or insert spec")
            if not np.array_equal(np.asarray(spec.reference.mask, bool), mask_np):
                raise ValueError("`reference` must use the same token mask")
            reference = build_edit(spec.reference, sae)

        def along(h):
            u = torch.as_tensor(unit, dtype=torch.float32, device=h.device)
            if spec.reference is not None:
                coefficient = edit_norms(reference(h))
            else:
                coefficient = torch.full((h.shape[0],), float(spec.norm), device=h.device)
            return _apply(mask_on(h), coefficient, u)
        return along

    if spec.kind in ("remove", "insert"):
        if spec.feature is None or sae is None:
            raise ValueError("feature edits need `feature` and an SAE")
        if spec.kind == "insert" and spec.value is None:
            raise ValueError("insert needs `value`")

        def feature_edit(h):
            z_i, s = _sae_delta_z(sae, h, spec.feature)
            target = torch.zeros_like(z_i) if spec.kind == "remove" else torch.full_like(z_i, float(spec.value))
            dz = target - z_i                                  # natural change in code units
            if spec.norm is not None:                          # matched edit norm, natural sign;
                dz = torch.sign(dz) * (float(spec.norm) / s)   # tokens with dz = 0 stay unedited
            column = _column(sae, spec.nontarget if spec.nontarget is not None else spec.feature)
            return _apply(mask_on(h), s * dz, column)
        return feature_edit

    raise ValueError(f"Unknown edit kind: {spec.kind}")


def edit_norms(delta: torch.Tensor) -> torch.Tensor:
    """Per-token L2 norms of an edit block."""
    return delta.float().norm(dim=-1)


@contextmanager
def image_token_edit(model, layer: int, edit: EditFn, image_token_id: int):
    """Add edit(h) to the image tokens at the output of decoder block `layer`.

    Works for every forward pass inside the context (prefix scoring and teacher-forced
    multi-token candidates alike) because the image-token positions are read from each
    call's input_ids. Every row of a batch must contain one image with the same token count.
    """
    language_model = model.model.language_model
    state = {"mask": None}

    def capture_ids(module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        state["mask"] = None if input_ids is None else input_ids == image_token_id

    def add_edit(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        mask = state["mask"]
        if mask is None:
            raise RuntimeError("image_token_edit saw no input_ids for this forward pass")
        hidden = hidden.clone()
        for row in range(hidden.shape[0]):
            h = hidden[row, mask[row]]
            delta = edit(h)
            hidden[row, mask[row]] = (h.float() + delta).to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handles = [
        model.model.register_forward_pre_hook(capture_ids, with_kwargs=True),
        language_model.layers[layer].register_forward_hook(add_edit),
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def color_margin(log_probs: dict[str, float], color: str) -> float:
    """m_c = log p(c) - logsumexp over the other candidate colors."""
    others = np.array([v for k, v in log_probs.items() if k != color], dtype=np.float64)
    top = others.max()
    return float(log_probs[color] - (top + np.log(np.exp(others - top).sum())))
