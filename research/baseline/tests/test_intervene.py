"""Unit tests for residual-preserving edits and the image-token hook (no pretrained model).

Pure-NumPy helpers run unconditionally; PyTorch edit and hook tests run when `torch` is
installed and use an inline synthetic TopKSAE stub so no external CV modules are required.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from fpsae.intervene import (EditSpec, build_edit, color_margin, edit_norms,  # noqa: E402
                             image_token_edit, object_token_mask)

D, WIDTH, K, N_TOK, IMG = 16, 32, 4, 6, 99


class PureInterveneTests(unittest.TestCase):
    def test_mask_from_coverage(self):
        coverage = np.array([[0.9, 0.5, 0.49, 0], [0, 0, 0.6, 1]])
        np.testing.assert_array_equal(object_token_mask(coverage, 0), [True, True, False, False])
        with self.assertRaises(ValueError):
            object_token_mask(np.zeros((2, 4)), 1)

    def test_color_margin(self):
        lp = {"red": np.log(0.5), "blue": np.log(0.25), "green": np.log(0.25)}
        self.assertAlmostEqual(color_margin(lp, "red"), 0.0, places=6)


if torch is not None:
    class SyntheticTopKSAE(nn.Module):
        """Minimal TopKSAE interface stub (scale, W_dec, encode_raw, decode_raw)."""

        def __init__(self, d, width, k, scale=2.5):
            super().__init__()
            self.register_buffer("scale", torch.tensor(float(scale)))
            self.k = k
            w_enc = torch.randn(d, width)
            w_dec = torch.randn(d, width)
            w_dec = w_dec / w_dec.norm(dim=0, keepdim=True)
            self.W_enc = nn.Parameter(w_enc)
            self.b_enc = nn.Parameter(torch.zeros(width))
            self.W_dec = nn.Parameter(w_dec)
            self.b_dec = nn.Parameter(torch.zeros(d))

        def encode_raw(self, h):
            x = h.float() / self.scale - self.b_dec
            pre = torch.relu(x @ self.W_enc + self.b_enc)
            vals, idx = torch.topk(pre, self.k, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
            return z

        def decode_raw(self, z):
            return (z @ self.W_dec.T + self.b_dec) * self.scale

    def make_sae(seed=0):
        torch.manual_seed(seed)
        sae = SyntheticTopKSAE(D, WIDTH, K, scale=2.5)
        with torch.no_grad():
            sae.b_enc.uniform_(0.1, 0.3)
        return sae

    class Block(nn.Module):
        def forward(self, x):
            return (x * 1.0,)

    class Inner(nn.Module):
        """Stands in for Qwen2VLModel: embeds ids, runs blocks, exposes language_model.layers."""

        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(128, D)
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList([Block() for _ in range(3)])

        def forward(self, input_ids=None, **kwargs):
            x = self.embed(input_ids)
            for block in self.language_model.layers:
                x = block(x)[0]
            return x

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

        def forward(self, input_ids=None, **kwargs):
            return self.model(input_ids=input_ids)

    def ids(pad=0):
        row = [1] * pad + [5, IMG, IMG, IMG, IMG, IMG, IMG, 7, 8]
        return torch.tensor([row])


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class EditTests(unittest.TestCase):
    def setUp(self):
        self.sae = make_sae()
        torch.manual_seed(1)
        self.h = torch.randn(N_TOK, D) * 3
        self.mask = np.array([True, True, False, True, False, False])

    def active_feature(self):
        z = self.sae.encode_raw(self.h)
        return int(z[self.mask].ne(0).sum(0).argmax())

    def test_identity_is_zero(self):
        delta = build_edit(EditSpec("identity", self.mask))(self.h)
        self.assertEqual(float(delta.abs().max()), 0.0)

    def test_remove_matches_formula_and_keeps_error(self):
        i = self.active_feature()
        delta = build_edit(EditSpec("remove", self.mask, feature=i), self.sae)(self.h)
        z = self.sae.encode_raw(self.h)
        expected = -(self.sae.scale * z[:, i])[:, None] * self.sae.W_dec[:, i][None, :]
        expected[~torch.as_tensor(self.mask)] = 0
        torch.testing.assert_close(delta, expected)
        z_new = z.clone()
        z_new[torch.as_tensor(self.mask), i] = 0
        recon_change = self.sae.decode_raw(z_new) - self.sae.decode_raw(z)
        torch.testing.assert_close(delta, recon_change, atol=1e-5, rtol=1e-5)

    def test_edit_norm_is_scale_times_code_change(self):
        i = self.active_feature()
        delta = build_edit(EditSpec("remove", self.mask, feature=i), self.sae)(self.h)
        z = self.sae.encode_raw(self.h)
        torch.testing.assert_close(
            edit_norms(delta),
            (self.sae.scale * z[:, i].abs()) * torch.as_tensor(self.mask).float(),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_matched_norm(self):
        i = self.active_feature()
        delta = build_edit(EditSpec("insert", self.mask, feature=i, value=50.0, norm=1.7),
                           self.sae)(self.h)
        norms = edit_norms(delta)
        self.assertTrue(torch.allclose(norms[torch.as_tensor(self.mask)], torch.tensor(1.7),
                                       atol=1e-5))
        self.assertEqual(float(norms[~torch.as_tensor(self.mask)].max()), 0.0)

    def test_nontarget_uses_other_column_same_norms(self):
        i = self.active_feature()
        j = (i + 1) % WIDTH
        target = build_edit(EditSpec("remove", self.mask, feature=i, norm=2.0), self.sae)(self.h)
        other = build_edit(EditSpec("remove", self.mask, feature=i, norm=2.0, nontarget=j),
                           self.sae)(self.h)
        torch.testing.assert_close(edit_norms(target), edit_norms(other))
        row = int(np.flatnonzero(self.mask)[0])
        cosine = torch.nn.functional.cosine_similarity(other[row], self.sae.W_dec[:, j],
                                                       dim=0).abs()
        self.assertAlmostEqual(float(cosine), 1.0, places=5)

    def test_direction_edit(self):
        u = np.arange(D, dtype=float) + 1
        delta = build_edit(EditSpec("direction", self.mask, direction=u, norm=3.0))(self.h)
        self.assertTrue(torch.allclose(edit_norms(delta)[torch.as_tensor(self.mask)],
                                       torch.tensor(3.0)))

    def test_random_direction_copies_reference_norms(self):
        i = self.active_feature()
        u = np.random.default_rng(0).standard_normal(D)
        for norm in (None, 2.0):
            ref = EditSpec("remove", self.mask, feature=i, norm=norm)
            target = build_edit(ref, self.sae)(self.h)
            rand = build_edit(EditSpec("direction", self.mask, direction=u, reference=ref),
                              self.sae)(self.h)
            torch.testing.assert_close(edit_norms(rand), edit_norms(target), atol=1e-5, rtol=1e-5)

    def test_matched_remove_skips_inactive_tokens(self):
        z = self.sae.encode_raw(self.h)
        active = z[torch.as_tensor(self.mask)].ne(0)
        i = int(np.flatnonzero((active.any(0) & ~active.all(0)).numpy())[0])
        norms = edit_norms(build_edit(EditSpec("remove", self.mask, feature=i, norm=2.0),
                                      self.sae)(self.h))
        expected = 2.0 * (z[:, i].ne(0) & torch.as_tensor(self.mask)).float()
        torch.testing.assert_close(norms, expected, atol=1e-5, rtol=1e-5)

    def test_direction_needs_one_magnitude(self):
        i = self.active_feature()
        ref = EditSpec("remove", self.mask, feature=i)
        with self.assertRaises(ValueError):
            build_edit(EditSpec("direction", self.mask, direction=np.ones(D)))
        with self.assertRaises(ValueError):
            build_edit(EditSpec("direction", self.mask, direction=np.ones(D), norm=1.0,
                                reference=ref), self.sae)
        with self.assertRaises(ValueError):
            build_edit(EditSpec("direction", ~self.mask, direction=np.ones(D), reference=ref),
                       self.sae)

    def test_recon_replaces_masked_tokens(self):
        delta = build_edit(EditSpec("recon", self.mask), self.sae)(self.h)
        h_hat = self.sae.decode_raw(self.sae.encode_raw(self.h))
        torch.testing.assert_close((self.h + delta)[torch.as_tensor(self.mask)],
                                   h_hat[torch.as_tensor(self.mask)])
        torch.testing.assert_close((self.h + delta)[~torch.as_tensor(self.mask)],
                                   self.h[~torch.as_tensor(self.mask)])


@unittest.skipIf(torch is None, "optional torch dependency not installed")
class HookTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.model = Outer()

    def forward(self, input_ids):
        return self.model(input_ids=input_ids)

    def test_identity_hook_is_exact(self):
        base = self.forward(ids())
        edit = build_edit(EditSpec("identity", np.ones(N_TOK, bool)))
        with image_token_edit(self.model, 1, edit, IMG):
            edited = self.forward(ids())
        torch.testing.assert_close(base, edited, rtol=0, atol=0)

    def test_hook_touches_only_masked_image_tokens_even_with_padding(self):
        mask = np.array([False, True, True, False, False, False])
        u = np.ones(D)
        edit = build_edit(EditSpec("direction", mask, direction=u, norm=4.0))
        for pad in (0, 3):
            base = self.forward(ids(pad))
            with image_token_edit(self.model, 0, edit, IMG):
                edited = self.forward(ids(pad))
            changed = (edited - base).norm(dim=-1)[0]
            image_positions = torch.nonzero(ids(pad)[0] == IMG).flatten()
            expected = torch.zeros_like(changed)
            expected[image_positions[torch.as_tensor(mask)]] = 4.0
            torch.testing.assert_close(changed, expected, atol=1e-5, rtol=1e-5)

    def test_hook_removed_after_context(self):
        edit = build_edit(EditSpec("direction", np.ones(N_TOK, bool), direction=np.ones(D),
                                   norm=1.0))
        base = self.forward(ids())
        with image_token_edit(self.model, 0, edit, IMG):
            pass
        torch.testing.assert_close(base, self.forward(ids()))


if __name__ == "__main__":
    unittest.main()
