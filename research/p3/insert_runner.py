"""Shared P3 Insert implementation, no implicit launch and no ranking decisions."""
from pathlib import Path
import hashlib
import io
import json
import os
import time

HERE = Path(__file__).resolve().parent
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
REV = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
MATCH_SHA = "9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def atomic_json(path, value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    pending = path.with_suffix(".pending")
    require(not path.exists() and not pending.exists(), "Existing record/pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(path)


def candidate_specs(plan, color):
    mains = sorted({(r["seed"], r["feature"]) for r in plan["roles"] if r["color"] == color and r["feature"] is not None})
    controls = sorted({(r["seed"], r["nontarget"]) for r in plan["controls"] if r["color"] == color and r["nontarget"] is not None})
    records = [{"name": f"main_s{s}_f{f}", "kind": "main", "seed": s, "feature": f} for s, f in mains]
    records += [{"name": f"nontarget_s{s}_f{f}", "kind": "nontarget", "seed": s, "feature": f} for s, f in controls]
    require(len({r["name"] for r in records}) == len(records), "Duplicate conditions")
    return records


def execute(output, panel, expected_code_sha, expected_plan_sha, expected_manifest_sha, time_limit):
    import numpy as np
    import torch
    from PIL import Image
    from experiments.sae_analysis.sae import TopKSAE
    from experiments.visual_binding.model import Backend, visual_geometry
    from experiments.visual_binding.dataset import COLORS, SHAPES
    from fpsae.intervene import EditSpec, build_edit, image_token_edit, color_margin
    require(panel in ("pilot", "formal"), "Wrong panel")
    require(time_limit == (750 if panel == "pilot" else 10000), "Time budget")
    require(CODE_SHA == expected_code_sha, "Implementation SHA")
    require(sha(HERE / "candidate_plan.json") == expected_plan_sha, "Candidate plan SHA")
    manifest_path = HERE / "data" / panel / "manifest.json"
    require(sha(manifest_path) == expected_manifest_sha, "Manifest SHA")
    manifest = json.loads(manifest_path.read_text())
    plan = json.loads((HERE / "candidate_plan.json").read_text())
    require(len(plan["roles"]) == 360, "All major roles required")
    source = Path("/source/qwen2vl7b_seed20261115_g200_L6")
    matchpath = source / "matching/matching.json"
    require(sha(matchpath) == MATCH_SHA, "Matching SHA")
    matching = json.loads(matchpath.read_text())
    require(sha(HERE / "INPUT_LOCKS.json") == "aa86340d97a905b1fcefe85ccfbb085dea902aadc6d244287431c621439d9045", "Input locks SHA")
    locks = json.loads((HERE / "INPUT_LOCKS.json").read_text())["files"]
    for relative, mounted in [
        ("src/fpsae/intervene.py", "/opt/src/fpsae/intervene.py"),
        ("src/fpsae/shared/experiments/visual_binding/model.py", "/opt/shared/experiments/visual_binding/model.py"),
        ("src/fpsae/shared/experiments/visual_binding/dataset.py", "/opt/shared/experiments/visual_binding/dataset.py"),
        ("src/fpsae/shared/experiments/sae_analysis/sae.py", "/opt/shared/experiments/sae_analysis/sae.py")]:
        require(sha(Path(mounted)) == locks["sae-seed-consistency/" + relative], "Frozen implementation " + relative)
    from check_insert_record import validate_record
    checkpoints = {}
    for seed in (1, 2, 3):
        path = source / "saes" / f"sae_L6_w4096_k32_seed{seed}" / "sae.pt"
        checkpoints[str(seed)] = sha(path)
        require(checkpoints[str(seed)] == matching["sae_sha256"][str(seed)], "Checkpoint SHA")
    binding = {"implementation_sha256": CODE_SHA, "plan_sha256": expected_plan_sha,
               "manifest_sha256": expected_manifest_sha, "dataset_id": manifest["dataset_id"],
               "panel": panel, "checkpoints": checkpoints, "matching_sha256": MATCH_SHA,
               "selection_sha256": plan["selection_sha256"], "model_revision": REV,
               "audit_sha256": sha(HERE / "check_insert_record.py")}
    root = Path("/output/insert") / panel
    root.mkdir(parents=True, exist_ok=True)
    startpath = root / "first_start.json"
    begin = time.perf_counter()
    if startpath.exists():
        start = json.loads(startpath.read_text())
        require(start["binding"] == binding, "First-start binding")
        deadline = start["deadline_unix"]
    else:
        now = time.time()
        deadline = now + time_limit
        atomic_json(startpath, {"binding": binding, "first_start_unix": now, "deadline_unix": deadline})
        output.commit()
    def check_deadline():
        if time.time() >= deadline:
            raise TimeoutError("P3 cumulative deadline reached")
    check_deadline()
    torch.manual_seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    saes = {s: TopKSAE.from_checkpoint(source / "saes" / f"sae_L6_w4096_k32_seed{s}" / "sae.pt").to("cuda").eval() for s in (1, 2, 3)}
    backend = Backend.load(str(Path("/models/qwen2vl7b") / REV), REV, "cuda", "bfloat16", [6], 4, 448)
    torch.cuda.reset_peak_memory_stats()
    progress = []
    for group in manifest["groups"]:
        check_deadline()
        target = root / (group["group_id"] + ".json")
        if target.exists():
            previous = json.loads(target.read_text())
            require(previous["binding"] == binding and previous["group"] == group, "Existing group binding")
            validate_record(previous, plan, group, binding)
            progress.append({"group_id": group["group_id"], "sha256": sha(target), "resumed": True})
            continue
        group_start = time.perf_counter()
        side, color = group["edited_side"], group["concept"]
        original = next(r for r in group["scenes"] if r["variant"] == "base")
        recolor = next(r for r in group["scenes"] if r["variant"] == "target_recolor")
        def load_image(scene):
            path = HERE / "data" / scene["image"]
            require(sha(path) == scene["image_sha256"], "Image SHA")
            return Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
        base_image = load_image(original)
        r = float(matching["summary"][color]["matched_norm_r"]["insert"])
        def prepare(image):
            inputs = []
            for kind, ss in [("color", side), ("color", 1 - side), ("shape", side)]:
                position = ("left", "right")[ss]
                question = (f"What color is the object on the {position}?" if kind == "color" else f"What shape is on the {position}?") + " Answer with one word."
                inputs.append((kind, ss, backend.prepare(image, [question])))
            return inputs
        inputs = prepare(base_image)
        grid = inputs[0][2]["image_grid_thw"][0].detach().cpu().tolist()
        merge = int(backend.model.config.vision_config.spatial_merge_size)
        geometry = visual_geometry(grid, merge, 448, original["objects"], group["radius"])
        coverage = geometry["merged_coverage"]
        require(coverage.shape == (2, 256) and tuple(grid) == (1, 32, 32), "Geometry")
        mask = coverage[side] >= .5
        require(mask.any(), "Empty P3 insertion support")
        for _, _, inp in inputs:
            require(int((inp["input_ids"] == backend.model.config.image_token_id).sum()) == 256, "Image tokens")
            require(inp["image_grid_thw"][0].detach().cpu().tolist() == grid, "Three-question input grids differ")
        hook_question = [None]
        def score(question_inputs, edit=None):
            result = []
            for question_index, (kind, ss, inp) in enumerate(question_inputs):
                hook_question[0] = question_index
                if edit is None:
                    scored = backend.score(inp, list(COLORS) if kind == "color" else list(SHAPES))
                else:
                    with image_token_edit(backend.model, 6, edit, backend.model.config.image_token_id), torch.no_grad():
                        scored = backend.score(inp, list(COLORS) if kind == "color" else list(SHAPES))
                log_probs = dict(zip(scored["candidates"], scored["log_probs"]))
                require(all(np.isfinite(v) for v in log_probs.values()), "Nonfinite scores")
                readout = color if len(result) == 0 else original["objects"][ss][kind]
                result.append({"log_probs": log_probs, "candidates": scored["candidates"], "token_ids": scored["token_ids"],
                               "prediction": scored["prediction"], "margin": color_margin(log_probs, readout)})
            return result
        records = []
        baseline = score(inputs)
        records.append({"condition": "baseline", "kind": "baseline", "scores": baseline, "effect": [0., 0., 0.], "edit": {}})
        specs = [{"name": "identity", "kind": "identity", "seed": None, "feature": None}]
        specs += candidate_specs(plan, color)
        specs += [{"name": f"random{j}", "kind": "random", "random_index": j, "seed": None, "feature": None} for j in range(3)]
        for spec in specs:
            check_deadline()
            detail = {}
            if spec["kind"] == "identity":
                underlying = build_edit(EditSpec("identity", mask), None)
            else:
                if spec["kind"] == "random":
                    rng = np.random.default_rng([20261217, list(COLORS).index(color), spec["random_index"]])
                    direction = rng.standard_normal(3584)
                else:
                    direction = saes[spec["seed"]].W_dec[:, spec["feature"]].detach().float().cpu().numpy()
                    direction = direction / np.linalg.norm(direction)
                underlying = build_edit(EditSpec("direction", mask, norm=r, direction=direction), None)
            def edit(h):
                delta = underlying(h)
                require(tuple(h.shape) == (256, 3584) and bool(torch.isfinite(delta).all()), "Edit tensor")
                support = torch.as_tensor(mask, device=h.device)
                require(int(torch.count_nonzero(delta[~support])) == 0, "Write outside object")
                if spec["kind"] != "identity":
                    require(torch.allclose(delta[support].norm(dim=-1), torch.full((int(mask.sum()),), r, device=h.device), atol=1e-4, rtol=1e-4), "Per-token requested norm")
                    require(abs(float(delta.norm()) - r * np.sqrt(mask.sum())) < 1e-3, "Requested block norm")
                else:
                    require(int(torch.count_nonzero(delta)) == 0, "Identity nonzero")
                actual = (h.float() + delta).to(h.dtype).float() - h.float()
                require(bool(torch.isfinite(actual).all()), "Nonfinite actual BF16 write")
                outside = int(torch.count_nonzero(actual[~support]))
                require(outside == 0, "Actual BF16 write outside support")
                actual_norm = actual[support].norm(dim=-1)
                if not detail:
                    detail.update(positions=np.flatnonzero(mask).tolist(), requested_norm=delta.norm(dim=-1).tolist(),
                                  bf16_norm=actual.norm(dim=-1).tolist(), requested_block_norm=float(delta.norm()),
                                  bf16_block_norm=float(actual.norm()), outside_support_nonzero=0,
                                  hook_calls=0, hook_calls_by_question=[0, 0, 0],
                                  all_hook_actual_norm_min=float(actual_norm.min()),
                                  all_hook_actual_norm_max=float(actual_norm.max()),
                                  actual_outside_support_nonzero_max=0, all_actual_finite=True)
                detail["hook_calls"] += 1
                detail["hook_calls_by_question"][hook_question[0]] += 1
                detail["all_hook_actual_norm_min"] = min(detail["all_hook_actual_norm_min"], float(actual_norm.min()))
                detail["all_hook_actual_norm_max"] = max(detail["all_hook_actual_norm_max"], float(actual_norm.max()))
                detail["actual_outside_support_nonzero_max"] = max(detail["actual_outside_support_nonzero_max"], outside)
                return delta
            t = time.perf_counter()
            scored = score(inputs, edit)
            if spec["kind"] == "identity":
                require(scored == baseline, "Identity mismatch")
            records.append({"condition": spec["name"], **{k: v for k, v in spec.items() if k != "name"},
                            "scores": scored, "effect": [a["margin"] - b["margin"] for a, b in zip(scored, baseline)],
                            "edit": detail, "seconds": time.perf_counter() - t})
        reference = score(prepare(load_image(recolor)))
        records.append({"condition": "target_recolor", "kind": "semantic_reference", "scores": reference,
                        "effect": [a["margin"] - b["margin"] for a, b in zip(reference, baseline)], "edit": {}})
        qa = panel == "pilot" or group["group_id"].endswith("_000")
        post = score(inputs) if qa else None
        if qa:
            require(post == baseline, "Unhooked baseline mismatch")
        require(len(records) == 6 + len(candidate_specs(plan, color)), "Condition count")
        require(len({r["condition"] for r in records}) == len(records), "Duplicate condition keys")
        payload = {"binding": binding, "group": group, "grid": grid, "merge": merge,
                   "coverage": coverage.tolist(), "positions": np.flatnonzero(mask).tolist(), "r_insert": r,
                   "image_sha256": original["image_sha256"], "target_recolor_sha256": recolor["image_sha256"],
                   "conditions": records, "post_baseline": post,
                   "seconds": time.perf_counter() - group_start,
                   "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        validate_record(payload, plan, group, binding)
        atomic_json(target, payload)
        output.commit()
        progress.append({"group_id": group["group_id"], "sha256": sha(target), "seconds": payload["seconds"]})
        print(json.dumps({"completed_groups": len(progress), "group_id": group["group_id"], "elapsed": time.perf_counter() - begin}), flush=True)
    result = {"status": "complete", "binding": binding, "groups": len(progress), "progress": progress,
              "seconds": time.perf_counter() - begin, "gpu": torch.cuda.get_device_name(),
              "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "deadline_unix": deadline}
    atomic_json(root / "completion.json", result)
    output.commit()
    return result
