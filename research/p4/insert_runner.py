"""Shared P4b Insert implementation, no implicit launch and no ranking decisions."""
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


def reserve_stage(root, output, binding, time_limit):
    require(not root.exists(), "Stage root exists. Refuse reentry or automatic recovery.")
    root.mkdir(parents=True)
    now = time.time()
    deadline = now + time_limit
    atomic_json(root / "first_start.json", {"binding": binding, "first_start_unix": now,
                "deadline_unix": deadline, "automatic_recovery_allowed": False})
    output.commit()
    return deadline


def validate_plan(plan):
    require(len(plan["roles"]) == 720, "All720 roles required")
    keys = [(r["panel"], r["color"], r["seed"], r["method"]) for r in plan["roles"]]
    expected = {(p, c, s, m) for p in ("V1", "V2", "V3", "V4")
                for c in ("red", "blue", "green", "yellow", "purple", "orange")
                for s in range(1, 7) for m in "ABCDE"}
    require(len(set(keys)) == 720 and set(keys) == expected, "Role keys")
    require(all(isinstance(r["feature"], int) and 0 <= r["feature"] < 4096 for r in plan["roles"]), "Missing/invalid winner")
    unique = {(r["color"], r["seed"], r["feature"]) for r in plan["roles"]}
    controls = {(r["color"], r["seed"], r["feature"]) for r in plan["controls"]}
    require(len(controls) == len(plan["controls"]) and unique == controls, "Control inventory")
    for row in plan["controls"]:
        require(isinstance(row["nontarget"], int) and 0 <= row["nontarget"] < 4096, "Missing NT")
        expected_indices = [i for i, role in enumerate(plan["roles"])
                            if (role["color"], role["seed"], role["feature"]) == (row["color"], row["seed"], row["feature"])]
        require(row["role_indices"] == expected_indices, "Role-to-control map")
    return True


def execute(output, expected_inputs_sha):
    import numpy as np
    import torch
    from PIL import Image
    from experiments.sae_analysis.sae import TopKSAE
    from experiments.visual_binding.model import Backend, visual_geometry
    from experiments.visual_binding.dataset import COLORS, SHAPES
    from fpsae.intervene import EditSpec, build_edit, image_token_edit, color_margin
    require(sha(HERE / "INSERT_INPUTS.json") == expected_inputs_sha, "Inputs SHA")
    locked = json.loads((HERE / "INSERT_INPUTS.json").read_text(encoding="utf-8"))
    panel = locked["panel"]
    time_limit = locked["time_limit_seconds"]
    expected_plan_sha = locked["candidate_plan_sha256"]
    expected_manifest_sha = locked["manifest_sha256"]
    require(panel in ("pilot", "formal"), "Wrong panel")
    require(time_limit == (900 if panel == "pilot" else 6000), "Time budget")
    require(CODE_SHA == locked["implementation_sha256"], "Implementation SHA")
    require(sha(HERE / "candidate_plan.json") == expected_plan_sha, "Candidate plan SHA")
    manifest_path = HERE / "data" / panel / "manifest.json"
    require(sha(manifest_path) == expected_manifest_sha, "Manifest SHA")
    manifest = json.loads(manifest_path.read_text())
    plan = json.loads((HERE / "candidate_plan.json").read_text())
    validate_plan(plan)
    require(plan["checkpoints"] == locked["checkpoints"] and plan["freeze_sha256"] == locked["freeze_sha256"], "Plan source binding")
    group_limit = locked["group_limit"]
    require(group_limit in ((12,) if panel == "pilot" else (60, 120)), "Stage size")
    groups = manifest["groups"][:group_limit]
    require(len(groups) == group_limit and len({g["group_id"] for g in groups}) == group_limit, "Group inventory")
    require([g["group_id"] for g in groups] == locked["group_ids"], "Frozen group order")
    source = Path("/source/qwen2vl7b_seed20261115_g200_L6")
    matchpath = source / "matching/matching.json"
    require(sha(matchpath) == MATCH_SHA, "Matching SHA")
    matching = json.loads(matchpath.read_text())
    require(sha(HERE / "FREEZE.json") == locked["freeze_sha256"], "Freeze SHA")
    freeze = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))
    for relative, digest in freeze["source_code_sha256"].items():
        relative = relative.replace(chr(92), "/")
        mounted = Path("/opt/shared") / relative[7:] if relative.startswith("shared/") else Path("/opt/src/fpsae") / relative
        require(sha(mounted) == digest, "Frozen source " + relative)
    from check_insert_record import validate_record
    checkpoints = {}
    checkpoint_paths = {}
    for seed in range(1, 7):
        directory = source / "saes" if seed <= 3 else Path("/output/training")
        path = directory / f"sae_L6_w4096_k32_seed{seed}" / "sae.pt"
        checkpoint_paths[seed] = path
        checkpoints[str(seed)] = sha(path)
        require(checkpoints[str(seed)] == locked["checkpoints"][str(seed)], "Checkpoint SHA")
        if seed <= 3:
            require(checkpoints[str(seed)] == matching["sae_sha256"][str(seed)], "Original checkpoint SHA")
    binding = {"implementation_sha256": CODE_SHA, "plan_sha256": expected_plan_sha,
               "manifest_sha256": expected_manifest_sha, "dataset_id": manifest["dataset_id"],
               "panel": panel, "checkpoints": checkpoints, "matching_sha256": MATCH_SHA,
               "selection_sha256": plan["selection_sha256"], "model_revision": REV,
               "audit_sha256": sha(HERE / "check_insert_record.py"),
               "inputs_sha256": expected_inputs_sha, "freeze_sha256": locked["freeze_sha256"],
               "group_limit": group_limit, "group_ids": locked["group_ids"]}
    require(binding["audit_sha256"] == locked["audit_sha256"], "Audit SHA")
    root = Path("/output/insert") / panel
    begin = time.perf_counter()
    deadline = reserve_stage(root, output, binding, time_limit)
    def check_deadline():
        if time.time() >= deadline:
            raise TimeoutError("P4b cumulative deadline reached")
    check_deadline()
    torch.manual_seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    saes = {s: TopKSAE.from_checkpoint(checkpoint_paths[s]).to("cuda").eval() for s in range(1, 7)}
    backend = Backend.load(str(Path("/models/qwen2vl7b") / REV), REV, "cuda", "bfloat16", [6], 4, 448)
    torch.cuda.reset_peak_memory_stats()
    progress = []
    for group in groups:
        check_deadline()
        target = root / (group["group_id"] + ".json")
        require(not target.exists(), "Existing result. No automatic recovery.")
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
        require(mask.any(), "Empty P4b insertion support")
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
              "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "deadline_unix": deadline,
              "conditions": sum(6 + len(candidate_specs(plan, g["concept"])) for g in groups),
              "unhook_checks": sum(panel == "pilot" or g["group_id"].endswith("_000") for g in groups)}
    atomic_json(root / "completion.json", result)
    output.commit()
    return result
