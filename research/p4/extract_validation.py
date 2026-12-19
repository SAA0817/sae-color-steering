"""P4b validation extraction only. No Modal import or launch side effect."""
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)
    temporary = path.with_suffix(".pending")
    require(not path.exists() and not temporary.exists(), "Refuse existing JSON or pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def atomic_npz(path, arrays):
    import numpy as np
    temporary = path.with_suffix(".pending")
    require(not path.exists() and not temporary.exists(), "Refuse existing NPZ or pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def deadline_check(deadline):
    if time.time() >= deadline:
        raise TimeoutError("P4b validation persistent 1800-second deadline reached")


def reserve_stage_root(root, output, now, guard):
    require(not root.exists(), "Validation stage root exists. Refuse reentry or automatic recovery.")
    root.mkdir(parents=True)
    deadline = now + 1800
    atomic_json(root / "start_guard.json", {"first_start_unix": now, "deadline_unix": deadline,
                **guard, "automatic_recovery_allowed": False})
    output.commit()
    return deadline


def execute(output, expected_code_sha, expected_freeze_sha, expected_manifests, expected_checkpoints):
    import numpy as np
    import torch
    from PIL import Image
    from experiments.sae_analysis.sae import TopKSAE
    from experiments.visual_binding.model import Backend, visual_geometry
    from fpsae.matching import Accumulator, COLORS
    begin = time.perf_counter()
    require(CODE_SHA == expected_code_sha, "Implementation SHA")
    require(sha(HERE / "FREEZE.json") == expected_freeze_sha, "Freeze SHA")
    root = Path("/output/validation")
    now = time.time()
    deadline = reserve_stage_root(root, output, now,
                {"implementation_sha256": CODE_SHA, "freeze_sha256": expected_freeze_sha,
                 "manifests": expected_manifests, "expected_checkpoints": expected_checkpoints})
    source = Path("/source/qwen2vl7b_seed20261115_g200_L6")
    matchpath = source / "matching/matching.json"
    require(sha(matchpath) == MATCH_SHA, "Original matching SHA")
    matching = json.loads(matchpath.read_text())
    locks = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))["source_code_sha256"]
    for name, digest in locks.items():
        name = name.replace(chr(92), "/")
        path = Path("/opt/shared") / name[7:] if name.startswith("shared/") else Path("/opt/src/fpsae") / name
        require(sha(path) == digest, "Source SHA " + name)
    checkpoint_paths = {}
    checkpoints = {}
    for seed in (1, 2, 3, 4, 5, 6):
        directory = source / "saes" if seed <= 3 else Path("/output/training")
        path = directory / f"sae_L6_w4096_k32_seed{seed}" / "sae.pt"
        checkpoints[str(seed)] = sha(path)
        require(checkpoints[str(seed)] == expected_checkpoints[str(seed)], "Checkpoint SHA")
        if seed <= 3:
            require(checkpoints[str(seed)] == matching["sae_sha256"][str(seed)], "Original checkpoint SHA")
        checkpoint_paths[seed] = path
    binding = {"implementation_sha256": CODE_SHA, "freeze_sha256": expected_freeze_sha,
               "manifests": expected_manifests, "matching_sha256": MATCH_SHA,
               "checkpoints": checkpoints, "model_revision": REV,
               "capture": "first four queries, visual_6[0]", "dtype": "bfloat16",
               "sae_encoding_device": "cpu", "layer": 6}
    startpath = root / "first_start.json"
    atomic_json(startpath, {"first_start_unix": now, "deadline_unix": deadline, "binding": binding,
                            "automatic_recovery_allowed": False})
    output.commit()
    deadline_check(deadline)
    torch.set_num_threads(4)
    torch.manual_seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    torch.backends.cuda.matmul.allow_tf32 = False
    saes = {seed: TopKSAE.from_checkpoint(checkpoint_paths[seed]).cpu().eval()
            for seed in (1, 2, 3, 4, 5, 6)}
    modelpath = Path("/models/qwen2vl7b") / REV
    require((modelpath / "model.safetensors.index.json").is_file(), "Offline model cache missing")
    index = json.loads((modelpath / "model.safetensors.index.json").read_text())
    require(all((modelpath / name).is_file() for name in set(index["weight_map"].values())), "Offline model shard missing")
    backend = Backend.load(str(modelpath), REV, "cuda", "bfloat16", [6], 4, 448)
    torch.cuda.reset_peak_memory_stats()
    print(json.dumps({"stage": "loaded", "seconds": time.perf_counter() - begin, "gpu": torch.cuda.get_device_name()}), flush=True)
    summary = []
    completed = 0
    for panel in ("V1", "V2", "V3", "V4"):
        mpath = HERE / "data" / panel / "manifest.json"
        require(sha(mpath) == expected_manifests[panel], "Manifest SHA")
        manifest = json.loads(mpath.read_text())
        require(len(manifest["groups"]) == 40, "Panel group count")
        for group in manifest["groups"]:
            deadline_check(deadline)
            gid = group["group_id"]
            group_binding = {**binding, "panel": panel, "dataset_id": manifest["dataset_id"], "group_id": gid,
                             "group_sha256": hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()}
            folder = root / panel / "groups" / gid
            metapath = folder / "meta.json"
            if metapath.exists():
                previous = json.loads(metapath.read_text())
                require(previous["binding"] == group_binding, "Existing group binding")
                for filename, digest in previous["files"].items():
                    require(sha(folder / filename) == digest, "Existing group file changed")
                completed += 1
                continue
            require(not folder.exists(), "Incomplete group directory requires manual diagnosis")
            t = time.perf_counter()
            accumulators = {seed: Accumulator(4096) for seed in (1, 2, 3, 4, 5, 6)}
            scene_qa = []
            for scene in group["scenes"]:
                deadline_check(deadline)
                imagepath = HERE / "data" / scene["image"]
                require(sha(imagepath) == scene["image_sha256"], "Image SHA")
                image = Image.open(io.BytesIO(imagepath.read_bytes())).convert("RGB")
                qs = scene["queries"][:4]
                require(len(qs) == 4, "Four-query batch missing")
                inputs = backend.prepare(image, [q["question"] for q in qs])
                logits, captured = backend.forward(inputs, capture=True, logit_start=-1)
                grids = inputs["image_grid_thw"].detach().cpu().numpy()
                require(np.all(grids == grids[0]) and tuple(grids[0]) == (1, 32, 32), "Unexpected input grid")
                image_counts = (inputs["input_ids"] == backend.model.config.image_token_id).sum(-1).detach().cpu().numpy()
                require(np.all(image_counts == 256), "Image token count")
                merge = int(backend.model.config.vision_config.spatial_merge_size)
                geometry = visual_geometry(grids[0], merge, 448, scene["objects"], group["radius"])
                coverage = geometry["merged_coverage"]
                values = captured["visual_6"]
                require(values.shape == (4, 256, 3584) and coverage.shape == (2, 256), "Representation/geometry shape")
                require(np.isfinite(values).all() and np.isfinite(coverage).all(), "Nonfinite representation")
                require(np.all(coverage.sum(1) > 0), "Empty object coverage")
                raw = values[0]
                repeat_difference = None
                if completed == 0 and scene["variant"] == "base":
                    repeat_logits, repeat_capture = backend.forward(inputs, capture=True, logit_start=-1)
                    repeat_difference = float(np.max(np.abs(repeat_capture["visual_6"][0] - raw)))
                    require(repeat_difference == 0, "Identical input capture is not reproducible")
                    require(torch.equal(logits, repeat_logits), "Identical input logits are not reproducible")
                    del repeat_logits, repeat_capture
                for seed, sae in saes.items():
                    with torch.no_grad():
                        z = sae.encode_raw(torch.as_tensor(raw)).numpy()
                    require(z.shape == (256, 4096) and np.isfinite(z).all() and np.all(z >= 0), "Invalid SAE codes")
                    require(np.all((z > 0).sum(1) <= 32), "TopK support violation")
                    accumulators[seed].add(z, coverage, scene["objects"])
                scene_qa.append({"variant": scene["variant"], "image_sha256": scene["image_sha256"],
                                 "grid": grids[0].tolist(), "merge": merge,
                                 "object_tokens": (coverage >= .5).sum(1).tolist(),
                                 "coverage_sum": coverage.sum(1).tolist(),
                                 "residual_norm_range": [float(np.linalg.norm(raw, axis=1).min()), float(np.linalg.norm(raw, axis=1).max())],
                                 "four_prompt_max_difference": float(np.max(np.abs(values - values[0]))),
                                 "repeat_max_difference": repeat_difference})
                del logits, captured, inputs, values, raw
            folder.mkdir(parents=True)
            hashes = {}
            for seed, accumulator in accumulators.items():
                arrays = {"codes": np.concatenate(accumulator.codes, axis=0), "colors": np.asarray(accumulator.colors), "groups": np.repeat(np.asarray([gid] * 6), 2),
                          "frequency_count": accumulator.fire_counts, "n_tokens": np.asarray(accumulator.n_object_tokens)}
                for color in COLORS:
                    arrays[color + "_sum"] = accumulator.pos_active_sum[color]
                    arrays[color + "_count"] = accumulator.pos_active_count[color]
                require(arrays["codes"].shape == (12, 4096), "Group object count")
                path = folder / f"seed{seed}.npz"
                atomic_npz(path, arrays)
                hashes[path.name] = sha(path)
            atomic_json(metapath, {"binding": group_binding, "files": hashes, "scenes": scene_qa,
                                   "seconds": time.perf_counter() - t})
            output.commit()
            completed += 1
            print(json.dumps({"completed_groups": completed, "panel": panel, "group": gid,
                              "seconds": time.perf_counter() - begin, "remaining_seconds": deadline - time.time()}), flush=True)
        for seed in (1, 2, 3, 4, 5, 6):
            deadline_check(deadline)
            arrays = {"codes": [], "colors": [], "groups": []}
            for group in manifest["groups"]:
                gid = group["group_id"]
                with np.load(root / panel / "groups" / gid / f"seed{seed}.npz", allow_pickle=False) as data:
                    for name in ("codes", "colors", "groups"):
                        arrays[name].append(data[name])
                    arrays[gid + "_frequency_count"] = data["frequency_count"]
                    arrays[gid + "_n_tokens"] = data["n_tokens"]
                    for color in COLORS:
                        arrays[gid + "_" + color + "_sum"] = data[color + "_sum"]
                        arrays[gid + "_" + color + "_count"] = data[color + "_count"]
            for name in ("codes", "colors", "groups"):
                arrays[name] = np.concatenate(arrays[name])
            require(arrays["codes"].shape == (480, 4096), "Panel object count")
            path = root / panel / f"seed{seed}.npz"
            require(not path.exists(), "Consolidation already exists; no overwrite")
            atomic_npz(path, arrays)
            summary.append({"panel": panel, "seed": seed, "sha256": sha(path), "objects": 480})
        output.commit()
    result = {"status": "complete", "binding": binding, "groups": completed, "images": completed * 6,
              "seconds": time.perf_counter() - begin, "deadline_unix": deadline,
              "gpu": torch.cuda.get_device_name(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
              "statistics": summary}
    atomic_json(root / "completion.json", result)
    output.commit()
    return result
