"""Local open-weight VLM baseline for ROI EASI sign grading (fair VLM protocol: same inputs, GT and scoring as the HPU-Net).

Patient images never leave this machine: the model runs locally through HF transformers.

For every ROI test image (loader.get_dataset("19_int" | "19_ext"), original jpg at native resolution,
capped by --max-pixels) the VLM is asked for the 4 EASI sign grades (integers 0-3) and the % of
visible skin affected (0-100), as strict JSON (prompts in baselines/vlm_prompts.py).
  * K samples (temperature 0.7, top_p 0.9) + 1 greedy decode per image; every raw response -> raw.jsonl.
  * zero-shot, or few-shot with 4 TRAINING-split examples (median of the 5 raters, union-mask area %),
    chosen deterministically (seed 0) from the 4 quartiles of total median severity.
  * area score = utils.area2score(area_percent / 100) (continuous, as in the paper);
    easi_sign = area score x severity, per sample.
  * results.pkl in exactly main.py's layout (T = K samples; failed parses -> NaN; ged = NaN),
    greedy.pkl (same layout, T = 1), easi.csv, summary.json.

Usage (from the repo root or anywhere; the script chdirs to the repo root for loader.py's relative paths):
    CUDA_VISIBLE_DEVICES=0 $VLM_PY baselines/vlm_easi.py \
        --model Qwen/Qwen2.5-VL-7B-Instruct --mode zero --dataset 19_int --limit 20 --k 10 --out runs/vlm
    # recompute metrics from an existing raw.jsonl without a GPU:
    ... baselines/vlm_easi.py --mode zero --dataset 19_int --limit 20 --score-only
The run resumes from raw.jsonl if it is interrupted. See baselines/README.md.
"""

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "baselines"))

from loader import get_dataset  # noqa: E402
from utils import area2score  # noqa: E402
from vlm_prompts import AREA_KEY, SIGN_KEYS, build_messages, format_answer, parse_response  # noqa: E402

SIGN_NAMES = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]


# ----------------------------------------------------------------------------- data
def native_jpg(ds, i):
    return str((REPO / ds.img_path / (ds.idx[i].split(".")[0] + ".jpg")).resolve())


def union_mask_fraction(ds, i):
    """Lesion fraction of the union of the 2 rater masks, at native mask resolution."""
    stem = ds.idx[i].split(".")[0]
    masks = [cv2.imread(str(Path(ds.seg_path) / l / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 0 for l in ds.labellers]
    return float(np.logical_or(*masks).mean())


def select_examples(n_shots=4, seed=0, exclude=()):
    """Deterministic few-shot examples from the TRAINING split of roi_train (never the tuning or test split).

    Strata = n_shots equal-width bins of the total (sum over the 4 signs) of the per-sign median of the
    5 raters, over its observed range (0-12 -> [0,3), [3,6), [6,9), [9,12]); one image per stratum
    (rng seed 0), ordered from mildest to most severe. (Quantile strata were too narrow: totals 3/4/5/7.)
    """
    train, _ = get_dataset("roi_train")
    med = np.median(train.anno, axis=2)  # N x 4 (anno is N x 4 signs x 5 raters)
    assert np.all(med == np.round(med))
    total = med.sum(1)
    edges = np.linspace(total.min(), total.max(), n_shots + 1)
    b = np.clip(np.searchsorted(edges, total, side="right") - 1, 0, n_shots - 1)
    strata = [np.flatnonzero(b == k) for k in range(n_shots)]
    rng = np.random.default_rng(seed)
    exclude = {Path(x).stem for x in exclude}
    examples = []
    for s in strata:
        s = np.array([j for j in s if Path(train.idx[j]).stem not in exclude])
        j = int(rng.choice(s))
        examples.append(
            {
                "file": train.idx[j],
                "img_path": native_jpg(train, j),
                "median": [int(v) for v in med[j]],
                "area_percent": 100.0 * union_mask_fraction(train, j),
            }
        )
    return examples


def ground_truth(ds, n):
    """GT exactly as in main.py test_step (area from the 256x256 resized masks via the dataset transform)."""
    gt_area, gt_sev, area_frac = [], [], []
    for i in range(n):
        s = ds[i]
        gt_area.append(s["area"].numpy())  # L (=2)
        gt_sev.append(s["grade"].numpy())  # L' x C (=5 x 4)
        area_frac.append(s["seg"].float().mean((1, 2)).numpy())
    gt_area = np.stack(gt_area).astype(np.float64)  # B x 2
    gt_sev = np.stack(gt_sev)  # B x 5 x 4
    gt_easi = (gt_area[:, :, None, None] * gt_sev[:, None, :, :]).reshape(n, -1, gt_sev.shape[-1])  # B x 10 x 4
    return gt_area, gt_sev, gt_easi, np.stack(area_frac)


# ----------------------------------------------------------------------------- model
def patch_vision_attention():
    """Exact, memory-safe replacement for transformers 4.51 Qwen2_5_VLVisionSdpaAttention.forward.

    The stock version materialises a dense N x N block-diagonal mask over ALL image patches in the prompt
    (N ~ 30k for 5 few-shot images; x num_return_sequences when sampling), which falls back to an O(N^2)
    kernel and OOMs. Here attention is computed per segment of cu_seqlens (windows / whole images),
    batching equal-length segments, with no mask -- mathematically identical.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as M

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        n = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = M.apply_rotary_pos_emb_vision(q, k, cos, sin)  # N H D
        cs = cu_seqlens.tolist()
        groups = {}
        for s0, s1 in zip(cs[:-1], cs[1:]):
            if s1 > s0:
                groups.setdefault(s1 - s0, []).append(s0)
        out = torch.empty_like(q)
        ar = {}
        for length, starts in groups.items():
            idx = (torch.tensor(starts, device=q.device)[:, None] + torch.arange(length, device=q.device)[None]).reshape(-1)
            sh = (len(starts), length, self.num_heads, -1)
            o = F.scaled_dot_product_attention(*(t[idx].reshape(sh).transpose(1, 2) for t in (q, k, v)))
            out[idx] = o.transpose(1, 2).reshape(len(starts) * length, self.num_heads, -1)
        return self.proj(out.reshape(n, -1))

    M.Qwen2_5_VLVisionSdpaAttention._orig_forward = M.Qwen2_5_VLVisionSdpaAttention.forward
    M.Qwen2_5_VLVisionSdpaAttention.forward = forward


def model_family(model_id):
    m = model_id.lower()
    if "qwen2.5-vl" in m or "qwen2_5_vl" in m:
        return "qwen2_5_vl"
    if "qwen3-vl" in m or "qwen3_vl" in m:
        return "qwen3_vl"
    if "gemma" in m:  # google/medgemma-4b-it, google/gemma-3-*: Gemma-3 architecture
        return "gemma3"
    raise ValueError(f"Unsupported model family: {model_id} (supported: Qwen2.5-VL, Qwen3-VL, MedGemma/Gemma-3)")


def load_model(args):
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoProcessor

    fam = model_family(args.model)
    new_tf = Version(transformers.__version__) >= Version("4.56")
    kw = dict(dtype=torch.bfloat16) if new_tf else dict(torch_dtype=torch.bfloat16)
    kw["attn_implementation"] = args.attn
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        )
    if args.device == "cpu":
        kw["device_map"] = {"": "cpu"}
    else:
        kw["device_map"] = "auto" if args.device_map == "auto" else {"": 0}

    if fam == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as M

        if args.attn == "sdpa" and hasattr(M, "Qwen2_5_VLVisionSdpaAttention"):  # transformers <= 4.51 only
            patch_vision_attention()
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **kw).eval()
        processor = AutoProcessor.from_pretrained(args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    elif fam == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, **kw).eval()
        # same pixel budget as Qwen2.5-VL (sides rounded to multiples of 32 instead of 28)
        processor = AutoProcessor.from_pretrained(args.model, size={"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels})
    else:  # gemma3 (MedGemma): fixed 896x896 SigLIP input, no pan-and-scan
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, **kw).eval()
        processor = AutoProcessor.from_pretrained(args.model)
    return model, processor


def _sync(args):
    import torch

    if args.device != "cpu":
        torch.cuda.synchronize()


def run_inference(args, ds, n, out_dir, examples):
    import torch
    import transformers
    from PIL import Image
    from transformers import GenerationConfig

    fam = model_family(args.model)
    raw_path = out_dir / "raw.jsonl"
    done = set()
    if raw_path.exists():
        with open(raw_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["i"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [i for i in range(n) if i not in done]
    print(f"[vlm] {len(done)} done, {len(todo)} to go -> {raw_path}", flush=True)
    if not todo:
        return {}

    model, processor = load_model(args)
    dev = next(model.parameters()).device
    tok = processor.tokenizer
    if fam == "qwen2_5_vl":
        eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    else:
        g_eos = model.generation_config.eos_token_id
        eos = set(g_eos if isinstance(g_eos, (list, tuple)) else [g_eos]) | {tok.eos_token_id}
        vocab = tok.get_vocab()
        eos |= {vocab[t] for t in ("<|im_end|>", "<end_of_turn>") if t in vocab}
        eos = sorted(e for e in eos if e is not None)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    common = dict(max_new_tokens=args.max_new_tokens, eos_token_id=eos, pad_token_id=pad, repetition_penalty=1.0)
    gc_greedy = GenerationConfig(do_sample=False, num_beams=1, **common)
    gc_sample = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=0, **common)
    answers = [format_answer(e["median"], e["area_percent"]) for e in examples]

    if fam == "qwen2_5_vl":
        from qwen_vl_utils import process_vision_info

        img_kw = {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}
        shots = [({"image": "file://" + e["img_path"], **img_kw}, a) for e, a in zip(examples, answers)]

        def prepare(path):
            msgs = build_messages({"image": "file://" + path, **img_kw}, shots, reasoning=args.reasoning, prompt=args.prompt)
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            images, _ = process_vision_info(msgs)
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(dev)
            return inputs, list(images[-1].size[::-1]), text  # image size after qwen-vl-utils resizing

        def expand(inputs, nr):  # Qwen2.5-VL's own _expand_inputs_for_generation handles num_return_sequences
            return inputs, nr

    else:
        rgb = lambda p: Image.open(p).convert("RGB")  # noqa: E731
        shots = [({"image": rgb(e["img_path"])}, a) for e, a in zip(examples, answers)]

        def prepare(path):
            # Gemma-3 has no system role; its own chat template renders a system message as
            # "<start_of_turn>user\n{system}\n\n{first user turn}" (checked; see prompt_example.txt)
            msgs = build_messages({"image": rgb(path)}, shots, reasoning=args.reasoning, prompt=args.prompt)
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(dev)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            if "image_grid_thw" in inputs:  # Qwen3-VL: last image grid (t, h/16, w/16)
                hw = (inputs["image_grid_thw"][-1, 1:] * 16).tolist()
            else:
                hw = list(inputs["pixel_values"].shape[-2:])
            return inputs, [int(x) for x in hw], text

        def expand(inputs, nr):
            # Replicate the whole single-sample batch block-wise (text rows and all images of the prompt), so
            # multi-image (few-shot) prompts keep their image order; Gemma-3 has no custom expansion.
            return {k: (torch.cat([v] * nr, 0) if torch.is_tensor(v) else v) for k, v in inputs.items()}, 1

    if args.device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    with open(raw_path, "a") as fout:
        for c, i in enumerate(todo):
            path = native_jpg(ds, i)
            inputs, image_hw, text = prepare(path)
            L = inputs["input_ids"].shape[1]
            if c == 0:
                (out_dir / "prompt_example.txt").write_text(text)  # rendered chat template (image tokens collapsed)

            _sync(args)
            t0 = time.time()
            # HF expands the prompt per returned sequence before prefill, so bound sequences x tokens per call
            chunk = max(1, min(args.k, args.max_batch_tokens // L))
            samples = []
            with torch.inference_mode():
                g = model.generate(**inputs, generation_config=gc_greedy)
                torch.manual_seed(args.seed * 1_000_003 + i)  # per-image seed: independent of --limit / resume
                while len(samples) < args.k:
                    nr = min(chunk, args.k - len(samples))
                    x_in, nrs = expand(inputs, nr)
                    s = model.generate(**x_in, generation_config=GenerationConfig(num_return_sequences=nrs, **gc_sample))
                    samples += [tok.decode(x[L:], skip_special_tokens=True) for x in s]
            _sync(args)
            dt = time.time() - t0
            greedy = tok.decode(g[0, L:], skip_special_tokens=True)
            rec = {
                "i": i,
                "file": ds.idx[i],
                "img_path": path,
                "image_hw": image_hw,
                "n_input_tokens": int(L),
                "sec": dt,
                "sample_chunk": chunk,
                "greedy": greedy,
                "samples": samples,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if c % 10 == 0 or c == len(todo) - 1:
                el = time.time() - t_start
                peak = torch.cuda.max_memory_allocated() / 2**30 if args.device != "cpu" else float("nan")
                print(
                    f"[vlm] {c + 1}/{len(todo)} i={i} {dt:.1f}s tokens={L} elapsed={el / 60:.1f}min "
                    f"eta={el / (c + 1) * (len(todo) - c - 1) / 60:.1f}min peak={peak:.1f}GiB "
                    f"greedy={greedy!r}",
                    flush=True,
                )
    meta = {
        "model_id": args.model,
        "model_family": fam,
        "model_note": MODEL_NOTES.get(fam, ""),
        "model_revision": getattr(model.config, "_commit_hash", None),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_env": sys.prefix,
        "system_prompt_handling": "system role"
        if fam != "gemma3"
        else "no system role in Gemma-3: chat template prepends system text + blank line to the first user turn",
        "inference_wall_sec": time.time() - t_start,
        "n_inferred_this_session": len(todo),
    }
    if args.device != "cpu":
        meta["peak_gpu_mem_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        meta["peak_gpu_mem_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        meta["gpu_name"] = torch.cuda.get_device_name(0)
    return meta


MODEL_NOTES = {
    "qwen2_5_vl": "Qwen2.5-VL (general-domain VLM, Apache-2.0); native-resolution dynamic tiling, max_pixels cap.",
    "qwen3_vl": "Qwen3-VL (general-domain VLM, Apache-2.0); native-resolution dynamic tiling, same max_pixels cap.",
    "gemma3": "MedGemma: Gemma-3 based medical VLM (Google, gated HAI-DEF licence; MedSigLIP encoder, fixed 896x896 "
    "input, 256 image tokens). Gemma-3 has no system role: its chat template prepends the system text to the first "
    "user turn (the first few-shot example in few-shot mode).",
}


# ----------------------------------------------------------------------------- scoring
def to_arrays(parsed):
    """parsed: list (T) of value dicts or None -> severity (T x 4), area_percent (T,)."""
    sev = np.full((len(parsed), 4), np.nan)
    ap = np.full(len(parsed), np.nan)
    for t, v in enumerate(parsed):
        if v is not None:
            sev[t] = [v[k] for k in SIGN_KEYS]
            ap[t] = v[AREA_KEY]
    return sev, ap


def round_half_up(x):
    return np.floor(np.asarray(x) + 0.5)


def spearman(a, b):
    from scipy.stats import spearmanr

    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.nanstd(a[m]) == 0 or np.nanstd(b[m]) == 0:
        return float("nan")
    return float(spearmanr(a[m], b[m]).statistic)


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fl(x):
    x = float(x)
    return None if math.isnan(x) else x


def score(args, ds, n, out_dir, meta):
    recs = {}
    with open(out_dir / "raw.jsonl") as f:
        for line in f:
            r = json.loads(line)
            recs[r["i"]] = r
    missing = [i for i in range(n) if i not in recs]
    if missing:
        raise RuntimeError(f"{len(missing)} images missing from raw.jsonl (e.g. {missing[:5]}); rerun inference")
    recs = [recs[i] for i in range(n)]

    status_counts = {"samples": {"strict": 0, "recovered": 0, "invalid": 0}, "greedy": {"strict": 0, "recovered": 0, "invalid": 0}}
    sev, ap, gsev, gap = [], [], [], []
    for r in recs:
        ps = [parse_response(x, args.reasoning) for x in r["samples"]]
        pg = parse_response(r["greedy"], args.reasoning)
        for _, st in ps:
            status_counts["samples"][st] += 1
        status_counts["greedy"][pg[1]] += 1
        a, b = to_arrays([p[0] for p in ps])
        sev.append(a), ap.append(b)
        a, b = to_arrays([pg[0]])
        gsev.append(a), gap.append(b)
    sev, ap, gsev, gap = map(np.stack, (sev, ap, gsev, gap))  # B T 4 / B T

    gt_area, gt_sev, gt_easi, gt_frac = ground_truth(ds, n)

    def pack(sev_, ap_):
        area = area2score(ap_ / 100.0)  # B T, continuous (NaN stays NaN)
        easi = area[:, :, None] * sev_  # B T 4
        return {
            "gt_area": gt_area,  # B x 2
            "gt_severity": gt_sev,  # B x 5 x 4
            "gt_easi": gt_easi,  # B x 10 x 4
            "area": area,  # B x T
            "severity": sev_,  # B x T x 4
            "easi": easi,  # B x T x 4
            "ged": np.full(n, np.nan),  # B (no pixel maps)
        }

    res, gres = pack(sev, ap), pack(gsev, gap)
    with open(out_dir / "results.pkl", "wb") as f:
        pickle.dump(res, f)
    with open(out_dir / "greedy.pkl", "wb") as f:
        pickle.dump(gres, f)
    import pandas as pd

    files = [r["file"] for r in recs]
    with np.errstate(all="ignore"):
        pd.DataFrame(np.nanmean(res["easi"], 1), columns=SIGN_NAMES, index=files).to_csv(out_dir / "easi.csv")
    with open(out_dir / "file_names.json", "w") as f:
        json.dump(files, f)

    # ------------------------------------------------------------------ metrics
    rater_mean = gt_sev.mean(1)  # B 4
    rater_sd = gt_sev.std(1)  # B 4 (ddof 0)
    gt_comp = gt_easi.sum(-1)  # B 10
    S = {}
    with np.errstate(all="ignore"):
        valid = np.isfinite(sev).all(-1)  # B T
        n_valid = valid.sum(1)

        def sign_metrics(pred_mean, pred_int):
            out = {}
            for c, k in enumerate(SIGN_KEYS):
                m = np.isfinite(pred_mean[:, c])
                out[k] = {
                    "mae_vs_rater_mean": fl(np.abs(pred_mean[m, c] - rater_mean[m, c]).mean()),
                    "acc_vs_rounded_rater_mean": fl((pred_int[m, c] == round_half_up(rater_mean[m, c])).mean()),
                    "pearson_vs_rater_mean": pearson(pred_mean[:, c], rater_mean[:, c]),
                    "n": int(m.sum()),
                }
            out["mean_over_signs"] = {
                key: fl(np.mean([out[k][key] for k in SIGN_KEYS])) for key in ("mae_vs_rater_mean", "acc_vs_rounded_rater_mean")
            }
            return out

        s_mean = np.nanmean(sev, 1)  # B 4
        S["severity_sampled"] = sign_metrics(s_mean, round_half_up(s_mean))  # mean of K samples, rounded for accuracy
        S["severity_greedy"] = sign_metrics(gsev[:, 0], gsev[:, 0])

        def comp_metrics(easi_bt, area_bt, ap_bt):
            comp = np.nanmean(easi_bt.sum(-1), 1)  # B  (sum over signs per sample, mean over samples)
            gtc = gt_comp.mean(1)
            m = np.isfinite(comp)
            a = np.nanmean(area_bt, 1)
            ma = np.isfinite(a)
            p = np.nanmean(ap_bt, 1)
            return {
                "composite_easi_mae": fl(np.abs(comp[m] - gtc[m]).mean()),
                "composite_easi_pearson": pearson(comp, gtc),
                "composite_easi_spearman": spearman(comp, gtc),
                "area_score_mae_vs_mask_mean": fl(np.abs(a[ma] - gt_area.mean(1)[ma]).mean()),
                "area_score_pearson": pearson(a, gt_area.mean(1)),
                "area_percent_mae_vs_mask_mean": fl(np.abs(p[ma] - 100 * gt_frac.mean(1)[ma]).mean()),
                "mean_pred_area_percent": fl(p[ma].mean()),
                "mean_gt_area_percent": fl(100 * gt_frac.mean(1).mean()),
                "gt_composite_mean": fl(gtc.mean()),
                "pred_composite_mean": fl(comp[m].mean()),
            }

        S["composite_sampled"] = comp_metrics(res["easi"], res["area"], ap)
        S["composite_greedy"] = comp_metrics(gres["easi"], gres["area"], gap)

        # Uncertainty: Spearman(sample SD, rater SD) over images with >= 2 valid samples
        ok = n_valid >= 2
        sd_s = np.where(ok[:, None], np.nanstd(sev, 1), np.nan)
        unc = {k: spearman(sd_s[:, c], rater_sd[:, c]) for c, k in enumerate(SIGN_KEYS)}
        comp_sd = np.where(ok, np.nanstd(res["easi"].sum(-1), 1), np.nan)
        unc["composite_easi_sd_vs_gt_combo_sd"] = spearman(comp_sd, gt_comp.std(1))
        unc["mean_sample_sd_per_sign"] = {k: fl(np.nanmean(sd_s[:, c])) for c, k in enumerate(SIGN_KEYS)}
        unc["mean_rater_sd_per_sign"] = {k: fl(rater_sd[:, c].mean()) for c, k in enumerate(SIGN_KEYS)}
        unc["frac_images_all_samples_identical"] = fl((np.nanstd(sev, 1).sum(-1)[ok] == 0).mean())
        S["uncertainty_spearman_sd"] = unc

    tot_s = sum(status_counts["samples"].values())
    tot_g = sum(status_counts["greedy"].values())
    secs = np.array([r["sec"] for r in recs])
    S["compliance"] = {
        "counts": status_counts,
        "noncompliance_rate_samples": (tot_s - status_counts["samples"]["strict"]) / tot_s,
        "noncompliance_rate_greedy": (tot_g - status_counts["greedy"]["strict"]) / tot_g,
        "invalid_rate_samples(NaN)": status_counts["samples"]["invalid"] / tot_s,
        "invalid_rate_greedy(NaN)": status_counts["greedy"]["invalid"] / tot_g,
        "images_with_no_valid_sample": int((n_valid == 0).sum()),
    }
    S["timing"] = {
        "sec_per_image_mean": float(secs.mean()),
        "sec_per_image_median": float(np.median(secs)),
        "mean_input_tokens": float(np.mean([r["n_input_tokens"] for r in recs])),
        "extrapolated_hours_19_int(463)": float(secs.mean() * 463 / 3600),
        "extrapolated_hours_19_ext(917)": float(secs.mean() * 917 / 3600),
    }
    S["n_images"] = n
    S["config"] = {k: v for k, v in vars(args).items()}
    S["examples"] = examples_used(out_dir)
    old = {}
    if (out_dir / "summary.json").exists():
        try:
            old = json.load(open(out_dir / "summary.json")).get("run_meta", {})
        except json.JSONDecodeError:
            pass
    S["run_meta"] = {**old, **meta}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(S, f, indent=2)
    return S


def examples_used(out_dir):
    p = out_dir / "examples.json"
    return json.load(open(p)) if p.exists() else []


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--mode", choices=["zero", "few"], default="zero")
    ap.add_argument("--dataset", choices=["19_int", "19_ext"], default="19_int")
    ap.add_argument("--limit", type=int, default=None, help="first N images of the test set (pilot)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="runs/vlm")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_shots", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    ap.add_argument("--max_pixels", type=int, default=1280 * 28 * 28, help="native resolution up to ~1.0 MP (Qwen default cap)")
    ap.add_argument("--max_batch_tokens", type=int, default=40000,
                    help="max (returned sequences x prompt tokens) per generate call; avoids OOM in few-shot prefill")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--device_map", choices=["single", "auto"], default="single", help="auto = shard over all visible GPUs")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: code-path tests with tiny models only")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--reasoning", action="store_true",
                    help="describe-then-score variant: short free-text findings first, JSON on the last line")
    ap.add_argument("--prompt", choices=["default", "official"], default="default",
                    help="official = HOME EASI guidance v3 wording (sensitivity analysis for the rubric wording)")
    args = ap.parse_args()
    if args.reasoning:
        args.max_new_tokens = max(args.max_new_tokens, 512)

    if not args.score_only and args.device == "cuda" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        sys.exit("Set CUDA_VISIBLE_DEVICES explicitly (shared server).")

    ds = get_dataset(args.dataset)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    name = f"{args.model.split('/')[-1]}{'_4bit' if args.quant == '4bit' else ''}_{args.mode}_{args.dataset}"
    name += "_official" if args.prompt == "official" else ""
    name += "_reason" if args.reasoning else ""
    name += f"_limit{n}" if args.limit is not None else ""
    name += f"_{args.tag}" if args.tag else ""
    out_dir = REPO / args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[vlm] {args.dataset}: {n} images -> {out_dir}", flush=True)

    examples = []
    if args.mode == "few":
        test_files = list(get_dataset("19_int").idx) + list(get_dataset("19_ext").idx)
        examples = select_examples(args.n_shots, seed=0, exclude=test_files)
        assert not {Path(e["file"]).stem for e in examples} & {Path(x).stem for x in test_files}
        print("[vlm] few-shot examples:", json.dumps(examples), flush=True)
    with open(out_dir / "examples.json", "w") as f:
        json.dump(examples, f, indent=2)

    meta = {}
    if not args.score_only:
        meta = run_inference(args, ds, n, out_dir, examples)
    S = score(args, ds, n, out_dir, meta)
    brief = {
        "mae_sampled": S["severity_sampled"]["mean_over_signs"],
        "mae_greedy": S["severity_greedy"]["mean_over_signs"],
        "composite_sampled": {k: S["composite_sampled"][k] for k in ("composite_easi_mae", "composite_easi_pearson")},
        "sd_spearman": {k: v for k, v in S["uncertainty_spearman_sd"].items() if not isinstance(v, dict)},
        "noncompliance": {k: v for k, v in S["compliance"].items() if k != "counts"},
        "timing": S["timing"],
        "run_meta": S["run_meta"],
    }
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    main()
