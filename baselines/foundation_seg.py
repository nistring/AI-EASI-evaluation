#!/usr/bin/env python
"""Zero-shot text-prompted lesion segmentation with segmentation foundation models (comparison with existing methods;
whole-body false positives). The protocol is fixed in runs/analysis/foundation_seg/PREREGISTRATION.md.

Models (each runs in its own environment; downloaded code and weights live outside the repo):
  sam3         SAM 3 (facebook/sam3), own venv (package `sam3` installed from the pinned clone)
  biomedparse  BiomedParse v1 (microsoft/BiomedParse, biomedparse_v1.pt), own conda env, code passed with --code-dir
               (the clone is not a package; default $BIOMEDPARSE_CODE or runs/external/biomedparse/code)

Datasets:
  19_int, 19_ext   ROI test sets (same lists as loader.get_dataset). Full native image -> model; the probability is
                   resized to the 256x256 frame of the comparator maps (cv2.INTER_AREA), then thresholded at 0.5.
  wb_holdout       the 82 SNUBH whole photos of configs/splits/20_ext_whole_holdout.txt in the WholeBodyTestDataset frame
                   (photo x skin mask, crop to the mask bbox, resize by 256/384). Two modes: "full" (whole framed photo
                   -> model processor) and "tiled" (tiles of the model's native input size, 50% overlap, uniform mean).
                   Output files are named by the anonymised IDs of runs/analysis/qualitative/private_id_map.csv (WBxx);
                   hospital numbers never appear in output names or contents.

Output: <out>/<model>/<dataset>/maps/<id>.npz and <out>/<model>/<dataset>/meta.json.
  ROI npz:  prompts (P,) str; prob (P,256,256) uint8 (= round(255 p)); mask (P,256,256) bool (p >= 0.5 before quantisation);
            sam3 also: sem_prob / sem_mask (semantic head, exploratory), n_inst (P,), max_score (P,);
            biomedparse also: pval (P,) adjusted K-S existence p-value (NaN for prompts outside the Dermoscopy vocabulary).
  WB npz:   the same keys prefixed by the mode (full_prob, full_mask, tiled_prob, ...), frame shape (H,W) of the comparator
            maps; biomedparse tiled also tiled_gated_prob / tiled_gated_mask (tiles with p < 0.05 contribute 0) and
            full_gated_* for the full mode; tile_pval (n_tiles,) for the primary prompt.
Existing npz files are skipped (resumable).

Usage (from the repo root; the dispatcher sets CUDA_VISIBLE_DEVICES):
  $SAM3_PY -I baselines/foundation_seg.py --model sam3 --dataset 19_int          # SAM3_PY = python of the SAM 3 venv
  $BIOMEDPARSE_PY -I baselines/foundation_seg.py --model biomedparse \
      --code-dir <BiomedParse clone> --dataset wb_holdout
  add --device cpu --limit 2 --primary-only for a smoke test.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SNUBH = REPO / "data" / "'20 Ext. (SNUBH-adult)"
ROI = {"19_int": ("Int. (SNU)",), "19_ext": ("Ext. (SNUBH)",)}
ID_MAP = REPO / "runs" / "analysis" / "qualitative" / "private_id_map.csv"
PATCH = 256 * 1.5  # WholeBodyTestDataset patch side in photo pixels (patch_size_multiplier 1.5)

# ---- pre-registered prompts (PREREGISTRATION.md); index 0 = primary ----
SENSITIVITY = ["atopic dermatitis", "rash", "red inflamed skin", "skin lesion"]
PROMPTS = {
    "sam3": ["eczema"] + SENSITIVITY,
    "biomedparse": ["lesion", "eczema"] + SENSITIVITY,  # 'lesion' = the only Dermoscopy target of BiomedParse v1
}
TILE = {"sam3": 1008, "biomedparse": 1024}  # native model input sizes
PRIMARY_MODE = {"sam3": "full", "biomedparse": "tiled"}
HF = {"sam3": ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", "sam3.pt"),
      "biomedparse": ("microsoft/BiomedParse", "e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2", "biomedparse_v1.pt")}
P_GATE = 0.05


# ----------------------------------------------------------------------------------------------------------- models
class SAM3Adapter:
    """Official Sam3Processor pipeline (resize to 1008, confidence_threshold 0.5), re-implemented in _ground() only to also
    return the semantic head and to upsample instance masks in chunks (memory) for whole-body frames."""

    name = "sam3"

    def __init__(self, ckpt, device):
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.device = device
        if device == "cpu":  # CPU smoke test only: the builder precomputes caches with device="cuda" (pos. enc., box RPB)
            orig = {n: getattr(torch, n) for n in ("zeros", "ones", "arange", "empty", "full", "tensor", "linspace")}

            def wrap(fn):
                def f(*a, **k):
                    if str(k.get("device", "")).startswith("cuda"):
                        k["device"] = "cpu"
                    return fn(*a, **k)
                return f

            for n, fn in orig.items():
                setattr(torch, n, wrap(fn))
            torch.Tensor.pin_memory = lambda self, *a, **k: self  # geometry encoder pins a host tensor
            try:
                self.model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False, device=device, eval_mode=True)
            finally:
                for n, fn in orig.items():
                    setattr(torch, n, fn)
        else:
            self.model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False, device=device, eval_mode=True)
        self.proc = Sam3Processor(self.model, device=device, confidence_threshold=0.5)
        # bf16 autocast on every device: SAM 3's fused ViT MLP (sam3/perflib/fused.addmm_act) always casts to bf16, so the
        # model only runs under autocast (the official notebook enables it globally)
        self.amp = torch.autocast(device, dtype=torch.bfloat16)
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    @torch.inference_mode()
    def _ground(self, state, H, W):
        out = self.model.forward_grounding(backbone_out=state["backbone_out"], find_input=self.proc.find_stage,
                                           geometric_prompt=state["geometric_prompt"], find_target=None)
        probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)  # 1 Q
        keep = probs > self.proc.confidence_threshold
        scores = probs[keep].float()
        masks = out["pred_masks"][keep]  # N h w (logits)
        prob = torch.zeros((H, W), device=self.device)
        for i in range(0, len(masks), 8):  # interpolate -> sigmoid -> max, as the processor (chunked)
            m = torch.nn.functional.interpolate(masks[i:i + 8].unsqueeze(1).float(), (H, W), mode="bilinear", align_corners=False)
            prob = torch.maximum(prob, m.sigmoid().amax((0, 1)))
        sem = out.get("semantic_seg")
        if sem is not None:
            sem = torch.nn.functional.interpolate(sem.float(), (H, W), mode="bilinear", align_corners=False).sigmoid()[0, 0]
            sem = sem.float().cpu().numpy()
        return dict(prob=prob.float().cpu().numpy(), sem=sem, n_inst=int(len(masks)),
                    max_score=float(probs.max()) if probs.numel() else float("nan"))

    def predict(self, rgb, prompts):
        """rgb HxWx3 uint8 -> {prompt: dict(prob HxW float32 in [0,1], sem, n_inst, max_score)}."""
        H, W = rgb.shape[:2]
        res = {}
        with self.amp, torch.inference_mode():
            state = self.proc.set_image(Image.fromarray(rgb))
            for p in prompts:
                self.proc.reset_all_prompts(state)
                state["backbone_out"].update(self.model.backbone.forward_text([p], device=self.device))
                state["geometric_prompt"] = self.model._get_dummy_prompt()
                res[p] = self._ground(state, H, W)
        return res


class BiomedParseAdapter:
    """Official v1 `interactive_infer_image` (resize to 1024 bicubic, best-matched grounding query, sigmoid mask resized to
    the input size), one forward per prompt, device-agnostic. The checkpoint is loaded with weights_only=True instead of
    BaseModel.from_pretrained (which uses a plain torch.load and downloads into the working directory)."""

    name = "biomedparse"

    def __init__(self, ckpt, device, code_dir, target_dist):
        sys.path.insert(0, str(code_dir))
        # every torch.load in this process (incl. transformers loading the BiomedBERT text encoder's pytorch_model.bin)
        # is restricted to tensors: no pickle code execution from downloaded files
        _load = torch.load
        torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": True})
        if device == "cpu":  # the v1 text encoder calls .cuda() unconditionally; make it a no-op for the CPU smoke test
            torch.Tensor.cuda = lambda self, *a, **k: self
            torch.cuda.current_device = lambda: "cpu"  # seem_model_demo builds a kernel on current_device()
        from modeling import build_model
        from modeling.BaseModel import BaseModel
        from utilities.arguments import load_opt_from_config_files
        from utilities.constants import BIOMED_CLASSES
        from utilities.distributed import init_distributed
        from utilities.model import align_and_update_state_dicts
        import inference_utils.output_processing as op
        from modeling.language.loss import vl_similarity

        op.get_target_dist = lambda: json.load(open(target_dist))  # pinned HF copy; no download into the cwd
        self.check_mask_stats, self.vl_similarity = op.check_mask_stats, vl_similarity
        opt = load_opt_from_config_files([str(Path(code_dir) / "configs" / "biomedparse_inference.yaml")])
        opt["CUDA"] = device == "cuda"
        opt = init_distributed(opt)
        model = BaseModel(opt, build_model(opt))
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = align_and_update_state_dicts(model.model.state_dict(), sd)
        missing, unexpected = model.model.load_state_dict(sd, strict=False)
        self.load_info = dict(missing=len(missing), unexpected=len(unexpected))
        self.model = model.eval().to(device)
        self.device = device
        with torch.no_grad():
            self.model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"], is_eval=True)
        self.resize = lambda im: im.resize((1024, 1024), Image.BICUBIC)

    @torch.no_grad()
    def predict(self, rgb, prompts):
        H, W = rgb.shape[:2]
        x = torch.from_numpy(np.asarray(self.resize(Image.fromarray(rgb))).copy()).permute(2, 0, 1).to(self.device)
        mm = self.model.model
        for k, v in (("spatial", False), ("visual", False), ("grounding", True), ("audio", False)):
            mm.task_switch[k] = v
        res = {}
        for p in prompts:
            results, _, extra = mm.evaluate_demo([{"image": x, "text": [p], "height": H, "width": W}])
            pred_masks, v_emb, t_emb = results["pred_masks"][0], results["pred_captions"][0], extra["grounding_class"]
            t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
            v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)
            out_prob = self.vl_similarity(v_emb, t_emb, temperature=mm.sem_seg_head.predictor.lang_encoder.logit_scale)
            m = pred_masks[out_prob.max(0)[1], :, :]
            prob = torch.nn.functional.interpolate(m[None], (H, W), mode="bilinear")[0, :, :H, :W].sigmoid()[0].float().cpu().numpy()
            pval = float("nan")
            if p == "lesion":
                pval = float(self.check_mask_stats(rgb, prob * 255, "Dermoscopy", "lesion"))
            res[p] = dict(prob=prob, sem=None, pval=pval)
        return res


# ------------------------------------------------------------------------------------------------------------- data
def roi_items(ds):
    site = ROI[ds][0]
    if ds == "19_int":
        stems = [x.strip().split(".")[0] for x in open(REPO / "data" / "'19" / "classes" / "test.txt").read().split("\n") if x.strip()]
    else:
        lab = REPO / "data" / "'19" / "labels" / site
        stems = sorted(x.split(".")[0] for x in os.listdir(lab / sorted(os.listdir(lab))[0]))  # first mask rater's folder
    return [(s, REPO / "data" / "'19" / "images" / site / f"{s}.jpg") for s in stems]


def wb_items():
    stems = sorted(x.strip() for x in open(REPO / "configs" / "splits" / "20_ext_whole_holdout.txt") if x.strip())
    with open(ID_MAP, newline="") as f:
        anon = {r["file_stem"]: r["anon_photo"] for r in csv.DictReader(f)}
    missing = [s for s in stems if s not in anon]
    if missing:
        raise SystemExit(f"{len(missing)} holdout photos have no anonymised ID in {ID_MAP}; refusing to write identifiable names")
    return [(anon[s], s) for s in stems]


def wb_frame(stem):
    """WholeBodyTestDataset frame: (photo x skin mask) cropped to the skin bbox and resized by 256/384; RGB uint8, skin bool."""
    img = cv2.imread(str(SNUBH / "whole" / f"{stem}.jpg"))
    m = cv2.imread(str(SNUBH / "labels" / "skin_area" / f"{stem}.png"), 0)
    m = m * (m > 127)
    img = img * (m > 0)[:, :, None]
    xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
    img, m = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    dsize = (int(img.shape[1] / PATCH * 256), int(img.shape[0] / PATCH * 256))
    img = cv2.resize(img, dsize)
    skin = cv2.threshold(cv2.resize(m, dsize), 127, 255, cv2.THRESH_BINARY)[1] > 0
    return np.ascontiguousarray(img[..., ::-1]), skin


def tile_starts(n, t):
    if n <= t:
        return [0]
    s = list(range(0, n - t + 1, t // 2))
    return s if s[-1] == n - t else s + [n - t]


def run_tiled(adapter, rgb, skin, prompts, t):
    H, W = rgb.shape[:2]
    Hp, Wp = max(H, t), max(W, t)
    pad = np.zeros((Hp, Wp, 3), np.uint8)
    pad[:H, :W] = rgb
    skin_p = np.zeros((Hp, Wp), bool)
    skin_p[:H, :W] = skin
    acc = {p: np.zeros((Hp, Wp), np.float32) for p in prompts}
    acc_sem = {p: np.zeros((Hp, Wp), np.float32) for p in prompts}
    acc_gate = {p: np.zeros((Hp, Wp), np.float32) for p in prompts}
    cnt = np.zeros((Hp, Wp), np.float32)
    tile_p, n_tiles = [], 0
    for y in tile_starts(Hp, t):
        for x in tile_starts(Wp, t):
            if not skin_p[y:y + t, x:x + t].any():
                continue
            r = adapter.predict(pad[y:y + t, x:x + t], prompts)
            n_tiles += 1
            cnt[y:y + t, x:x + t] += 1
            for p in prompts:
                acc[p][y:y + t, x:x + t] += r[p]["prob"]
                if r[p].get("sem") is not None:
                    acc_sem[p][y:y + t, x:x + t] += r[p]["sem"]
                pv = r[p].get("pval", float("nan"))
                if np.isfinite(pv):
                    if p == prompts[0]:
                        tile_p.append(pv)
                    if pv >= P_GATE:
                        acc_gate[p][y:y + t, x:x + t] += r[p]["prob"]
    c = np.maximum(cnt, 1)
    out = {}
    for p in prompts:
        out[p] = dict(prob=(acc[p] / c)[:H, :W], sem=(acc_sem[p] / c)[:H, :W] if adapter.name == "sam3" else None,
                      gated=(acc_gate[p] / c)[:H, :W] if adapter.name == "biomedparse" and p == "lesion" else None)
    return out, np.array(tile_p, np.float32), n_tiles


def q8(p):
    return np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)


def pack(prefix, prompts, res, shape=None):
    """Stack per-prompt outputs into npz arrays; resize to `shape` (h, w) with INTER_AREA first if given."""
    def rs(a):
        return cv2.resize(a.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA) if shape is not None else a
    d = {}
    probs = [rs(res[p]["prob"]) for p in prompts]
    d[f"{prefix}prob"], d[f"{prefix}mask"] = np.stack([q8(x) for x in probs]), np.stack([x >= 0.5 for x in probs])
    if all(res[p].get("sem") is not None for p in prompts):
        sem = [rs(res[p]["sem"]) for p in prompts]
        d[f"{prefix}sem_prob"], d[f"{prefix}sem_mask"] = np.stack([q8(x) for x in sem]), np.stack([x >= 0.5 for x in sem])
    for k in ("n_inst", "max_score", "pval"):
        if all(k in res[p] for p in prompts):
            d[f"{prefix}{k}"] = np.array([res[p][k] for p in prompts], np.float32)
    g = res[prompts[0]].get("gated")
    if g is not None:
        g = rs(g)
        d[f"{prefix}gated_prob"], d[f"{prefix}gated_mask"] = q8(g)[None], (g >= 0.5)[None]
    return d


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(PROMPTS))
    ap.add_argument("--dataset", required=True, choices=["19_int", "19_ext", "wb_holdout"])
    ap.add_argument("--out", default=str(REPO / "runs" / "results" / "foundation_seg"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=None, help="checkpoint path; default = the pinned HF revision from the local HF cache")
    ap.add_argument("--code-dir", default=os.environ.get("BIOMEDPARSE_CODE", str(REPO / "runs" / "external" / "biomedparse" / "code")),
                    help="BiomedParse v1 clone (default: $BIOMEDPARSE_CODE or runs/external/biomedparse/code)")
    ap.add_argument("--modes", nargs="+", default=["full", "tiled"], help="WB inference modes")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="+", default=None, help="only these items (ROI stems / anonymised WB IDs; smoke tests)")
    ap.add_argument("--primary-only", action="store_true", help="primary prompt only (smoke test)")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    repo_id, rev, fname = HF[args.model]
    ckpt = args.ckpt or hf_hub_download(repo_id, fname, revision=rev)
    if args.model == "sam3":
        adapter = SAM3Adapter(ckpt, args.device)
    else:
        adapter = BiomedParseAdapter(ckpt, args.device, args.code_dir, hf_hub_download(repo_id, "target_dist.json", revision=rev))
    prompts = PROMPTS[args.model][:1] if args.primary_only else PROMPTS[args.model]
    out = Path(args.out) / args.model / args.dataset
    (out / "maps").mkdir(parents=True, exist_ok=True)
    items = roi_items(args.dataset) if args.dataset != "wb_holdout" else wb_items()
    if args.ids:
        items = [it for it in items if it[0] in set(args.ids)]
    if args.limit:
        items = items[:args.limit]
    meta = dict(model=args.model, hf_repo=repo_id, hf_revision=rev, checkpoint_file=fname, dataset=args.dataset, prompts=prompts,
                primary_prompt=prompts[0], primary_wb_mode=PRIMARY_MODE[args.model], tile=TILE[args.model],
                modes=args.modes if args.dataset == "wb_holdout" else ["roi"], device=args.device,
                dtype="bf16 autocast" if args.model == "sam3" else "fp32",
                torch=torch.__version__, python=platform.python_version(), n_items=len(items), limit=args.limit,
                started=datetime.datetime.now().isoformat(timespec="seconds"), load_info=getattr(adapter, "load_info", None))
    if args.model == "sam3":
        import sam3
        meta["sam3_package"] = str(Path(sam3.__file__).parent)
    t0, n_done, times = time.time(), 0, []
    for ident, src in items:
        f = out / "maps" / f"{ident}.npz"
        if f.exists():
            continue
        t1 = time.time()
        if args.dataset == "wb_holdout":
            rgb, skin = wb_frame(src)
            d = dict(prompts=np.array(prompts), frame_shape=np.array(rgb.shape[:2]))
            for mode in args.modes:
                if mode == "full":
                    r = adapter.predict(rgb, prompts)
                    if args.model == "biomedparse" and "lesion" in r:
                        r["lesion"]["gated"] = r["lesion"]["prob"] * (r["lesion"]["pval"] >= P_GATE)
                    d.update(pack("full_", prompts, r))
                else:
                    r, tp, nt = run_tiled(adapter, rgb, skin, prompts, TILE[args.model])
                    d.update(pack("tiled_", prompts, r))
                    d["tiled_n_tiles"] = np.array(nt)
                    if len(tp):
                        d["tiled_tile_pval"] = tp
        else:
            rgb = cv2.imread(str(src))[..., ::-1].copy()
            d = dict(prompts=np.array(prompts), native_shape=np.array(rgb.shape[:2]))
            d.update(pack("", prompts, adapter.predict(rgb, prompts), shape=(256, 256)))
        np.savez_compressed(f, **d)
        n_done += 1
        times.append(time.time() - t1)
        if n_done <= 3 or n_done % 50 == 0:
            print(f"[foundation_seg] {args.model} {args.dataset} {n_done}/{len(items)} {ident} {times[-1]:.1f}s "
                  f"keys={sorted(d)[:6]}...", flush=True)
    meta.update(finished=datetime.datetime.now().isoformat(timespec="seconds"), n_written=n_done, seconds_total=time.time() - t0,
                seconds_per_item=float(np.mean(times)) if times else None,
                peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None)
    mf = out / ("meta.json" if not (args.limit or args.ids) else "meta_partial.json")
    json.dump(meta, open(mf, "w"), indent=2)
    print(f"[foundation_seg] wrote {n_done} files -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
