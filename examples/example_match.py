#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from lightglue.viz2d import plot_images, plot_matches
from i2i4x.models.pym import PYM


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _round_to_multiple(x: int, m: int) -> int:
    return int(x // m * m)


def _resize_max_side(img: np.ndarray, max_side: int, align: int = 8) -> np.ndarray:
    h, w = img.shape[:2]
    scale = float(max_side) / float(max(h, w))
    w_new = max(align, _round_to_multiple(int(round(w * scale)), align))
    h_new = max(align, _round_to_multiple(int(round(h * scale)), align))
    return cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA)


def _load_modality_image(path: Path, max_side: int) -> Tuple[np.ndarray, torch.Tensor]:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read modality image: {path}")
    img = _resize_max_side(img, max_side=max_side, align=8)
    ten = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    return img, ten.unsqueeze(0)


def _load_reference_gray(path: Path, max_side: int) -> Tuple[np.ndarray, torch.Tensor]:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read reference image: {path}")
    img = _resize_max_side(img, max_side=max_side, align=8)
    ten = torch.from_numpy(img).float().unsqueeze(0) / 255.0
    return img, ten.unsqueeze(0)


@dataclass
class MatchResult:
    n_matches: int
    n_inliers: int
    inlier_ratio: float
    F: Optional[list]


@torch.no_grad()
def run_match(
    pym: PYM,
    img_mod_t: torch.Tensor,
    img_ref_t: torch.Tensor,
    ransac_thr: float,
    ransac_max_iters: int,
    confidence: float,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]
]:
    kpts_mod_t, kpts_ref_t, scores_t = pym.match(img_mod_t, img_ref_t)

    kpts_mod = kpts_mod_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
    kpts_ref = kpts_ref_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
    scores = scores_t.detach().cpu().numpy().astype(np.float32, copy=False)

    if kpts_mod.shape[0] < 8:
        return kpts_mod, kpts_ref, scores, None, None

    F, mask = cv2.findFundamentalMat(
        kpts_mod,
        kpts_ref,
        method=cv2.USAC_MAGSAC,
        confidence=float(confidence),
        maxIters=int(ransac_max_iters),
        ransacReprojThreshold=float(ransac_thr),
    )

    if F is None or mask is None:
        return kpts_mod, kpts_ref, scores, None, None

    return kpts_mod, kpts_ref, scores, F, mask.reshape(-1).astype(bool)


def save_originals(
    out_path: Path, mod_img_bgr: np.ndarray, ref_img_gray: np.ndarray, show: bool
) -> None:
    mod_rgb = (
        torch.from_numpy(mod_img_bgr[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
    )
    ref_t = torch.from_numpy(ref_img_gray).unsqueeze(0).float() / 255.0
    plt.figure(figsize=(12, 6))
    plot_images([ref_t, mod_rgb], titles=["Reference", "Modality"])
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=300)
    if show:
        plt.show()
    plt.close()


def save_matches(
    out_path: Path,
    ref_img_gray: np.ndarray,
    translated_gray: torch.Tensor,
    kpts_mod: np.ndarray,
    kpts_ref: np.ndarray,
    inlier_mask: Optional[np.ndarray],
    show: bool,
) -> None:
    ref_t = torch.from_numpy(ref_img_gray).unsqueeze(0).float() / 255.0
    trans_t = translated_gray[0].detach().cpu()
    plt.figure(figsize=(12, 6))
    plot_images([ref_t, trans_t], titles=["Reference", "Translated"])
    if inlier_mask is None:
        plot_matches(kpts_ref, kpts_mod, lw=0.2)
    else:
        plot_matches(
            kpts_ref[inlier_mask], kpts_mod[inlier_mask], color="yellow", lw=0.2
        )
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=300)
    if show:
        plt.show()
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(prog="match_pair.py")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt-g", type=str, required=True)
    ap.add_argument("--ckpt-d", type=str, required=True)
    ap.add_argument("--img-modality", type=str, required=True)
    ap.add_argument("--img-reference", type=str, required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--ransac-thr", type=float, default=1.0)
    ap.add_argument("--ransac-max-iters", type=int, default=1_000_000)
    ap.add_argument("--confidence", type=float, default=0.999999)
    ap.add_argument("--outdir", type=str, default="./out")
    ap.add_argument("--save-npz", action="store_true")
    ap.add_argument("--save-json", action="store_true")
    ap.add_argument("--save-viz", action="store_true")
    ap.add_argument("--viz-format", type=str, default="png", choices=["png", "pdf"])
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    _ensure_dir(outdir)

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )

    pym = PYM(args.config)
    pym.load_weights(args.ckpt_g, args.ckpt_d)
    pym.eval()
    pym.to(device)

    mod_img_bgr, mod_t = _load_modality_image(Path(args.img_modality), max_side=640)
    ref_img_gray, ref_t = _load_reference_gray(Path(args.img_reference), max_side=640)
    mod_t = mod_t.to(device)
    ref_t = ref_t.to(device)

    kpts_mod, kpts_ref, scores, F, inlier_mask = run_match(
        pym=pym,
        img_mod_t=mod_t,
        img_ref_t=ref_t,
        ransac_thr=args.ransac_thr,
        ransac_max_iters=args.ransac_max_iters,
        confidence=args.confidence,
    )

    n_matches = int(kpts_mod.shape[0])
    if inlier_mask is None:
        n_inliers = 0
        inlier_ratio = 0.0
        F_list = None
    else:
        n_inliers = int(inlier_mask.sum())
        inlier_ratio = float(n_inliers / max(1, n_matches))
        F_list = F.tolist() if F is not None else None

    summary = MatchResult(
        n_matches=n_matches, n_inliers=n_inliers, inlier_ratio=inlier_ratio, F=F_list
    )
    print(json.dumps(asdict(summary), indent=2))

    if args.save_npz:
        np.savez_compressed(
            outdir / "matches.npz",
            kpts_mod=kpts_mod.astype(np.float32),
            kpts_ref=kpts_ref.astype(np.float32),
            scores=scores.astype(np.float32),
            inlier_mask=(
                inlier_mask.astype(np.uint8) if inlier_mask is not None else None
            ),
            F=(F.astype(np.float64) if F is not None else None),
            img_modality=str(Path(args.img_modality)),
            img_reference=str(Path(args.img_reference)),
        )

    if args.save_json:
        (outdir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))

    if args.save_viz or args.show:
        save_originals(
            outdir / f"originals.{args.viz_format}",
            mod_img_bgr,
            ref_img_gray,
            args.show,
        )

        translated = pym.translate(mod_t)
        if translated.ndim == 3:
            translated = translated.unsqueeze(1)

        save_matches(
            outdir / f"matches.{args.viz_format}",
            ref_img_gray=ref_img_gray,
            translated_gray=translated,
            kpts_mod=kpts_mod,
            kpts_ref=kpts_ref,
            inlier_mask=inlier_mask,
            show=args.show,
        )


if __name__ == "__main__":
    main()
