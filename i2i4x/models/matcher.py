import sys
from copy import deepcopy
from pathlib import Path

import torch
from torchvision.transforms import ToPILImage

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2]
ELOFTR = REPO_ROOT / "third_party" / "EfficientLoFTR"

_p = str(ELOFTR)
if _p not in sys.path:
    sys.path.insert(0, _p)

from src.utils.misc import lower_config
from src.loftr.utils.supervision import spvs_coarse, spvs_fine
from src.losses.loftr_loss import LoFTRLoss
from src.loftr import LoFTR, full_default_cfg, reparameter
from src.config.default import get_cfg_defaults
from src.loftr.utils.full_config import _CN

from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

from romatch import roma_outdoor


def load_loftr_matcher(path_weights):
    matcher = LoFTR(config=deepcopy(full_default_cfg))
    ckpt = torch.load(path_weights, map_location="cpu", weights_only=False)
    matcher.load_state_dict(ckpt["state_dict"])
    matcher = reparameter(matcher)
    defaults = get_cfg_defaults()
    defaults.LOFTR.merge_from_other_cfg(_CN)
    return matcher, defaults


class Matcher(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        name = getattr(self.cfg, "MATCHER_NAME", None)
        if name not in {"ELoFTR", "LG", "RoMA"}:
            raise ValueError(f"Unknown MATCHER_NAME: {name}")

        self._to_pil = ToPILImage()

        if name == "ELoFTR":
            loftr, loftr_config = load_loftr_matcher(self.cfg.ELOFTR_PATH_WEIGHTS)
            loftr.train()
            loftr.coarse_matching.thr = 0.0
            loftr.coarse_matching.train_coarse_percent = (
                self.cfg.ELOFTR_TRAIN_COARSE_PERCENT
            )
            loftr.coarse_matching.train_pad_num_gt_min = (
                self.cfg.ELOFTR_TRAIN_PAD_NUM_GT_MIN
            )

            self.eloftr = torch.nn.ModuleDict(
                {
                    "loftr": loftr,
                    "loss": LoFTRLoss(lower_config(loftr_config)),
                }
            )
            self.eloftr_config = loftr_config

        elif name == "LG":
            sp_conf = {
                "descriptor_dim": 256,
                "nms_radius": 4,
                "max_num_keypoints": 2048,
                "detection_threshold": 0.0005,
                "remove_borders": 4,
            }
            lg_conf = {
                "name": "lightglue",
                "input_dim": 256,
                "descriptor_dim": 256,
                "add_scale_ori": False,
                "n_layers": 9,
                "num_heads": 4,
                "flash": True,
                "mp": False,
                "depth_confidence": -1,
                "width_confidence": -1,
                "filter_threshold": 0.1,
                "weights": None,
            }
            self.lg = torch.nn.ModuleDict(
                {
                    "extractor": SuperPoint(**sp_conf),
                    "matcher": LightGlue(features="superpoint", **lg_conf),
                }
            )
            self.eval()

        else:
            self.roma = roma_outdoor(device="cuda")
            self.eval()

    @staticmethod
    def _downsample_mask(mask, scale=0.125):
        if mask is None:
            return None
        if mask.dim() == 2:
            mask = mask[None, None]
        elif mask.dim() == 3:
            mask = mask[:, None] if mask.size(1) != 1 else mask[None]
        elif mask.dim() == 4:
            pass
        else:
            raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

        if mask.size(0) != 1:
            raise ValueError(f"match() expects batch size 1 masks, got {mask.size(0)}")

        ds = torch.nn.functional.interpolate(
            mask.float(),
            scale_factor=scale,
            mode="nearest",
            recompute_scale_factor=False,
        ).bool()
        return ds[0]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.MATCHER_NAME == "ELoFTR":
            self.eloftr["loftr"].fine_matching.validate = not mode
            return self
        if mode:
            raise NotImplementedError()
        return self

    def backbone(self, image0, image1):
        if self.cfg.MATCHER_NAME == "ELoFTR":
            ret = self.eloftr["loftr"].backbone(torch.cat([image0, image1], dim=0))
            feats_c = ret["feats_c"]
            feat_c0, feat_c1 = feats_c.split(image0.size(0))
            return feat_c0, feat_c1
        if self.cfg.MATCHER_NAME == "LG":
            raise NotImplementedError()
        raise NotImplementedError()

    def match(self, image0, image1, mask0, mask1, return_features=True):
        name = self.cfg.MATCHER_NAME

        if name == "ELoFTR":
            data = {
                "image0": image0,
                "image1": image1,
                "mask0": self._downsample_mask(mask0),
                "mask1": self._downsample_mask(mask1),
            }
            self.eloftr["loftr"](data)

            kpts0 = data["mkpts0_f"].unsqueeze(0)
            kpts1 = data["mkpts1_f"].unsqueeze(0)
            scores = data["mconf"].unsqueeze(0)

            feat0 = feat1 = None
            if return_features:
                feat0, feat1 = self.backbone(image0, image1)

            return kpts0, kpts1, feat0, feat1, scores

        if name == "LG":
            feats0 = self.lg["extractor"].extract(image0)
            feats1 = self.lg["extractor"].extract(image1)
            matches01 = self.lg["matcher"]({"image0": feats0, "image1": feats1})

            feats0, feats1, matches01 = [rbd(x) for x in (feats0, feats1, matches01)]
            matches = matches01["matches"]
            points0 = feats0["keypoints"][matches[..., 0]]
            points1 = feats1["keypoints"][matches[..., 1]]
            scores = matches01["scores"].unsqueeze(0)

            return points0.unsqueeze(0), points1.unsqueeze(0), feats0, feats1, scores

        img0 = image0.squeeze(0)
        img1 = image1.squeeze(0)
        W_A, H_A = img0.size(2), img0.size(1)
        W_B, H_B = img1.size(2), img1.size(1)

        img0_pil = self._to_pil(img0).convert("RGB")
        img1_pil = self._to_pil(img1).convert("RGB")

        warp, certainty = self.roma.match(img0_pil, img1_pil)
        matches, certainty = self.roma.sample(warp, certainty, num=2048)
        kptsA, kptsB = self.roma.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)

        return (
            kptsA.unsqueeze(0),
            kptsB.unsqueeze(0),
            None,
            None,
            certainty.unsqueeze(0),
        )

    def loss(self, image0, image1, batch, need_aux=False):
        if self.cfg.MATCHER_NAME != "ELoFTR":
            raise NotImplementedError()

        data = {
            "image0": image0,
            "depth0": batch["depth0"],
            "image1": image1,
            "depth1": batch["depth1"],
            "mask0": batch["mask0"],
            "mask1": batch["mask1"],
            "T_0to1": batch["T_0to1"],
            "T_1to0": batch["T_1to0"],
            "K0": batch["K0"],
            "K1": batch["K1"],
            "dataset_name": batch["dataset_name"],
            "scene_id": batch["scene_id"],
            "pair_id": batch["pair_id"],
            "pair_names": batch["pair_names"],
            "scale0": batch["scale0"],
            "scale1": batch["scale1"],
        }

        with torch.no_grad():
            spvs_coarse(data, self.eloftr_config)

        self.eloftr["loftr"](data)

        with torch.no_grad():
            spvs_fine(data, self.eloftr_config)

        self.eloftr["loss"](data)

        if need_aux:
            return data["loss"], data
        return data["loss"]
