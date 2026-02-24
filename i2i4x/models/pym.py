import sys
from pathlib import Path

import loguru
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from x_unet import XUnet

from i2i4x.models.matcher import Matcher
from i2i4x.utils.img_io import gan_to_img_range, img_to_gan_range

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2]
ELOFTR = REPO_ROOT / "third_party" / "EfficientLoFTR"

_p = str(ELOFTR)
if _p not in sys.path:
    sys.path.insert(0, _p)

from src.loftr.loftr_module.transformer import LocalFeatureTransformer
from src.utils.misc import detect_NaN


class PYMDiscriminator(nn.Module):
    def __init__(self, cfg):
        super(PYMDiscriminator, self).__init__()
        self.cfg = cfg
        self.pym_vt = PYMVerificationTransformer()

    @staticmethod
    def _downsample_mask(mask, scale=0.125):
        if mask is None:
            return None
        return F.interpolate(
            mask.float(),
            scale_factor=scale,
            mode="nearest",
            recompute_scale_factor=False,
        ).bool()[0]

    def verify(self, kpts0, kpts1, feat0, feat1, mask0=None, mask1=None):
        with torch.no_grad():
            ts_mask_0 = self._downsample_mask(mask0)
            ts_mask_1 = self._downsample_mask(mask1)

            i_ids = ((kpts0[:, :, 1] // 8) * 80 + kpts0[:, :, 0] // 8).long()
            j_ids = ((kpts1[:, :, 1] // 8) * 80 + kpts1[:, :, 0] // 8).long()

        pym_scores = self.pym_vt(feat0, feat1, ts_mask_0, ts_mask_1, i_ids, j_ids)
        return pym_scores

    def g_adv_loss(self, data_fake):
        fake_logits = self.forward(data_fake)
        fake_loss = F.softplus(-fake_logits).mean()
        return fake_loss

    def d_adv_loss(self, data_real, data_fake):
        real_logits = self.forward(data_real)
        fake_logits = self.forward(data_fake)

        real_loss = F.softplus(-real_logits).mean()
        fake_loss = F.softplus(fake_logits).mean()
        adversarial_loss = (real_loss + fake_loss) / 2

        return adversarial_loss, fake_loss, real_loss, real_logits.sum()

    def forward(self, data):
        return self.verify(
            data["kpts0"],
            data["kpts1"],
            data["feat0"],
            data["feat1"],
            data["mask0"],
            data["mask1"],
        )


class PYMVerificationTransformer(nn.Module):
    def __init__(self):
        super(PYMVerificationTransformer, self).__init__()

        self.config = {
            "mp": False,
            "half": False,
            "coarse": {
                "d_model": 256,
                "nhead": 8,
                "layer_names": ["self", "cross"] * 4,
                "agg_size0": 4,
                "agg_size1": 4,
                "rope": True,
                "no_flash": False,
                "npe": [640, 640, 640, 640],
            },
            "replace_nan": True,
        }

        self.loftr_coarse = LocalFeatureTransformer(self.config)

    def forward(self, feat_0, feat_1, mask_0, mask_1, i_ids, j_ids):
        feat_0, feat_1 = self.loftr_coarse(feat_0, feat_1, mask_0, mask_1)

        feat_0 = rearrange(feat_0, "n c h w -> n (h w) c")
        feat_1 = rearrange(feat_1, "n c h w -> n (h w) c")

        if self.config["replace_nan"] and (
            torch.any(torch.isnan(feat_0)) or torch.any(torch.isnan(feat_1))
        ):
            detect_NaN(feat_0, feat_1)

        feat_0, feat_1 = map(lambda t: t / (t.shape[-1] ** 0.5), (feat_0, feat_1))

        feat_0 = torch.gather(
            feat_0, 1, i_ids.unsqueeze(-1).expand(-1, -1, feat_0.size(-1))
        )
        feat_1 = torch.gather(
            feat_1, 1, j_ids.unsqueeze(-1).expand(-1, -1, feat_1.size(-1))
        )

        return torch.einsum("nli,nli->nl", feat_0, feat_1)


class PYM(torch.nn.Module):
    def __init__(self, path_config, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.cfg = omegaconf.OmegaConf.load(path_config)
        loguru.logger.info(self.cfg)

        self.M = self._prepare_m()
        self.G = self._prepare_g()
        self.D = self._prepare_d()

    @torch.no_grad()
    def load_weights(self, path_weights_g, path_weights_d):
        self.G.load_state_dict(
            torch.load(path_weights_g, weights_only=True), strict=True
        )
        self.D.load_state_dict(
            torch.load(path_weights_d, weights_only=True), strict=True
        )

    @torch.no_grad()
    def save_weights(self, path_weights_g, path_weights_d):
        torch.save(self.G.state_dict(), path_weights_g)
        torch.save(self.D.state_dict(), path_weights_d)

    @staticmethod
    def _assert_img01_range(x, eps=1.0e-3):
        assert x.min() >= 0 - eps and x.max() <= 1 + eps

    @staticmethod
    def _pad_to_size_const(x, size, value=0):
        _, _, h, w = x.shape
        if h == size and w == size:
            return x
        dh = max(size - h, 0)
        dw = max(size - w, 0)
        return F.pad(x, (0, dw, 0, dh), mode="constant", value=value)[
            :, :, :size, :size
        ]

    def translate(self, image0, mask0=None):
        N, C, H, W = image0.shape

        self._assert_img01_range(image0)

        image0_in = img_to_gan_range(image0.clone())

        if C != self.cfg.GEN_IN_CHANNELS:
            if C == 1:
                image0_in = image0_in.repeat_interleave(self.cfg.GEN_IN_CHANNELS, dim=1)

        if mask0 is not None and mask0.shape != (N, 1, H, W):
            raise RuntimeError(
                f"Full-size mask must have shape {(N, 1, H, W)}, got {mask0.shape}"
            )

        if H != self.cfg.SIZE or W != self.cfg.SIZE:
            delta_H = max(self.cfg.SIZE - H, 0)
            delta_W = max(self.cfg.SIZE - W, 0)

            image0_in = F.pad(image0_in, (0, delta_W, 0, delta_H), mode="reflect")[
                :, :, : self.cfg.SIZE, : self.cfg.SIZE
            ]

            if mask0 is not None:
                mask0 = F.pad(
                    mask0,
                    (0, delta_W, 0, delta_H),
                    mode="constant",
                    value=0,
                )[:, :, : self.cfg.SIZE, : self.cfg.SIZE]

        image0_out = torch.sum(self.G(image0_in), dim=1, keepdim=True)
        image0_out = gan_to_img_range(image0_out[:, :, :H, :W]).clip(0, 1)

        if mask0 is not None:
            image0_out = torch.where(
                mask0 > 0,
                image0_out,
                torch.zeros_like(image0_out, device=mask0.device),
            )

        return image0_out

    def prepare_data(self, image0, image1, mask0, mask1, kpts0, kpts1):
        feat0, feat1 = self.M.backbone(image0, image1)
        return {
            "feat0": feat0,
            "feat1": feat1,
            "mask0": mask0,
            "mask1": mask1,
            "kpts0": kpts0,
            "kpts1": kpts1,
        }

    def _match(self, image0, image1, mask0=None, mask1=None, verify=False, trim=False):
        N, C, H, W = image0.shape

        self._assert_img01_range(image0)
        self._assert_img01_range(image1)

        if not self.cfg.DEBUG_PASSTHROUGH:
            image0_translated = self.translate(image0, mask0)
        else:
            image0_translated = image0.mean(dim=1, keepdim=True)

        if self.cfg.MATCHER_NAME == "ELoFTR" or self.cfg.MATCHER_NAME == "LG":
            if mask0 is None:
                mask0 = torch.ones_like(image0_translated)
            if mask1 is None:
                mask1 = torch.ones_like(image1)

            if H != self.cfg.SIZE or W != self.cfg.SIZE:
                image0_translated = self._pad_to_size_const(
                    image0_translated, self.cfg.SIZE, value=0
                )
                mask0 = self._pad_to_size_const(mask0, self.cfg.SIZE, value=0)

            if H != self.cfg.SIZE or W != self.cfg.SIZE:
                image1_padded = self._pad_to_size_const(image1, self.cfg.SIZE, value=0)
                mask1 = self._pad_to_size_const(mask1, self.cfg.SIZE, value=0)
            else:
                image1_padded = image1

            if mask0 is not None:
                image0_translated = torch.where(
                    mask0 > 0,
                    image0_translated,
                    torch.zeros_like(image0_translated, device=mask0.device),
                )

            if mask1 is not None:
                image1_padded = torch.where(
                    mask1 > 0,
                    image1_padded,
                    torch.zeros_like(image1_padded, device=mask1.device),
                )

            kpts0, kpts1, feat0, feat1, scores = self.M.match(
                image0_translated,
                image1_padded,
                mask0,
                mask1,
                return_features=trim or verify,
            )
        else:
            kpts0, kpts1, feat0, feat1, scores = self.M.match(
                image0_translated,
                image1,
                mask0,
                mask1,
                return_features=trim or verify,
            )

        if trim or verify:
            pym_scores = self.verify(kpts0, kpts1, feat0, feat1, mask0, mask1)
            if trim:
                kpts0, kpts1, scores, pym_scores = self.trim(
                    kpts0, kpts1, scores, pym_scores
                )

        return kpts0, kpts1, scores

    def match(self, image0, image1, mask0=None, mask1=None, verify=False, trim=False):
        with torch.no_grad():
            return self._match(
                image0=image0,
                image1=image1,
                mask0=mask0,
                mask1=mask1,
                verify=verify,
                trim=trim,
            )

    def verify(self, kpts0, kpts1, feat0, feat1, mask0=None, mask1=None):
        return self.D.verify(kpts0, kpts1, feat0, feat1, mask0, mask1)

    def trim(self, kpts0, kpts1, scores, pym_scores):
        assert kpts0.shape[0] == 1
        trim_mask = pym_scores[0, :] > self.cfg.PYM_SCORE_THRESH
        return (
            kpts0[:, trim_mask],
            kpts1[:, trim_mask],
            scores[:, trim_mask],
            pym_scores[:, trim_mask],
        )

    def forward(self, data):
        if data["img0_is_modal"]:
            kpts0, kpts1, scores = self.match(
                data["image0"],
                data["image1"],
                data.get("mask0", None),
                data.get("mask1", None),
                False,
                False,
            )
            data["mkpts0_f"] = kpts0[0]
            data["mkpts1_f"] = kpts1[0]
            data["mconf"] = scores[0]
        else:
            kpts1, kpts0, scores = self.match(
                data["image1"],
                data["image0"],
                data.get("mask1", None),
                data.get("mask0", None),
                False,
                False,
            )
            data["mkpts0_f"] = kpts0[0]
            data["mkpts1_f"] = kpts1[0]
            data["mconf"] = scores[0]
        return data

    @torch.no_grad()
    def _prepare_m(self):
        return Matcher(self.cfg)

    @torch.no_grad()
    def _prepare_g(self):
        return torch.nn.Sequential(
            XUnet(
                dim=self.cfg.GEN_DIM,
                channels=self.cfg.GEN_IN_CHANNELS,
                out_dim=self.cfg.GEN_OUT_CHANNELS,
                dim_mults=(1, 2, 4, 8, 8, 8),
                num_blocks_per_stage=(1, 1, 1, 1, 1, 1),
                num_self_attn_per_stage=(0, 0, 0, 0, 0, 1),
                nested_unet_depths=(0, 0, 0, 0, 0, 0),
                consolidate_upsample_fmaps=False,
                weight_standardize=False,
                use_convnext=False,
            ),
            torch.nn.Tanh(),
        )

    @torch.no_grad()
    def _prepare_d(self):
        return PYMDiscriminator(self.cfg)
