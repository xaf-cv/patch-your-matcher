# Patch Your Matcher: Correspondence-Aware Image-to-Image Translation Unlocks Cross-Modal Matching via Single-Modality Priors

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI - Python Version](https://img.shields.io/badge/python-3.10-blue)]()
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

### [Project page](https://xaf-cv.github.io/pym/) | [Paper](https://openaccess.thecvf.com/content/WACV2026/papers/Frolov_Patch_Your_Matcher_Correspondence-Aware_Image-to-Image_Translation_Unlocks_Cross-Modal_Matching_via_WACV_2026_paper.pdf)

> Patch Your Matcher: Correspondence-Aware Image-to-Image Translation Unlocks Cross-Modal Matching via Single-Modality
> Priors
> [Anton Frolov](https://scholar.google.com/citations?user=pRXScjgAAAAJ&hl=en), [Volker Rodehorst](https://scholar.google.com/citations?user=gHbZrk8AAAAJ&hl=de&oi=ao)
> WACV 2026


[![demo](assets/teaser.jpg)](assets/teaser.jpg)

## Installation

### From source

```
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install the repository
git clone --recurse-submodules [patch-your-matcher]
cd patch-your-matcher

poetry install
```

## Usage

Check out [example_match.py](examples/example_match.py) to get the idea how to use our models.

Try out patched matching with original ELoFTR:

```
 python examples/example_match.py \
  --config configs/pym_eloftr.yaml \
  --ckpt-g weights/pym-depth-G.ckpt \
  --ckpt-d weights/pym-depth-D.ckpt \
  --img-modality examples/sample_D.jpg \
  --img-reference examples/sample_ref.jpg \
  --outdir ./out_eloftr --save-viz --save-npz --save-json
```

or LightGlue:

```
  python examples/example_match.py \
  --config configs/pym_lg.yaml \
  --ckpt-g weights/pym-depth-G.ckpt \
  --ckpt-d weights/pym-depth-D.ckpt \
  --img-modality examples/sample_D.jpg \
  --img-reference examples/sample_ref.jpg \
  --outdir ./out_lg --save-viz --save-npz --save-json
```

or RoMA:

```
  python examples/example_match.py \
  --config configs/pym_roma.yaml \
  --ckpt-g weights/pym-depth-G.ckpt \
  --ckpt-d weights/pym-depth-D.ckpt \
  --img-modality examples/sample_D.jpg \
  --img-reference examples/sample_ref.jpg \
  --outdir ./out_roma --save-viz --save-npz --save-json
```

## Qualitative sequences, ELoFTR vs PYM+ELoFTR

<details>
  <summary>[Synthetic MegaDepth (Infrared)]</summary>

[![demo](assets/MDSyn_IR_comp.gif)](assets/MDSyn_IR_comp.gif)

</details>


<details>
  <summary>[Synthetic MegaDepth (Depth)]</summary>

[![demo](assets/MDSyn_D_comp.gif)](assets/MDSyn_D_comp.gif)

</details>


<details>
  <summary>[Synthetic MegaDepth (Normals)]</summary>

[![demo](assets/MDSyn_N_comp.gif)](assets/MDSyn_N_comp.gif)

</details>


<details>
  <summary>[Synthetic MegaDepth (Event)]</summary>

[![demo](assets/MDSyn_E_comp.gif)](assets/MDSyn_E_comp.gif)

</details>

<details>
  <summary>[METU-VisTIR (Infrared)]</summary>

[![demo](assets/METU-VisTIR_cloudy-IR_comp.gif)](assets/METU-VisTIR_cloudy-IR_comp.gif) [![demo](assets/METU_VisTIR_sunny-IR_comp.gif)](assets/METU_VisTIR_sunny-IR_comp.gif)

</details>

<details>
  <summary>[DIODE (Depth)]</summary>

[![demo](assets/DIODE_D_comp.gif)](assets/DIODE_D_comp.gif)

</details>

<details>
  <summary>[DSEC (Event)]</summary>

[![demo](assets/DSEC_city_02_a_E_comp.gif)](assets/DSEC_city_02_a_E_comp.gif) [![demo](assets/DSEC_thun_01_a_E_comp.gif)](assets/DSEC_thun_01_a_E_comp.gif) [![demo](assets/DSEC_interlaken_00_c_E_comp.gif)](assets/DSEC_interlaken_00_c_E_comp.gif)

</details>

## TODO List

Stay tuned for the complete training and evaluation code!

- [ ] Training code
- [ ] Evaluation code



## Citation

```
@InProceedings{pym_2026,
    author    = {Frolov, Anton and Rodehorst, Volker},
    title     = {Patch Your Matcher: Correspondence-Aware Image-to-Image Translation Unlocks Cross-Modal Matching via Single-Modality Priors},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {March},
    year      = {2026},
    pages     = {7913-7924}
}
```

## Acknowledgements

This project builds on excellent open-source work from the community:

- **[x-unet](https://github.com/lucidrains/x-unet)**: provides the generator U-Net architecture

- **Efficient LoFTR (ELoFTR)**: **[paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_Efficient_LoFTR_Semi-Dense_Local_Feature_Matching_with_Sparse-Like_Speed_CVPR_2024_paper.html)** · **[code](https://github.com/zju3dv/EfficientLoFTR)**: PYM training is supervised by the publicly available ELoFTR model ("eloftr_outdoor"), its LoFTR-style matching module is used to implement the discriminator, and it is also available as an optional matcher

- **LightGlue**: **[paper](https://openaccess.thecvf.com/content/ICCV2023/html/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.html)** · **[code](https://github.com/cvg/LightGlue)**: included as an optional sparse matcher

- **RoMa**: **[paper](https://openaccess.thecvf.com/content/CVPR2024/html/Edstedt_RoMa_Robust_Dense_Feature_Matching_CVPR_2024_paper.html)** · **[code](https://github.com/Parskatt/RoMa)**: included as an optional dense matcher

If you use any of these components in your own work, please cite the corresponding papers and follow each project’s license terms.
## Copyright

```
Copyright 2026 [Anton Frolov, Volker Rodehorst, Bauhaus-Universität Weimar]

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
