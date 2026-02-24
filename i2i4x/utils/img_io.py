import torch
import torch.nn.functional as F


def img_to_shape(img, shape, mask=False):
    if img.shape[2:] != shape and not mask:
        return F.interpolate(
            img, size=shape, mode="bilinear", align_corners=False, antialias=True
        )
    if img.shape[2:] != shape and mask:
        return F.interpolate(
            img,
            size=shape,
            mode="nearest",
        )

    return img


def img_to_gan_range(img, img_range=[0, 1], gan_range=[-1, 1]):
    if img_range != [0, 1]:
        img = (img - img_range[0]) / (img_range[1] - img_range[0])
    return img * (gan_range[1] - gan_range[0]) + gan_range[0]


def gan_to_img_range(img, img_range=[0, 1], gan_range=[-1, 1]):
    img = (img - gan_range[0]) / (gan_range[1] - gan_range[0])
    if img_range == [0, 1]:
        return img
    return img * (img_range[1] - img_range[0]) + img_range[0]


def make_blackout_mask(B, H, W, patch_size=16, mask_ratio=0.75, device="cpu"):
    """
    Generate a batch of binary blackout masks for (B, C, H, W) images.
    Each mask masks out 75% of the 16x16 patches in each image.

    Returns:
        masks: Tensor of shape (B, 1, H, W), where 1 = mask (blackout), 0 = keep.
               Can be broadcasted to (B, C, H, W) for masking images.
    """
    assert (
        H % patch_size == 0 and W % patch_size == 0
    ), "H and W must be divisible by patch_size"

    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    total_patches = num_patches_h * num_patches_w
    num_mask = int(mask_ratio * total_patches)

    # For each image in batch, create a randomized patch mask
    masks = []
    for _ in range(B):
        patch_mask = torch.zeros(total_patches, dtype=torch.bool, device=device)
        patch_mask[:num_mask] = 1
        patch_mask = patch_mask[torch.randperm(total_patches)]
        patch_mask = patch_mask.view(num_patches_h, num_patches_w)
        # Upsample to (H, W)
        mask = patch_mask.repeat_interleave(patch_size, dim=0).repeat_interleave(
            patch_size, dim=1
        )
        masks.append(mask)

    # Stack and add channel dimension (B, 1, H, W)
    masks = torch.stack(masks, dim=0).unsqueeze(1)

    return masks
