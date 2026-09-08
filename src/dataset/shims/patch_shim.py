from ..types import BatchedExample, BatchedViews
import torch

def apply_patch_shim_to_views(views: BatchedViews, patch_size: int, h_new:int=None, w_new:int=None) -> BatchedViews:
    _, _, _, h, w = views["image"].shape

    # Image size must be even so that naive center-cropping does not cause misalignment.
    assert h % 2 == 0 and w % 2 == 0

    h_new = (h // patch_size) * patch_size if h_new is None else h_new
    row = (h - h_new) // 2 if h >= h_new else (h_new - h) // 2
    w_new = (w // patch_size) * patch_size if w_new is None else w_new
    col = (w - w_new) // 2 if w >= w_new else (w_new - w) // 2

    # Center-crop the image.
    if h_new > h or w_new > w:
        image = torch.zeros(views["image"].shape[0], views["image"].shape[1], views["image"].shape[2], h_new, w_new).type_as(views["image"])
        image[:, :, :, row : row + h, col : col + w] = views["image"]
        # Adjust the intrinsics to account for the cropping.
        intrinsics = views["intrinsics"].clone()
        intrinsics[:, :, 0, 0] *= w / w_new  # fx
        intrinsics[:, :, 1, 1] *= h / h_new  # fy
    else:
        image = views["image"][:, :, :, row : row + h_new, col : col + w_new]
        # Adjust the intrinsics to account for the cropping.
        intrinsics = views["intrinsics"].clone()
        intrinsics[:, :, 0, 0] *= w / w_new  # fx
        intrinsics[:, :, 1, 1] *= h / h_new  # fy

    return {
        **views,
        "image": image,
        "intrinsics": intrinsics,
    }


def apply_patch_shim(batch: BatchedExample, patch_size: int) -> BatchedExample:
    """Crop images in the batch so that their dimensions are cleanly divisible by the
    specified patch size.
    """
    return {
        **batch,
        "context": apply_patch_shim_to_views(batch["context"], patch_size),
        "target": apply_patch_shim_to_views(batch["target"], patch_size),
    }