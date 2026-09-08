# Vendored from ZPressor (https://github.com/ziplab/ZPressor, MIT License).
import torch


def center_filter(x, center_views, is_view_list=False):
    """Select ``center_views`` along the view axis of ``x``.

    Args:
        x: tensor of shape (batch, views, ...) or a list of such tensors.
        center_views: index tensor of shape (batch, num_center_views).
    """
    if center_views is None:
        return x
    if not is_view_list and isinstance(x, list):
        return [center_filter(x_i, center_views) for x_i in x]
    if is_view_list:
        assert isinstance(x, list)
        x = torch.stack(x, dim=1)

    batch_size = x.size(0)
    batch_idx = torch.arange(batch_size, device=x.device).view(-1, 1)
    output_x = x[batch_idx, center_views]
    if is_view_list:
        output_x = output_x.unbind(1)
    return output_x
