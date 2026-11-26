import numpy as np
import pytest
from PIL import Image

from scenario_checker.metrics import image_metrics, silhouette_iou


def test_mask_iou_and_empty_masks():
    a = np.array([[1, 0], [0, 0]])
    b = np.array([[1, 1], [0, 0]])
    assert silhouette_iou(a, b) == 0.5
    assert silhouette_iou(a * 0, b * 0) == 1
    assert silhouette_iou(a, b * 0) == 0


def test_equal_outline_can_hide_wrong_object_colors(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGBA", (8, 8), (204, 31, 41, 255)).save(a)
    Image.new("RGBA", (8, 8), (31, 89, 217, 255)).save(b)
    result = image_metrics(a, b)
    assert result["silhouette_iou"] == 1
    assert result["color_region_mean_iou"] == 0


def test_different_resolutions_fail_instead_of_resizing(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGBA", (8, 8)).save(a)
    Image.new("RGBA", (9, 9)).save(b)
    with pytest.raises(ValueError):
        image_metrics(a, b)
