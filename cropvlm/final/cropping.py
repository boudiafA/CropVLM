"""Four fixed crop views, with no model, resizing or annotation access.

Original-image boxes use continuous xyxy coordinates: floor left/top, ceil
right/bottom, then clip to the image. This intentionally adds no SAM-specific
inclusive-coordinate +1. The exact prepared-image integer rectangle is kept
for the legacy control. All returned images are RGB, ready for the same CLIP
preprocessor. Padding preserves every crop pixel before that preprocessor.
"""
import math

import numpy as np
from PIL import Image

PAD_RGB = (122, 117, 104)
VIEW_NAMES = ("legacy_center", "raw_resized_pad", "raw_original_pad", "refined_original_pad")


def _image_size(image_size):
    if len(image_size) != 2:
        raise ValueError("Image size must be (width, height)")
    width, height = image_size
    if int(width) != width or int(height) != height or min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive integers")
    return int(width), int(height)


def bounds_for_box(box, image_size):
    """Continuous xyxy -> clipped integer floor/ceil bounds, with no +1.

    Invalid, inverted or fully off-image boxes are rejected. Inventing a
    fallback pixel would change the fixed proposal rather than preserve it.
    """
    width, height = _image_size(image_size)
    values = np.asarray(box, dtype=np.float64)
    if values.shape != (4, ) or not np.isfinite(values).all():
        raise ValueError("Box must contain four finite xyxy coordinates")
    x1, y1, x2, y2 = values.tolist()
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box must have positive continuous width and height")
    bounds = (max(0, min(width, math.floor(x1))), max(0, min(height, math.floor(y1))),
              max(0, min(width, math.ceil(x2))), max(0, min(height, math.ceil(y2))))
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("Clipping leaves an empty crop")
    return bounds


def _prepared_bounds(rectangle, prepared_size):
    width, height = _image_size(prepared_size)
    values = np.asarray(rectangle, dtype=np.float64)
    if values.shape != (4, ) or not np.isfinite(values).all() or not np.equal(
            values, np.floor(values)).all():
        raise ValueError("Prepared rectangle must contain four integer coordinates")
    x1, y1, x2, y2 = map(int, values)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Prepared rectangle must be nonempty and inside its image")
    return x1, y1, x2, y2


def _padding(size):
    width, height = _image_size(size)
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    return left, top, side - width - left, side - height - top


def square_pad(image):
    """Center RGB content on the fixed approximate-CLIP-mean color canvas."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image")
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    width, height = _image_size(rgb.size)
    left, top, _, _ = _padding(rgb.size)
    side = max(width, height)
    result = Image.new("RGB", (side, side), PAD_RGB)
    result.paste(rgb, (left, top))
    return result


def crop_views(original_rgb, prepared_rgb, raw_rectangle, raw_box, refined_box):
    """Return the four predeclared PIL RGB views without resampling.

    Image decoding and orientation belong to the caller: its original and
    prepared images must already share the coordinate systems of the boxes.
    Conversion from grayscale/palette/RGBA to RGB is explicit, without an
    implicit EXIF transpose that could invalidate those coordinates.
    """
    if not isinstance(original_rgb, Image.Image) or not isinstance(prepared_rgb, Image.Image):
        raise TypeError("Both image inputs must be PIL images")
    original = original_rgb if original_rgb.mode == "RGB" else original_rgb.convert("RGB")
    prepared = prepared_rgb if prepared_rgb.mode == "RGB" else prepared_rgb.convert("RGB")
    prepared_bounds = _prepared_bounds(raw_rectangle, prepared.size)
    original_bounds = bounds_for_box(raw_box, original.size)
    refined_bounds = bounds_for_box(refined_box, original.size)
    legacy = prepared.crop(prepared_bounds)
    return dict(legacy_center=legacy,
                raw_resized_pad=square_pad(legacy),
                raw_original_pad=square_pad(original.crop(original_bounds)),
                refined_original_pad=square_pad(original.crop(refined_bounds)))


def _diagnostic(bounds, source_size, padded, source):
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    side = max(width, height)
    if padded:
        preprocess_size = (side, side)
        padding = _padding((width, height))
        visible = 1.
    else:
        preprocess_size = (width, height)
        padding = (0, 0, 0, 0)
        # Same integer Resize(224) and center-crop geometry as archived CLIP.
        resized_w, resized_h = ((224, int(224 * height / width)) if width <= height else
                                (int(224 * width / height), 224))
        visible = 224.**2 / (resized_w * resized_h)
    return dict(source=source,
                source_size=list(source_size),
                integer_bounds=list(bounds),
                cropped_size=[width, height],
                aspect_ratio=float(width / height),
                padding_left_top_right_bottom=list(padding),
                input_size_before_clip_preprocess=list(preprocess_size),
                content_area_fraction=float(width * height /
                                            (preprocess_size[0] * preprocess_size[1])),
                clip_visible_crop_fraction=float(visible))


def crop_diagnostics(original_size, prepared_size, raw_rectangle, raw_box, refined_box):
    """Geometry-only crop/visible-area diagnostics, separate from inference."""
    original_size, prepared_size = _image_size(original_size), _image_size(prepared_size)
    prepared_bounds = _prepared_bounds(raw_rectangle, prepared_size)
    original_bounds = bounds_for_box(raw_box, original_size)
    refined_bounds = bounds_for_box(refined_box, original_size)
    return dict(legacy_center=_diagnostic(prepared_bounds, prepared_size, False, "prepared"),
                raw_resized_pad=_diagnostic(prepared_bounds, prepared_size, True, "prepared"),
                raw_original_pad=_diagnostic(original_bounds, original_size, True, "original"),
                refined_original_pad=_diagnostic(refined_bounds, original_size, True, "original"))
