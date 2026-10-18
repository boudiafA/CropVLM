"""Load CFM proposal models and refine boxes without retaining all SAM masks."""

from pathlib import Path

import cv2
import torch

from .classifier import load_checkpoint


CONFIG_ROOT = Path(__file__).with_name("_vendor") / "cfm/cfg"


def load_proposers(checkpoints, device):
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import LazyConfig, instantiate
    from groundingdino.models import build_model
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict

    config = LazyConfig.load(str(CONFIG_ROOT / "MaskRCNN_R101-FPN-New-Baseline/R101-FPN-New-Baseline.py"))
    rcnn = instantiate(config.model).eval().to(device).requires_grad_(False)
    # Loading never writes into the checkpoint directory or invokes training setup.
    DetectionCheckpointer(rcnn).load(checkpoints["rcnn"])
    rcnn.proposal_generator.nms_thresh = 0.9
    predictor = rcnn.roi_heads.box_predictor
    predictor.allow_novel_classes_during_inference = True
    predictor.allow_novel_classes_during_training = True
    predictor.test_topk_per_image = 300
    predictor.test_nms_thresh = 0.5
    predictor.test_score_thresh = 0.0001

    args = SLConfig.fromfile(str(CONFIG_ROOT / "GroundingDINO/GDINO.py"))
    args.device = device
    dino = build_model(args)
    state = clean_state_dict(load_checkpoint(checkpoints["gdino"])["model"])
    incompatible = dino.load_state_dict(state, strict=False)
    missing = set(dict(dino.named_parameters())).intersection(incompatible.missing_keys)
    if missing:
        raise ValueError(f"Grounding DINO checkpoint missing parameters: {sorted(missing)}")
    dino.eval().to(device).requires_grad_(False)
    return rcnn, dino


class SAMRefiner:
    """One image embedding; convert each prompt batch to boxes immediately."""

    def __init__(self, checkpoint, device, batch_size=16):
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide

        self.model = sam_model_registry["vit_h"](checkpoint=checkpoint).eval().to(device)
        self.model.requires_grad_(False)
        self.resize = ResizeLongestSide(self.model.image_encoder.img_size)
        self.batch_size = batch_size

    @torch.no_grad()
    def __call__(self, path, boxes):
        from segment_anything.utils.amg import batched_mask_to_box

        model = self.model
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Cannot read image for SAM: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        original_size = rgb.shape[:2]
        resized = self.resize.apply_image(rgb)
        image = torch.as_tensor(resized, device=model.device).permute(2, 0, 1).contiguous()
        embedding = model.image_encoder(model.preprocess(image)[None])
        prompts = self.resize.apply_boxes_torch(boxes.to(model.device), original_size)
        all_boxes, all_scores = [], []
        for batch in prompts.split(self.batch_size):
            sparse, dense = model.prompt_encoder(points=None, boxes=batch, masks=None)
            low_res, quality = model.mask_decoder(
                image_embeddings=embedding,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            masks = model.postprocess_masks(low_res, image.shape[-2:], original_size) > model.mask_threshold
            # Keep empty masks and inclusive pixel maxima. Those conventions
            # are part of the historical protocol, including degenerate boxes.
            all_boxes.append(batched_mask_to_box(masks).squeeze(1).cpu())
            all_scores.append(quality[:, 0].cpu())
        return torch.cat(all_boxes), torch.cat(all_scores)
