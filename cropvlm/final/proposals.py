"""Recovered model2 proposal retention and SAM refinement used by final HOS."""
import torch
from cropvlm.detection.pipeline import Model2Detector
from detectron2.data import MetadataCatalog
from detectron2.data.detection_utils import read_image


class StageDetector(Model2Detector):

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output_classes = self.classes.copy()
        for c in MetadataCatalog.get('coco_2017_train').thing_classes:
            c = c.replace(' ', '_')
            if c not in self.output_classes: self.output_classes.append(c)

    @torch.no_grad()
    def stage(self, path):
        bgr = read_image(str(path), format='BGR')
        h, w = bgr.shape[:2]
        resized = self.resize.get_transform(bgr).apply_image(bgr)
        inputs = dict(image=torch.as_tensor(resized.transpose(2, 0, 1).copy()),
                      height=h,
                      width=w,
                      file_name=str(path),
                      image_id=path.stem)
        inst = self.rcnn([inputs])[0]['instances'].to('cpu')
        batches = {}
        for name, chosen in [('unknown', inst.pred_classes == 80), ('known', inst.pred_classes
                                                                    != 80)]:
            ids, crops = self.classifier.prepare_crops(inputs['image'], (h, w),
                                                       inst.pred_boxes.tensor[chosen])
            batches[name] = dict(boxes=inst.pred_boxes.tensor[chosen][ids],
                                 native_classes=inst.pred_classes[chosen][ids],
                                 native_scores=inst.scores[chosen][ids],
                                 crops=crops)
        if batches['known']['crops'] is None and batches['unknown']['crops'] is not None:
            batches['known'] = batches['unknown']
        ordered = [batches[n] for n in ['known', 'unknown'] if batches[n]['crops'] is not None]
        assert ordered, 'Empty R-CNN stream requires explicit compatibility review'
        for batch in ordered:
            batch['scores'], batch['labels'] = self.classifier.classify_crops(batch['crops'])
        rb = torch.cat([b['boxes'] for b in ordered])
        native = torch.cat([b['native_classes'] for b in ordered])
        native_scores = torch.cat([b['native_scores'] for b in ordered])
        scores = torch.cat([b['scores'] for b in ordered])
        labels = torch.cat([b['labels'] for b in ordered])
        del batches, ordered
        db, ds, dl = self.dino_proposals(inputs)
        boxes = torch.cat((rb, db))
        refined, quality = self.sam(path, boxes)
        result = dict(boxes=boxes,
                      refined_boxes=refined,
                      quality=quality,
                      semantic=torch.cat((scores, ds)),
                      labels=torch.cat((labels, dl)),
                      rcnn_count=len(rb),
                      rcnn_native_classes=native,
                      rcnn_native_scores=native_scores,
                      normalization_dtype=str(scores.dtype))
        return result, resized, w, h
