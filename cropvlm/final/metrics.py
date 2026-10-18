"""Official COCO metrics with the archived inclusive-xyxy convention."""
import numpy as np
import contextlib
import io
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def coco_metrics(gt, dt):
    images = sorted(gt)
    classes = sorted({r['class'] for rows in gt.values() for r in rows})
    cats = {c: i + 1 for i, c in enumerate(classes)}
    image_ids = {n: i + 1 for i, n in enumerate(images)}
    annotations, predictions = [], []
    for name, rows in gt.items():
        for row in rows:
            if row['difficult']:
                raise ValueError(
                    'Define difficult-to-ignore conversion before evaluating this dataset')
            x, y, r, b = row['bbox']
            w, h = r - x + 1, b - y + 1
            assert w > 0 and h > 0
            annotations.append(
                dict(id=len(annotations) + 1,
                     image_id=image_ids[name],
                     category_id=cats[row['class']],
                     bbox=[x, y, w, h],
                     area=w * h,
                     iscrowd=0))
    outside = 0
    for name, rows in dt.items():
        for row in rows:
            if row['class'] not in cats:
                outside += 1
                continue  # Same benchmark scope as VOC: no AP for classes with no GT.
            x, y, r, b = row['bbox']
            predictions.append(
                dict(image_id=image_ids[name],
                     category_id=cats[row['class']],
                     bbox=[x, y, r - x + 1, b - y + 1],
                     score=row['score']))
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        truth = COCO()
        truth.dataset = dict(info={},
                             images=[dict(id=i, file_name=n) for n, i in image_ids.items()],
                             annotations=annotations,
                             categories=[dict(id=i, name=n) for n, i in cats.items()])
        truth.createIndex()
        if predictions:
            detected = truth.loadRes(predictions)
        else:
            detected = COCO()
            detected.dataset = dict(info={},
                                    images=truth.dataset['images'],
                                    categories=truth.dataset['categories'],
                                    annotations=[])
            detected.createIndex()
        evaluator = COCOeval(truth, detected, 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval['precision']
    perclass = {}
    for k, c in enumerate(classes):
        p = precision[:, :, k, 0, 2]
        perclass[c] = float(p[p >= 0].mean() * 100)
    return dict(
        AP=float(evaluator.stats[0] * 100),
        AP50=float(evaluator.stats[1] * 100),
        AP75=float(evaluator.stats[2] * 100),
        per_class_AP=perclass,
        max_detections=[1, 10, 100],
        excluded_predictions_without_gt_category=outside,
        protocol=
        'Official pycocotools COCOeval; 101 recall points; IoU .50:.05:.95; inclusive xyxy converted with +1; two-decimal legacy export; no crowd/difficult objects',
        evaluator_output=capture.getvalue())
