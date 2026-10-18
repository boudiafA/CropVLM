"""Scientific regressions for final adapter targeting, retrieval galleries and HOS geometry."""
import unittest
import numpy as np
import torch
from torch.nn.utils import parametrize
from cropvlm.final.adapters import SliceLoRA, merged_state
from cropvlm.final.objective import positive_pairs, loss
from cropvlm.final.grouping import groups_for
from cropvlm.final.evaluate import summarize
from cropvlm.final.prompts import phrase
from cropvlm.final.metrics import coco_metrics


class FinalTests(unittest.TestCase):

    def test_qv_adapter_preserves_key_and_merged_model(self):
        torch.manual_seed(9)
        layer = torch.nn.Linear(4, 12, bias=False)
        original = layer.weight.detach().clone()
        layer.requires_grad_(False)
        adapter = SliceLoRA(layer.weight, [(0, 4), (8, 12)], rank=2, alpha=4)
        with torch.no_grad():
            adapter.B0.fill_(.2)
            adapter.B1.fill_(-.1)
        parametrize.register_parametrization(layer, 'weight', adapter)
        torch.testing.assert_close(layer.weight[4:8], original[4:8], rtol=0, atol=0)
        self.assertFalse(torch.equal(layer.weight[:4], original[:4]))
        model = torch.nn.Sequential(layer)
        merged = torch.nn.Sequential(torch.nn.Linear(4, 12, bias=False))
        merged.load_state_dict(merged_state(model), strict=True)
        x = torch.randn(3, 4)
        torch.testing.assert_close(model(x), merged(x), rtol=0, atol=0)

    def test_identical_caption_tokens_are_multiple_positives(self):
        tokens = torch.tensor([[1, 2], [3, 4], [1, 2]])
        self.assertEqual(
            positive_pairs(tokens).tolist(),
            [[True, False, True], [False, True, False], [True, False, True]])

    def test_complete_link_avoids_transitive_merge(self):
        boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [2, 0, 12, 10]], float)
        groups = groups_for(boxes, np.ones(3), .7)
        self.assertEqual([len(g[0]) for g in groups], [2, 1])

    def test_unseen_retrieval_keeps_full_gallery_and_stable_ties(self):
        rows = [{'class': 'seen'}, {'class': 'novel'}]
        vectors = torch.tensor([[1., 0.], [1., 0.]])
        scores = summarize(rows, ['seen', 'novel'], ['novel'], vectors, vectors, vectors,
                           torch.eye(2), 'disjoint')
        self.assertEqual(scores['retrieval']['native']['mean']['unseen']['R@1'], 0)
        self.assertEqual(scores['retrieval']['native']['mean']['overall']['R@1'], 50)
        self.assertEqual(scores['classification']['unseen']['accuracy'], 0)

    def test_native_detection_phrase_is_grammatical_and_fixed(self):
        self.assertEqual(phrase('apple'), 'a clear photo of an apple.')
        self.assertEqual(phrase('broccoli'), 'a clear photo of broccoli.')
        self.assertEqual(phrase('dragon_fruit'), 'a clear photo of a dragon fruit.')

    def test_cached_global_loss_gradient_matches_monolithic(self):
        from unittest.mock import patch
        import torch.nn.functional as F
        from cropvlm.final import objective
        torch.manual_seed(2)

        class Tiny(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.image = torch.nn.Linear(5, 4)
                self.text = torch.nn.Linear(5, 4)
                self.logit_scale = torch.nn.Parameter(torch.tensor(1.), requires_grad=False)
                self.logit_bias = torch.nn.Parameter(torch.tensor(-1.), requires_grad=False)

        model = Tiny()
        images = torch.randn(3, 5)
        tokens = torch.randn(3, 5)
        tokens[2] = tokens[0]
        classes = torch.randn(2, 5)
        labels = torch.tensor([0, 1, 0])

        def encode(model, kind, x):
            return F.normalize((model.image if kind == 'image' else model.text)(x), dim=-1)

        teacher = {
            k: encode(model, 'image' if k == 'image' else 'text', x).detach()
            for k, x in [('image', images), ('text', tokens), ('classes', classes)]
        }
        weights = dict(caption=1.,
                       classification=.25,
                       image_preservation=1.,
                       text_preservation=1.,
                       class_preservation=1.,
                       relationships=.1)
        total, _ = objective.loss(encode(model, 'image', images), encode(model, 'text', tokens),
                                  encode(model, 'text', classes), teacher, labels, tokens,
                                  model.logit_scale.exp(), model.logit_bias, weights)
        total.backward()
        expected = {k: v.grad.clone() for k, v in model.named_parameters() if v.requires_grad}
        model.zero_grad(set_to_none=True)
        with patch.object(objective, 'encode', encode):
            objective.gradient_cache(model,
                                     images,
                                     tokens,
                                     classes,
                                     teacher,
                                     labels,
                                     2,
                                     weights,
                                     check_replay=True)
        for k, v in model.named_parameters():
            if v.requires_grad:
                torch.testing.assert_close(v.grad, expected[k], rtol=1e-5, atol=1e-6)

    def test_coco_empty_predictions_are_zero(self):
        result = coco_metrics({'a': [{
            'class': 'apple',
            'bbox': [0, 0, 9, 9],
            'difficult': False
        }]}, {'a': []})
        self.assertEqual(result['AP'], 0)


if __name__ == '__main__': unittest.main()
