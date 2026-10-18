"""Exact exploratory phrase, shared across classification/HOS/CFM controls.

This module changes evaluation text only. Training class tokens, caption
conditions, teacher targets and retrieval caption galleries remain unchanged.
"""
import hashlib
import json
from pathlib import Path

POLICY = 'clear_photo'
ARRAY_KEYS = ('legacy_cosines', 'rcnn_labels', 'rcnn_scores', 'padded_cosines', 'common_rows',
              'representatives', 'available')


def phrase(label):
    name = label.replace('_', ' ')
    mass = {
        'barley', 'broccoli', 'cacao', 'canola', 'coffee', 'corn', 'cotton', 'peas', 'rice',
        'sugarcane', 'tea', 'wheat'
    }
    noun = name if label in mass else ('an ' if name[0] in 'aeiou' else 'a ') + name
    return 'a clear photo of ' + noun + '.'


def strings(classes):
    assert len(classes) == len(set(classes))
    return [phrase(c) for c in classes]


def prompt_map(classes):
    return {c: [phrase(c)] for c in classes}


def identity(classes):
    prompts = prompt_map(classes)
    digest = hashlib.sha256(json.dumps(prompts, sort_keys=True,
                                       separators=(',', ':')).encode()).hexdigest()
    return dict(
        policy=POLICY,
        prompts=prompts,
        sha256=digest,
        selection=
        'Exploratory classification-test selection, subsequently inspected on detection; not independent confirmation.'
    )


def description(classes):
    return 'clear_photo evaluation; exact prompt mapping SHA256 ' + identity(classes)['sha256']


def select_arrays(arrays, policy):
    assert policy in ('clear_photo', 'old63')
    prefix = '' if policy == 'clear_photo' else 'old63__'
    return {k: arrays[prefix + k] for k in ARRAY_KEYS}
