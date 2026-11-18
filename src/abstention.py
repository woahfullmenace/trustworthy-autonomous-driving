"""Validation-selected rejection of uncertain concept-based classifications."""
from fractions import Fraction
from pathlib import Path
import json
import math
import numpy as np
from src.concepts import CONCEPTS
from src.decision_tree import ACTIONS
from src.interventions import load_inputs, metrics_for
from src.concept_training import sha256

REQUEST = 'REQUEST HUMAN SUGGESTION'
MONITORED = ('pedestrian_present', 'cyclist_present', 'road_clear', 'obstacle_close')
POLICY = {'version': 'abstention-v1.0', 'output': REQUEST, 'monitored': list(MONITORED),
          'widths': [i/100 for i in range(51)], 'minimum_coverage': '7/10',
          'boundary': 'margin <= width; width zero disables abstention',
          'selection': 'lowest retained error fraction, highest retained count, smallest width'}


def minimum_retained(n):
    if n < 1:
        raise ValueError('Nonempty evaluation required')
    return (7*n+9)//10


def decisions(probabilities, width):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 5 or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Expected finite N x 5 probabilities in [0,1]')
    if not math.isfinite(width) or not 0 <= width <= .5:
        raise ValueError('Width must be between 0 and 0.5')
    distances = np.abs(p[:, [CONCEPTS.index(c) for c in MONITORED]]-.5)
    # Direct float comparison; no undocumented tolerance that widens the band.
    triggers = [[c for j,c in enumerate(MONITORED) if width > 0 and distances[i,j] <= width] for i in range(len(p))]
    return np.array([not t for t in triggers]), distances.min(axis=1), triggers


def selective_metrics(truth, predictions, accepted):
    metrics_for(truth, predictions)  # Validate all labels, even when none are retained.
    y, pred, keep = np.asarray(truth), np.asarray(predictions), np.asarray(accepted)
    if keep.dtype != bool or keep.shape != y.shape:
        raise ValueError('Expected one boolean acceptance flag per example')
    wrong = y != pred; n = len(y); retained = int(keep.sum()); errors = int((keep & wrong).sum())
    accepted_metrics = metrics_for(y[keep].tolist(), pred[keep].tolist()) if retained else None
    return {'total': n, 'retained': retained, 'requests': n-retained, 'coverage': retained/n,
            'original_errors': int(wrong.sum()), 'errors_rejected': int((~keep & wrong).sum()),
            'correct_rejected': int((~keep & ~wrong).sum()), 'remaining_errors': errors,
            'selective_error': errors/retained if retained else None,
            'undefined': None if retained else 'No automatic classifications retained',
            'accepted_metrics': accepted_metrics,
            'accepted_confusion_matrix': accepted_metrics['confusion_matrix'] if retained else [[0]*3 for _ in ACTIONS],
            'stop_to_go_errors': int(((y=='STOP') & (pred=='GO') & keep).sum()),
            'slow_to_go_errors': int(((y=='SLOW') & (pred=='GO') & keep).sum()),
            'by_target': {a: {'accepted':int(((y==a)&keep).sum()), 'requested':int(((y==a)&~keep).sum())} for a in ACTIONS}}


def choose(candidates, n):
    valid = [c for c in candidates if c['retained'] >= minimum_retained(n)]
    if not valid:
        raise ValueError('No candidate satisfies minimum coverage')
    return min(valid, key=lambda c:(Fraction(c['remaining_errors'], c['retained']), -c['retained'], c['width']))


def evaluate(context):
    candidates = []
    for width in POLICY['widths']:
        keep, _, _ = decisions(context['probabilities'], width)
        candidates.append({'width':width, **selective_metrics(context['truth'], context['original'], keep)})
    return candidates, choose(candidates, len(context['ids']))


def provenance(context):
    return {'input_hashes':context['input_hashes'], 'artifact_hashes':context['artifact_hashes'],
            'validation_ids':context['ids']}


def load_selected(root, run='outputs/abstention/pilot_v1', context=None):
    root = Path(root); directory = root/run
    context = load_inputs(root) if context is None else context
    if json.loads((directory/'status.json').read_bytes()) != {'status':'complete'}:
        raise ValueError('Completed abstention run required')
    meta = json.loads((directory/'metadata.json').read_bytes())
    if meta != provenance(context):
        raise ValueError('Stale abstention provenance')
    candidates, selected = evaluate(context)
    frozen = json.loads((directory/'policy.json').read_bytes())
    if frozen != {**POLICY, 'selected_width':selected['width']}:
        raise ValueError('Frozen abstention policy changed')
    if json.loads((directory/'candidates.json').read_bytes()) != candidates or json.loads((directory/'selected.json').read_bytes()) != selected:
        raise ValueError('Abstention results differ from deterministic selection')
    return frozen, selected
