"""Select the human-suggestion policy on saved validation predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_concepts import write_json
from src.abstention import POLICY, REQUEST, decisions, evaluate, provenance
from src.interventions import load_inputs
from src.concepts import CONCEPTS


def run(root=ROOT, run_dir='outputs/abstention/pilot_v1'):
    root = Path(root).resolve(); context = load_inputs(root)
    output = (root/run_dir).resolve()
    if not output.is_relative_to(root/'outputs/abstention') or output == root/'outputs/abstention':
        raise ValueError('Run must be inside outputs/abstention')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'status.json', {'status':'running'})
    try:
        candidates, selected = evaluate(context)
        write_json(output/'policy.json', {**POLICY, 'selected_width':selected['width']})
        write_json(output/'candidates.json', candidates)
        write_json(output/'selected.json', selected)
        write_json(output/'metadata.json', provenance(context))
        keep, margins, triggers = decisions(context['probabilities'], selected['width'])
        rows = [{'sample_id':sid, 'target':context['truth'][i], 'original':context['original'][i],
                 'margin':float(margins[i]), 'triggers':','.join(triggers[i]),
                 'output':context['original'][i] if keep[i] else REQUEST,
                 **{c:float(context['probabilities'][i,j]) for j,c in enumerate(CONCEPTS)}} for i,sid in enumerate(context['ids'])]
        with (output/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig, ax=plt.subplots(figsize=(7,4))
        ax.plot([c['coverage'] for c in candidates if c['retained']], [c['selective_error'] for c in candidates if c['retained']], 'o-', ms=3)
        ax.scatter([selected['coverage']], [selected['selective_error']], color='red', label='Selected on validation')
        ax.set(xlabel='Coverage: fraction classified automatically', ylabel='Error among retained classifications', title='Human-suggestion requests: validation selection')
        ax.legend(); fig.tight_layout(); fig.savefig(output/'coverage_error.png', metadata={'Software':'coursework'}); plt.close(fig)
        if provenance(load_inputs(root)) != provenance(context):
            raise ValueError('Source artifacts changed')
        write_json(output/'status.json', {'status':'complete'})
        print(json.dumps(selected, indent=2))
        return selected
    except Exception as exc:
        write_json(output/'status.json', {'status':'failed','error':str(exc)}); raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run-dir', default='outputs/abstention/pilot_v1')
    args=parser.parse_args(); run(run_dir=args.run_dir)
