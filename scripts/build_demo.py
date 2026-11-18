"""Export a validation-only interactive demo and optionally serve it on loopback."""
import argparse
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_concepts import write_json
from scripts.compare_action_models import validate_action_run, check_action_predictions
from src.action_training import read_action_records, action_names
from src.concept_training import ConceptDataset, sha256
from src.concepts import CONCEPTS
from src.abstention import decisions, REQUEST, load_selected
from src.interventions import load_inputs
from src.final_evaluation import RUNS, table
import numpy as np


def export_tree(tree):
    t=tree.tree_
    return {'concepts':list(CONCEPTS),'left':t.children_left.tolist(),'right':t.children_right.tolist(),
            'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),
            'leaf_actions':[str(tree.classes_[v[0].argmax()]) for v in t.value]}


def verify_browser_tree(root,tree,serialized):
    patterns=list(product((0,1),repeat=5))
    program="const fs=require('fs');const {classify}=require(process.argv[1]);const d=JSON.parse(fs.readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(d.patterns.map(v=>classify(d.tree,v))));"
    result=subprocess.run(['node','-e',program,str(Path(root)/'web/demo/tree.js')], input=json.dumps({'tree':serialized,'patterns':patterns}), text=True,encoding='utf-8',capture_output=True,check=True)
    actual=json.loads(result.stdout)
    from src.decision_tree import decision_path
    for values,got in zip(patterns,actual):
        expected=decision_path(tree,values)
        if got['action'] != expected['action'] or got['leaf'] != expected['leaf'] or got['steps'] != [s.replace('<=','≤') for s in expected['steps']]:
            raise ValueError('Browser/Python decision mismatch')


def build(root=ROOT):
    root=Path(root).resolve(); context=load_inputs(root); policy,_=load_selected(root,context=context)
    records,hashes=read_action_records(root)
    meta=validate_action_run(root,root/RUNS['direct'],records,hashes)
    direct_rows=table(root/RUNS['direct']/'validation_predictions.csv')
    from src.decision_tree import ACTIONS
    probs=np.array([[float(r[a+'_probability']) for a in ACTIONS] for r in direct_rows])
    check_action_predictions(root/RUNS['direct']/'validation_predictions.csv',records['validation'],probs)
    direct=action_names(probs); exported=export_tree(context['tree']); verify_browser_tree(root,context['tree'],exported)
    output=root/'outputs/demo/pilot_v1'
    fingerprint={'input_hashes':context['input_hashes'],'artifact_hashes':context['artifact_hashes'],
                 'direct_hashes':{p.name:sha256(p.read_bytes()) for p in (root/RUNS['direct']).iterdir() if p.is_file()},
                 'policy':policy,'source_hashes':{p.name:sha256(p.read_bytes()) for p in (root/'web/demo').iterdir() if p.is_file()}}
    if output.exists():
        saved=json.loads((output/'build.json').read_bytes())
        actual={p.relative_to(output).as_posix():sha256(p.read_bytes()) for p in output.rglob('*') if p.is_file() and p.name!='build.json'}
        if saved != {'sources':fingerprint,'files':actual}:
            raise ValueError('Existing demo changed; refusing overwrite')
        return output/'dist'
    output.mkdir(parents=True,exist_ok=False); dist=output/'dist'; dist.mkdir(); (dist/'images').mkdir()
    dataset=ConceptDataset(root,records['validation'],'validation')
    keep,_,triggers=decisions(context['probabilities'],policy['selected_width'])
    samples=[]
    for i,row in enumerate(records['validation']):
        image=dataset._read(row); image.resize((448,224)).save(dist/'images'/f'{i}.png')
        samples.append({'id':row['sample_id'],'image':f'images/{i}.png','probabilities':context['probabilities'][i].tolist(),
                        'bits':context['predicted'][i].tolist(),'targets':context['targets'][i].tolist(),
                        'action':context['original'][i],'target':context['truth'][i],'direct':direct[i],
                        'triggers':triggers[i],'output':context['original'][i] if keep[i] else REQUEST})
    write_json(dist/'data.json',{'concepts':list(CONCEPTS),'tree':exported,'width':policy['selected_width'],'samples':samples})
    for p in (root/'web/demo').iterdir():
        if p.is_file():
            shutil.copyfile(p,dist/p.name)
    files={p.relative_to(output).as_posix():sha256(p.read_bytes()) for p in output.rglob('*') if p.is_file()}
    write_json(output/'build.json',{'sources':fingerprint,'files':files})
    return dist


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--serve',action='store_true'); parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args(); directory=build(); print(f'Demo built at {directory}',flush=True)
    if args.serve:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),functools.partial(SimpleHTTPRequestHandler,directory=str(directory)))
        print(f'Open http://127.0.0.1:{args.port} — press Ctrl+C to stop.',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
