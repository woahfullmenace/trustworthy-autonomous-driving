"""Frozen, inference-only evaluation; existing training loaders remain restricted."""
import csv
import io
import json
from pathlib import Path
import platform
import zipfile
import numpy as np
from PIL import Image, ImageFilter
import PIL
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from scripts.train_concepts import seed_everything, write_json
from scripts.compare_concept_runs import validate_run, snapshot
from scripts.compare_action_models import validate_action_run, check_action_predictions
from src.action_training import read_action_records, load_checkpoint as load_action, action_names
from src.concept_training import PREPROCESSING, ConceptDataset, concept_metrics, sha256
from src.decision_tree import ACTIONS, compatible_model, compare_predictions, decision_path
from src.concepts import CONCEPTS
from src.interventions import load_inputs, metrics_for, evaluate_interventions, PRIORITY
from src.abstention import load_selected, decisions, selective_metrics, REQUEST

RUNS = {'original':'outputs/concept_training/pilot_v1', 'finetuned':'outputs/concept_training/finetune_v2',
        'balanced':'outputs/concept_training/balanced_v3', 'direct':'outputs/action_training/pilot_v1'}
CONDITIONS = {'clean':('clean',0), 'blur_1':('blur',1), 'blur_2':('blur',2),
              'darkness_0.7':('darkness',.7), 'darkness_0.4':('darkness',.4),
              'noise_0.03':('noise',.03), 'noise_0.08':('noise',.08)}
LOCK = 'data/manifests/final_evaluation_lock.json'
PROTOCOL = {'version':'final-evaluation-v1.0', 'models':RUNS, 'conditions':{k:list(v) for k,v in CONDITIONS.items()},
            'seed':42, 'preprocessing':PREPROCESSING, 'concept_order':list(CONCEPTS), 'action_order':list(ACTIONS),
            'intervention_priority':list(PRIORITY), 'batch_size':16, 'device':'cuda', 'threshold':.5,
            'corruption_stage':'after PIL bilinear antialiased resize, before normalization',
            'noise_seed':'first 8 SHA256 bytes, big endian, of UTF-8 42|sample_id|condition',
            'test_models_clean':list(RUNS), 'test_models_corrupted':['balanced','direct'],
            'test_tuning':False, 'metric_policy':'reuse existing concept/action metric conventions'}


def table(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def environment():
    return {'python':platform.python_version(), 'torch':torch.__version__, 'torchvision':torchvision.__version__,
            'numpy':np.__version__, 'pillow':PIL.__version__, 'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def sources(root):
    root=Path(root)
    paths = [p for folder in ('src','configs','scripts') for p in sorted((root/folder).glob('*')) if p.suffix in ('.py','.yaml')]
    paths += [p for p in sorted((root/'data/manifests').iterdir()) if p.is_file() and p.name != Path(LOCK).name]
    directories=[root/p for p in RUNS.values()] + [root/'outputs/decision_tree/pilot_v1_complete', root/'outputs/abstention/pilot_v1',
               root/'outputs/concept_comparison/finetune_v2', root/'outputs/concept_comparison/balanced_v3']
    paths += [p for d in directories for p in sorted(d.iterdir()) if p.is_file()]
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()) for p in paths}


def validate_membership(rows, expected_ids, split):
    if split not in ('validation','test') or not rows or [r['sample_id'] for r in rows] != expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Evaluation IDs/order/uniqueness mismatch')
    for r in rows:
        if r['experimental_split'] != split or r.get('action') not in ACTIONS:
            raise ValueError('Evaluation split/action mismatch')
        if any(r.get(c) not in ('0','1') or r.get(c+'_valid') != '1' for c in CONCEPTS):
            raise ValueError('Invalid evaluation concepts')


def test_records(root):
    # This reads metadata only. Test photographs are opened only after lock validation.
    read_action_records(root)
    root=Path(root); folder=root/'data/manifests'
    manifest={r['sample_id']:r for r in table(folder/'subset.csv')}
    labels={r['sample_id']:r for r in table(folder/'concept_labels.csv')}
    actions={r['sample_id']:r for r in table(folder/'action_labels.csv')}
    entries=[r for r in table(folder/'experimental_splits.csv') if r['experimental_split']=='test']
    rows=[{**manifest[r['sample_id']], **labels[r['sample_id']], **actions[r['sample_id']], **r} for r in entries]
    validate_membership(rows, [r['sample_id'] for r in entries], 'test')
    return rows


def restore_test_images(root, rows):
    root=Path(root).resolve(); archive=root/'../dataset/leftImg8bit_trainvaltest.zip'
    with zipfile.ZipFile(archive) as z:
        for row in rows:
            dest=(root/row['image_path']).resolve()
            if not dest.is_relative_to(root/'data/raw/cityscapes_subset'):
                raise ValueError('Unsafe extraction target')
            if dest.exists():
                if sha256(dest.read_bytes()) != row['image_sha256']:
                    raise ValueError('Existing test image changed; refusing replacement')
                continue
            member=Path(row['image_path']).as_posix().split('cityscapes_subset/',1)[1]
            raw=z.read(member)
            if sha256(raw) != row['image_sha256']:
                raise ValueError('Archive image hash mismatch')
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                if image.size != (int(row['width']),int(row['height'])):
                    raise ValueError('Archive dimensions mismatch')
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(raw)


def corrupted_pixels(resized, sample_id, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown frozen corruption condition')
    kind, strength=CONDITIONS[condition]
    if kind=='blur':
        resized=resized.filter(ImageFilter.GaussianBlur(radius=strength))
    pixels=transforms.ToTensor()(resized)
    if kind=='darkness':
        pixels=pixels*strength
    elif kind=='noise':
        import hashlib
        seed=int.from_bytes(hashlib.sha256(f'42|{sample_id}|{condition}'.encode()).digest()[:8], 'big')
        noise=np.random.default_rng(seed).normal(0,strength,size=tuple(pixels.shape)).astype(np.float32)
        pixels=pixels+torch.from_numpy(noise)
    return pixels.clamp(0,1)


class EvaluationImages(Dataset):
    def __init__(self, root, rows, expected_ids, split, condition='clean'):
        validate_membership(rows,expected_ids,split)  # Reject wrong IDs before any decoding.
        if condition not in CONDITIONS:
            raise ValueError('Unknown condition')
        self.root=Path(root).resolve(); self.records=rows; self.condition=condition
        self.resize=transforms.Resize(PREPROCESSING['image_size'], interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)
        self.normalize=transforms.Normalize(PREPROCESSING['mean'], PREPROCESSING['std'])

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row=self.records[index]
        image=ConceptDataset._read(self,row)  # Existing hash, decoding and dimension safeguards.
        x=self.normalize(corrupted_pixels(self.resize(image),row['sample_id'],self.condition))
        return x,row['sample_id']


def load_models(root, records, hashes):
    result={}
    for name,path in RUNS.items():
        directory=Path(root)/path
        if name=='direct':
            meta=validate_action_run(root,directory,records,hashes)
            model,saved=load_action(directory/'best.pt','cuda')
            for key in ('configuration','input_hashes','weights','class_order','preprocessing'):
                if saved[key] != meta[key]:
                    raise ValueError('Direct checkpoint provenance mismatch')
        else:
            meta=validate_run(root,directory,records,hashes)
            model,saved=compatible_model(directory/'best.pt',meta,'cuda')
        result[name]=model
    return result


def infer(models, dataset):
    values={name:[] for name in models}; ids=[]
    with torch.inference_mode():
        for images, batch_ids in DataLoader(dataset,batch_size=16,shuffle=False,num_workers=0):
            images=images.to('cuda'); ids.extend(batch_ids)
            for name,model in models.items():  # Identical batch tensor for every model.
                logits=model(images)
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite model output')
                p=logits.softmax(dim=1) if name=='direct' else logits.sigmoid()
                values[name].append(p.cpu().numpy())
    return {name:np.concatenate(v) for name,v in values.items()},ids


def predictions(tree, probabilities):
    return {name:action_names(p) if name=='direct' else tree.predict((p>=.5).astype(int)).tolist() for name,p in probabilities.items()}


def evaluate_condition(tree, rows, probabilities, width):
    truth=[r['action'] for r in rows]; targets=np.array([[int(r[c]) for c in CONCEPTS] for r in rows])
    pred=predictions(tree,probabilities)
    metrics={name:{'actions':metrics_for(truth,v), **({'concepts':concept_metrics(targets,probabilities[name])} if name!='direct' else {})} for name,v in pred.items()}
    metrics['always_slow']={'actions':metrics_for(truth,['SLOW']*len(rows))}
    keep,margin,triggers=decisions(probabilities['balanced'],width)
    metrics['balanced_selective']=selective_metrics(truth,pred['balanced'],keep)
    return metrics,pred,keep,margin,triggers


def freeze(root):
    root=Path(root).resolve()
    context=load_inputs(root); policy,_=load_selected(root,context=context)
    records,hashes=read_action_records(root)
    before=sources(root)
    models=load_models(root,records,hashes)
    rows=records['validation']; ids=[r['sample_id'] for r in rows]
    p,actual_ids=infer(models,EvaluationImages(root,rows,ids,'validation'))
    if actual_ids != ids:
        raise ValueError('Validation inference ID mismatch')
    checks={}
    for name,path in RUNS.items():
        if name=='direct':
            checks[name]=check_action_predictions(root/path/'validation_predictions.csv',rows,p[name])
        else:
            checks[name]=compare_predictions(root/path/'validation_predictions.csv',rows,p[name])
    for condition in CONDITIONS:
        # Exercise shared corruption and scoring path on validation, never select settings from it.
        small=rows[:2]; subset_ids=[r['sample_id'] for r in small]
        prob,_=infer({k:models[k] for k in ('balanced','direct')},EvaluationImages(root,small,subset_ids,'validation',condition))
        evaluate_condition(context['tree'],small,prob,policy['selected_width'])
    if before != sources(root):
        raise ValueError('Sources changed during preflight')
    lock={'protocol':PROTOCOL, 'sources':before, 'abstention_policy':policy, 'validation_checks':checks,
          'validation_ids':ids, 'test_ids':[r['sample_id'] for r in test_records(root)], 'environment':environment()}
    path=root/LOCK
    if path.exists():
        if json.loads(path.read_bytes()) != lock:
            raise ValueError('Evaluation already frozen with different inputs; refusing overwrite')
    else:
        with path.open('x', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(lock,indent=2,allow_nan=False)+'\n')
    print('Frozen evaluation protocol after validation reproduction; no test images opened.',flush=True)
    print(json.dumps(checks,indent=2),flush=True)
    return lock


def validate_lock(root):
    root=Path(root); lock=json.loads((root/LOCK).read_bytes())
    if lock['protocol'] != PROTOCOL or lock['sources'] != sources(root) or lock['environment'] != environment():
        raise ValueError('Frozen evaluation protocol, environment or source artifacts changed')
    context=load_inputs(root); policy,_=load_selected(root,context=context)
    if lock['abstention_policy'] != policy or lock['validation_ids'] != context['ids']:
        raise ValueError('Frozen abstention/validation identity mismatch')
    rows=test_records(root)
    if lock['test_ids'] != [r['sample_id'] for r in rows]:
        raise ValueError('Frozen test IDs changed')
    return lock,context,rows


def run_test(root, run_dir):
    root=Path(root).resolve(); lock,context,rows=validate_lock(root)
    output=(root/run_dir).resolve()
    if not output.is_relative_to(root/'outputs/final_evaluation') or output==root/'outputs/final_evaluation':
        raise ValueError('Final outputs must be inside outputs/final_evaluation')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'status.json',{'status':'running'})
    try:
        restore_test_images(root,rows)
        records,hashes=read_action_records(root); models=load_models(root,records,hashes)
        results={}; all_predictions={}; ids=[r['sample_id'] for r in rows]
        truth=[r['action'] for r in rows]; targets=np.array([[int(r[c]) for c in CONCEPTS] for r in rows])
        width=lock['abstention_policy']['selected_width']
        for condition in CONDITIONS:
            chosen=models if condition=='clean' else {k:models[k] for k in ('balanced','direct')}
            prob,actual=infer(chosen,EvaluationImages(root,rows,ids,'test',condition))
            if actual != ids:
                raise ValueError('Test inference IDs mismatch')
            metrics,pred,keep,margins,triggers=evaluate_condition(context['tree'],rows,prob,width)
            results[condition]=metrics
            all_predictions[condition]=[{'sample_id':sid,'target':truth[i], 'concept_targets':targets[i].tolist(),
                'probabilities':{k:v[i].tolist() for k,v in prob.items()}, 'predictions':{k:v[i] for k,v in pred.items()},
                'concept_predictions':{k:(v[i]>=.5).astype(int).tolist() for k,v in prob.items() if k!='direct'},
                'balanced_path':decision_path(context['tree'],(prob['balanced'][i]>=.5).astype(int)),
                'margin':float(margins[i]),'triggers':triggers[i], 'output':pred['balanced'][i] if keep[i] else REQUEST} for i,sid in enumerate(ids)]
            if condition=='clean':
                results['annotation_reference']=metrics_for(truth,context['tree'].predict(targets).tolist())
                ic={'tree':context['tree'],'ids':ids,'predicted':(prob['balanced']>=.5).astype(int),
                    'targets':targets,'truth':truth,'original':pred['balanced']}
                im,ir=evaluate_interventions(ic)
                write_json(output/'intervention_metrics.json',im)
                write_json(output/'intervention_predictions.json',ir)
            print(f'Completed {condition}: balanced accuracy={metrics["balanced"]["actions"]["accuracy"]:.4f}, coverage={metrics["balanced_selective"]["coverage"]:.4f}',flush=True)
        write_json(output/'metrics.json',results); write_json(output/'predictions.json',all_predictions)
        write_json(output/'metadata.json',{'lock_sha256':sha256((root/LOCK).read_bytes()),'environment':environment(),
                   'test_ids':ids,'selected_width':width,'test_tuning':False,'models_retrained':False})
        plot_results(results,output)
        validate_lock(root)
        write_json(output/'status.json',{'status':'complete'})
        return results
    except Exception as exc:
        write_json(output/'status.json',{'status':'failed','error':str(exc)}); raise


def plot_results(results,output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    labels=list(CONDITIONS)
    for model in ('balanced','direct','always_slow'):
        axes[0].plot(labels,[results[c][model]['actions']['accuracy'] for c in labels],'o-',label=model)
    axes[0].set(ylabel='Classification accuracy',title='Custom corruption stress tests'); axes[0].legend()
    axes[1].plot(labels,[results[c]['balanced_selective']['coverage'] for c in labels],'o-',label='Coverage')
    axes[1].plot(labels,[results[c]['balanced_selective']['selective_error'] for c in labels],'o-',label='Retained error')
    axes[1].set(title='Fixed human-suggestion policy'); axes[1].legend()
    for ax in axes:
        ax.tick_params(axis='x',rotation=45); ax.set_ylim(0,1)
    fig.tight_layout(); fig.savefig(output/'robustness.png',metadata={'Software':'coursework'}); plt.close(fig)
