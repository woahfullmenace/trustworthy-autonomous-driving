import copy
from itertools import product
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
import pytest
import torch
from src.abstention import decisions, selective_metrics, choose, minimum_retained, POLICY, load_selected
from src.final_evaluation import corrupted_pixels, CONDITIONS, validate_membership, EvaluationImages
from src.concepts import CONCEPTS


def test_boundary_disabled_and_vehicle():
    p=np.array([[.375,.5,0,1,0]])
    assert not decisions(p,.125)[0][0]
    assert decisions(p,np.nextafter(.125,0))[0][0]
    assert decisions(np.full((1,5),.5),0)[0][0]
    assert decisions([[0,.5,0,1,0]],.49)[0][0]
    assert decisions([[.5,0,.5,.5,.5]],.01)[2][0]==list(POLICY['monitored'])


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-.1,1.1])
def test_invalid_probability(value):
    with pytest.raises(ValueError):
        decisions([[value,0,0,0,0]],.1)


@pytest.mark.parametrize('width',[-1,.51,float('nan')])
def test_invalid_width(width):
    with pytest.raises(ValueError):
        decisions([[0]*5],width)


def test_selection_exact_ties_and_rounding():
    assert minimum_retained(74)==52
    candidates=[{'width':.2,'retained':60,'remaining_errors':6},
                {'width':.1,'retained':70,'remaining_errors':7},
                {'width':0,'retained':70,'remaining_errors':7},
                {'width':.3,'retained':51,'remaining_errors':0}]
    assert choose(candidates,74)['width']==0
    with pytest.raises(ValueError):
        choose(candidates[-1:],74)


def test_selective_metrics_no_correct_credit_for_requests():
    truth=['STOP','SLOW','GO']; pred=['GO','SLOW','SLOW']
    m=selective_metrics(truth,pred,np.array([False,False,True]))
    assert (m['errors_rejected'],m['correct_rejected'],m['remaining_errors'])==(1,1,1)
    assert m['selective_error']==1 and m['coverage']==1/3
    assert m['stop_to_go_errors']==0
    none=selective_metrics(truth,pred,np.zeros(3,dtype=bool))
    assert none['selective_error'] is None and none['accepted_metrics'] is None
    assert none['accepted_confusion_matrix']==[[0]*3 for _ in range(3)]


def test_corruptions_deterministic_and_source_unchanged():
    image=Image.fromarray(np.arange(24*48*3,dtype=np.uint8).reshape(24,48,3))
    before=image.tobytes()
    for condition in CONDITIONS:
        a=corrupted_pixels(image,'sample_a',condition)
        b=corrupted_pixels(image,'sample_a',condition)
        assert torch.equal(a,b) and a.shape==(3,24,48)
        assert a.min()>=0 and a.max()<=1
    assert not torch.equal(corrupted_pixels(image,'a','noise_0.03'),corrupted_pixels(image,'b','noise_0.03'))
    assert torch.equal(corrupted_pixels(image,'a','darkness_0.4'),corrupted_pixels(image,'a','clean')*.4)
    assert image.tobytes()==before
    with pytest.raises(ValueError):
        corrupted_pixels(image,'a','unknown')


def record():
    return {'sample_id':'x','experimental_split':'test','action':'STOP',
            **{c:'1' for c in CONCEPTS},**{c+'_valid':'1' for c in CONCEPTS}}


def test_evaluation_membership_before_loading(tmp_path):
    r=record()
    validate_membership([r],['x'],'test')
    for rows,ids,split in [([r],['y'],'test'),([r,r],['x','x'],'test'),([r],['x'],'validation')]:
        with pytest.raises(ValueError):
            EvaluationImages(tmp_path,rows,ids,split)
    r['road_clear_valid']='0'
    with pytest.raises(ValueError):
        validate_membership([r],['x'],'test')


def test_load_selected_rejects_changed_policy(tmp_path,monkeypatch):
    from src.abstention import evaluate,provenance
    context={'ids':['x'],'probabilities':np.zeros((1,5)), 'truth':['SLOW'], 'original':['SLOW'],
             'input_hashes':{},'artifact_hashes':{}}
    candidates,selected=evaluate(context)
    folder=tmp_path/'run'; folder.mkdir()
    artifacts={'status':{'status':'complete'},'metadata':provenance(context),'candidates':candidates,
               'selected':selected,'policy':{**POLICY,'selected_width':selected['width']}}
    for name,value in artifacts.items():
        (folder/(name+'.json')).write_text(json.dumps(value))
    assert load_selected(tmp_path,'run',context)[1]==selected
    artifacts['policy']['selected_width']=.5
    (folder/'policy.json').write_text(json.dumps(artifacts['policy']))
    with pytest.raises(ValueError,match='policy changed'):
        load_selected(tmp_path,'run',context)
    (folder/'policy.json').write_text(json.dumps({**POLICY,'selected_width':0}))
    context['input_hashes']={'changed':'x'}
    with pytest.raises(ValueError,match='provenance'):
        load_selected(tmp_path,'run',context)


def test_shared_tensor_inference_and_targets_unchanged(monkeypatch):
    from src.final_evaluation import infer
    inputs=[]
    class Model:
        def __call__(self,x):
            inputs.append(x)
            return torch.zeros((len(x),5))
    original_to=torch.Tensor.to
    def cpu_to(self,*args,**kwargs):
        return self if args==('cuda',) else original_to(self,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',cpu_to)
    sample=torch.rand(3,8,8); before=sample.clone()
    probabilities,ids=infer({'balanced':Model(),'original':Model()},[(sample,'x')])
    assert inputs[0] is inputs[1] and ids==['x']
    assert torch.equal(sample,before) and probabilities['balanced'].shape==(1,5)


def test_frozen_sources_rejected_before_test_access(tmp_path,monkeypatch):
    import src.final_evaluation as module
    folder=tmp_path/'data/manifests'; folder.mkdir(parents=True)
    (tmp_path/module.LOCK).write_text(json.dumps({'protocol':module.PROTOCOL,'sources':{'old':'hash'},'environment':{}}))
    monkeypatch.setattr(module,'sources',lambda root:{'new':'hash'})
    monkeypatch.setattr(module,'load_inputs',lambda root:pytest.fail('Must reject before loading model inputs'))
    with pytest.raises(ValueError,match='changed'):
        module.validate_lock(tmp_path)


def test_browser_tree_all_patterns_and_invalid_values(tmp_path):
    from sklearn.tree import DecisionTreeClassifier
    from scripts.build_demo import export_tree,verify_browser_tree
    patterns=np.array(list(product((0,1),repeat=5)))
    targets=['STOP' if v[4] else 'SLOW' if v[0] or v[2] or not v[3] else 'GO' for v in patterns]
    tree=DecisionTreeClassifier(max_depth=4,random_state=42).fit(patterns,targets)
    root=Path(__file__).resolve().parents[1]
    verify_browser_tree(root,tree,export_tree(tree))
    program="const {classify}=require(process.argv[1]);try { classify({},[2,0,0,0,0]);process.exit(1); } catch(e) {process.stdout.write('rejected');}"
    result=subprocess.run(['node','-e',program,str(root/'web/demo/tree.js')],text=True,capture_output=True,check=True)
    assert result.stdout=='rejected'


def test_evaluation_image_hash_and_preprocessing(tmp_path):
    from src.concept_training import sha256,ConceptDataset
    r=record(); r.update(width='48',height='24',image_path='image.png')
    image=Image.fromarray(np.full((24,48,3),100,dtype=np.uint8)); image.save(tmp_path/'image.png')
    r['image_sha256']=sha256((tmp_path/'image.png').read_bytes())
    ds=EvaluationImages(tmp_path,[r],['x'],'test')
    x,sid=ds[0]; assert x.shape==(3,224,448) and sid=='x'
    r_val={**r,'experimental_split':'validation'}
    original=ConceptDataset(tmp_path,[r_val],'validation')[0][0]
    assert torch.equal(x,original)
    before=copy.deepcopy(r)
    ds_corrupt=EvaluationImages(tmp_path,[r],['x'],'test','noise_0.03')
    ds_corrupt[0]; assert r==before
    r['image_sha256']='bad'
    with pytest.raises(ValueError,match='hash'):
        ds[0]
    (tmp_path/'image.png').unlink()
    with pytest.raises(FileNotFoundError):
        ds[0]


def test_abstention_deterministic_and_refuses_overwrite(tmp_path,monkeypatch):
    import scripts.evaluate_abstention as module
    context={'ids':['x'],'probabilities':np.zeros((1,5)),'truth':['SLOW'],'original':['SLOW'],
             'input_hashes':{},'artifact_hashes':{}}
    monkeypatch.setattr(module,'load_inputs',lambda root:copy.deepcopy(context))
    a='outputs/abstention/a'; b='outputs/abstention/b'
    module.run(tmp_path,a); module.run(tmp_path,b)
    assert {p.name:p.read_bytes() for p in (tmp_path/a).iterdir()}=={p.name:p.read_bytes() for p in (tmp_path/b).iterdir()}
    with pytest.raises(FileExistsError):
        module.run(tmp_path,a)


def test_archive_restore_preserves_existing_and_rejects_hash(tmp_path):
    import io,zipfile
    from src.final_evaluation import restore_test_images
    from src.concept_training import sha256
    root=tmp_path/'repo';root.mkdir();(tmp_path/'dataset').mkdir()
    buf=io.BytesIO();Image.new('RGB',(4,2)).save(buf,format='PNG');raw=buf.getvalue()
    row={'image_path':'data/raw/cityscapes_subset/leftImg8bit/train/a/a.png','image_sha256':sha256(raw),'width':'4','height':'2'}
    with zipfile.ZipFile(tmp_path/'dataset/leftImg8bit_trainvaltest.zip','w') as z:
        z.writestr('leftImg8bit/train/a/a.png',raw)
    restore_test_images(root,[row]);path=root/row['image_path'];stamp=path.stat().st_mtime_ns
    restore_test_images(root,[row]);assert path.stat().st_mtime_ns==stamp
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='refusing replacement'):
        restore_test_images(root,[row])
