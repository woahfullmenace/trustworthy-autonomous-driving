"""Read-only checks of experiment sources; write report-only quality records.

This does not import training/evaluation modules, load photographs, or run models.
"""
from pathlib import Path
import collections
import csv
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'docs/draft_report'
sys.path.append(str(ROOT / 'outputs/report_tools'))
import pymupdf
from docx import Document
from docx.oxml.ns import qn


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


lock_path = ROOT / 'data/manifests/final_evaluation_lock.json'
lock = read('data/manifests/final_evaluation_lock.json')
final = read('docs/FINAL_RESULTS.json')
assert sha(lock_path) == final['lock_sha256'], 'Evaluation lock changed'
hashes = {**lock['sources'], **final['output_hashes']}
for name, expected in hashes.items():
    assert sha(ROOT / name) == expected, f'Changed experiment artifact: {name}'

raw_metrics = read('outputs/final_evaluation/pilot_v1/metrics.json')
assert raw_metrics == final['test'], 'Final metrics differ from recorded summary'
assert read('outputs/final_evaluation/pilot_v1/intervention_metrics.json') == final['test_interventions']
assert read('outputs/abstention/pilot_v1/selected.json') == final['validation_abstention']
test = final['test']['clean']
assert abs(test['balanced']['actions']['accuracy'] - 64/74) < 1e-12
assert round(test['balanced']['actions']['macro_f1'], 4) == .5859
assert test['balanced']['actions']['confusion_matrix'] == [[1,2,0],[0,61,3],[0,5,2]]
assert test['direct']['actions']['confusion_matrix'] == [[0,3,0],[0,64,0],[0,7,0]]
one = final['test_interventions']['one']
assert (one['fixed_errors'], one['harmed_correct_actions'], one['samples_corrected']) == (8,4,46)
assert abs(one['action_metrics']['accuracy'] - 68/74) < 1e-12
sel = test['balanced_selective']
assert (sel['requests'],sel['retained'],sel['remaining_errors']) == (9,65,9)
assert abs(sel['selective_error'] - 9/65) < 1e-12
assert abs(final['test']['blur_2']['balanced']['actions']['accuracy'] - 40/74) < 1e-12
assert final['frozen_policy']['selected_width'] == .03

with (ROOT/'data/manifests/experimental_splits.csv').open(newline='',encoding='utf-8') as stream:
    split_rows=list(csv.DictReader(stream))
with (ROOT/'data/manifests/action_labels.csv').open(newline='',encoding='utf-8') as stream:
    actions={r['sample_id']:r['action'] for r in csv.DictReader(stream)}
counts=collections.Counter((r['experimental_split'],actions[r['sample_id']]) for r in split_rows)
assert len(split_rows)==490
assert [counts[('train',c)] for c in ('STOP','SLOW','GO')] == [10,300,32]
for split in ('validation','test'):
    assert [counts[(split,c)] for c in ('STOP','SLOW','GO')] == [3,64,7]

pdf=pymupdf.open(OUT/'IEEE_Coursework_Draft.pdf')
doc=Document(OUT/'IEEE_Coursework_Draft.docx')
assert len(pdf)==9, f'Expected nine pages, got {len(pdf)}'
assert len(doc.tables)==8 and len(doc.inline_shapes)==6
assert abs(doc.sections[0].page_width.inches-8.5)<.001
assert abs(doc.sections[0].page_height.inches-11)<.001
assert doc.sections[1]._sectPr.find(qn('w:cols')).get(qn('w:num'))=='2'
assert doc.styles['Body Text'].font.size.pt==10
assert doc.styles['paper title'].font.size.pt==24
all_text='\n'.join(page.get_text() for page in pdf)
flat=re.sub(r'\s+',' ',all_text)
for phrase in ['Jaykumar Kabra','DAL169429','Shreyas Ranga','DAL277849',
               '86.49%','91.89%','54.05%','0.5859','13.85%','13.51%',
               'REQUEST HUMAN SUGGESTION','REFERENCES','CONCLUSION']:
    assert phrase in flat, f'Missing PDF content: {phrase}'
for forbidden in ['\ufffd','{{','@abstract','@keywords','INSERT HERE','First A. Author','REQUEST HUMAN CONTROL']:
    assert forbidden not in all_text, f'Unresolved content: {forbidden}'
for num in range(1,7):
    assert flat.count(f'Fig. {num}.')==1, f'Figure caption {num}'
    assert flat.count(f'Fig. {num}')>=2, f'Figure {num} not discussed'
for num in range(1,9):
    assert flat.count(f'[{num}]')>=2, f'Reference {num} not cited'
for label in ('I','II','III','IV','V','VI','VII','VIII'):
    assert f'TABLE {label}.' in flat
for section in ('INTRODUCTION','RELATED WORK','DATASET AND LABEL CONSTRUCTION',
                'PROPOSED METHOD','EXPERIMENTAL SETUP AND METRICS','RESULTS',
                'DISCUSSION AND LIMITATIONS','PROJECT STATUS AND PEER-REVIEW PRIORITIES'):
    assert section in flat

pages=[]
for i,page in enumerate(pdf):
    assert abs(page.rect.width-612)<1 and abs(page.rect.height-792)<1
    chars=[c for b in page.get_text('rawdict')['blocks'] if 'lines' in b
           for l in b['lines'] for s in l['spans'] for c in s['chars'] if c['c'].strip()]
    for char in chars:
        x0,y0,x1,y1=char['bbox']
        assert x0>=43 and x1<=569 and y0>=52 and y1<=722, (i+1,char)
    pages.append({'page':i+1,'words_in_extracted_text':len(page.get_text().split()),
                  'figures':len(page.get_image_info()),'text_within_margins':True})

provenance={
    'report_finalized':'2026-11-18',
    'template_landing_page':'https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/',
    'template_download':'https://attend.ieee.org/e12-2025/wp-content/uploads/sites/684/conference-template-letter.docx',
    'template_note':'IEEE-hosted US Letter conference template; central download returned an empty response. Original preserved; a working copy normalizes strict OOXML namespaces for python-docx.',
    'template_original_sha256':sha(OUT/'source/ieee-conference-letter-original.docx'),
    'template_working_sha256':sha(OUT/'source/ieee-conference-letter-editable.docx'),
    'format':{'paper':'US Letter','columns':2,'column_gap_inches':.25,
              'top_margin_inches':.75,'bottom_margin_inches':1,
              'side_margin_inches':.6201388889,'body_font':'Times New Roman 10 pt',
              'title_font':'Times New Roman 24 pt','caption_reference_font':'Times New Roman 8 pt'},
    'renderer':'LibreOffice 26.8.3, isolated headless profile; PDF exported from delivered DOCX',
    'experiment_lock_sha256':sha(lock_path),
    'source_hashes_verified':hashes,
    'report_source_hashes':{str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted((OUT/'source').glob('*')) if p.is_file() and p.name!='provenance.json'},
    'primary_references':[
        'https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html',
        'https://openaccess.thecvf.com/content_cvpr_2016/html/Cordts_The_Cityscapes_Dataset_CVPR_2016_paper.html',
        'https://proceedings.mlr.press/v119/koh20a.html',
        'https://proceedings.mlr.press/v97/geifman19a.html',
        'https://proceedings.mlr.press/v70/guo17a.html',
        'https://arxiv.org/abs/1903.12261',
        'https://www.nature.com/articles/s42256-019-0048-x',
        'https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py'
    ]
}
(OUT/'source/provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
qa={
    'date':'2026-11-18','pdf_pages':len(pdf),'figures':6,'tables':8,'references':8,
    'source_hashes_checked':len(hashes),'source_hash_mismatches':0,
    'key_result_assertions':'passed','layout_and_content_checks':'passed',
    'rendered_page_review':'All nine pages visually inspected for clipping, legibility, figures, captions and table breaks.',
    'pages':pages,
    'deliverable_sha256':{name:sha(OUT/name) for name in ['IEEE_Coursework_Draft.docx','IEEE_Coursework_Draft.pdf']},
    'scope':'Report preparation only; no experiment, model inference, training, commit or push.'
}
(OUT/'QUALITY_CHECKS.json').write_text(json.dumps(qa,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in qa.items() if k not in ('pages','deliverable_sha256')},indent=2))
