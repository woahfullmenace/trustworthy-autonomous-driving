"""Build the editable IEEE draft from report-only text, figures and saved data."""
from pathlib import Path
import sys
import json
import re
import copy
import hashlib
ROOT=Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT/'outputs/report_tools'))
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION_START
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT=ROOT/'docs/draft_report'
TEMPLATE=OUT/'source/ieee-conference-letter-editable.docx'
def read(path):return json.loads((ROOT/path).read_bytes())
def pct(x):return f'{100*x:.2f}'
def score(x):return '—' if x is None else f'{x:.3f}'
final=read('docs/FINAL_RESULTS.json');test=final['test']['clean'];val=read('outputs/concept_comparison/balanced_v3/metrics.json')
direct=read('outputs/action_training/pilot_v1/metrics.json')['model']
selection=final['validation_abstention'];selective=test['balanced_selective']
concept_labels={'pedestrian_present':'Pedestrian','vehicle_present':'Vehicle','cyclist_present':'Cyclist','road_clear':'Road clear','obstacle_close':'Close obs.'}

tables={
 'dataset':(['Split','Images','STOP','SLOW','GO'],[['Training',342,10,300,32],['Validation',74,3,64,7],['Test',74,3,64,7],['Total',490,16,428,46]],None),
 'validation':(['Model','Concept\nmacro F1','Category\nacc. (%)','Category\nmacro F1','STOP\nrecall'],
    [[label,score(val[key]['concepts']['macro_f1']),pct(val[key]['actions']['accuracy']),score(val[key]['actions']['macro_f1']),score(val[key]['actions']['stop_recall'])] for label,key in [('V1','baseline'),('V2','finetuned_v2'),('V3 balanced','candidate')]]+
    [['Direct','—',pct(direct['accuracy']),score(direct['macro_f1']),score(direct['stop_recall'])],['Always SLOW','—',pct(val['always_slow']['accuracy']),score(val['always_slow']['macro_f1']),score(val['always_slow']['stop_recall'])]],None),
 'test':(['Model','Accuracy\n(%)','Macro\nF1','STOP\nrecall','SLOW\n→ GO'],[[label,pct(test[key]['actions']['accuracy']),score(test[key]['actions']['macro_f1']),score(test[key]['actions']['stop_recall']),test[key]['actions']['slow_to_go_errors']] for label,key in [('V1','original'),('V2','finetuned'),('V3 balanced','balanced'),('Direct','direct'),('Always SLOW','always_slow')]],'All five methods have zero STOP-to-GO errors on clean test images.'),
 'confusion':(['Target \\ Predicted','STOP','SLOW','GO'],[[label,*row] for label,row in zip(['STOP','SLOW','GO'],test['balanced']['actions']['confusion_matrix'])],None),
 'concepts':(['Concept','Pos./\nneg.','Prec.','Recall','F1','Spec.'],[[concept_labels[key],f'{v["positive"]}/{v["negative"]}',score(v['precision']),score(v['recall']),score(v['f1']),score(v['specificity'])] for key,v in test['balanced']['concepts']['concepts'].items()],'Prec. = precision; Spec. = specificity. Macro F1 = 0.7041 across all five concepts.'),
 'intervention':(['Trial','Images\nedited','Fixed\n/10','New\nharms','Acc.\n(%)','Macro\nF1'],[[{'original':'No edit','one':'One (fixed order)','all':'All concepts',**concept_labels}[key],v['samples_corrected'],f'{v["fixed_errors"]}/10',v['harmed_correct_actions'],pct(v['action_metrics']['accuracy']),score(v['action_metrics']['macro_f1'])] for key,v in final['test_interventions'].items()],'Each named-concept trial starts from the original predictions. Assisted results use annotation answers.'),
 'selective':(['Split','Keep /\nrequest','Errors\nrejected','Correct\nrejected','Errors\nleft','Retained\nerror (%)'],[[name,f'{m["retained"]}/{m["requests"]}',m['errors_rejected'],m['correct_rejected'],m['remaining_errors'],pct(m['selective_error'])] for name,m in [('Validation',selection),('Test',selective)]],None),
 'corruptions':(['Condition','Acc.\n(%)','Requests','Coverage\n(%)','Retained\nerror (%)','STOP\n→ GO'],[[{'clean':'Clean','blur_1':'Blur 1','blur_2':'Blur 2','darkness_0.7':'Dark 0.7','darkness_0.4':'Dark 0.4','noise_0.03':'Noise 0.03','noise_0.08':'Noise 0.08'}[key],pct(v['balanced']['actions']['accuracy']),v['balanced_selective']['requests'],pct(v['balanced_selective']['coverage']),pct(v['balanced_selective']['selective_error']),v['balanced_selective']['stop_to_go_errors']] for key,v in final['test'].items() if key!='annotation_reference'],'STOP → GO counts accepted errors only. Direct accuracy is 86.49% in every condition.')}

doc=Document(TEMPLATE)
# Retain template styles and theme but remove every sample paragraph/table/section.
body=doc._element.body
for child in list(body):body.remove(child)
sect=OxmlElement('w:sectPr');body.append(sect)
sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.75);sec.bottom_margin=Inches(1)
sec.left_margin=Inches(.6201388889);sec.right_margin=Inches(.6201388889)
sec.header_distance=Inches(.5);sec.footer_distance=Inches(.5)
def columns(section,n):
    cols=section._sectPr.find(qn('w:cols'))
    if cols is None:cols=OxmlElement('w:cols');section._sectPr.append(cols)
    cols.set(qn('w:num'),str(n));cols.set(qn('w:space'),'360');cols.set(qn('w:equalWidth'),'1')
columns(sec,1)

# The downloaded template is strict OOXML. Normalize the style measurements
# while retaining its named roles, fonts, title size and conference geometry.
for name in ['Normal','Body Text','Heading 1','Heading 2','paper title','Author','Abstract','Keywords','figure caption','references','table head','table copy','table col head']:
    style=doc.styles[name]
    for node in list(style.element):
        if node.tag in (qn('w:pPr'),qn('w:rPr')):style.element.remove(node)
    style.font.name='Times New Roman';style.font.size=Pt(10);style.font.color.rgb=RGBColor(0,0,0)
    pf=style.paragraph_format;pf.space_before=Pt(0);pf.space_after=Pt(0);pf.line_spacing=1
    pf.widow_control=True
normal=doc.styles['Body Text'];normal.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
normal.paragraph_format.first_line_indent=Inches(.2);normal.paragraph_format.space_after=Pt(6)
for name in ['Heading 1','Heading 2']:
    s=doc.styles[name];s.paragraph_format.keep_with_next=True;s.paragraph_format.keep_together=True
    s.paragraph_format.space_before=Pt(8 if name=='Heading 1' else 6)
    s.paragraph_format.space_after=Pt(4 if name=='Heading 1' else 3)
    s.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER if name=='Heading 1' else WD_ALIGN_PARAGRAPH.LEFT
doc.styles['Heading 1'].font.small_caps=True;doc.styles['Heading 2'].font.italic=True
doc.styles['paper title'].font.size=Pt(24);doc.styles['paper title'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.styles['paper title'].paragraph_format.space_after=Pt(10)
doc.styles['Author'].font.size=Pt(11);doc.styles['Author'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.styles['Author'].paragraph_format.space_after=Pt(12)
for name in ['Abstract','Keywords']:
    s=doc.styles[name];s.font.size=Pt(9);s.font.bold=True;s.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;s.paragraph_format.space_after=Pt(6)
for name in ['figure caption','references','table head','table copy','table col head']:
    doc.styles[name].font.size=Pt(8)
doc.styles['figure caption'].paragraph_format.space_after=Pt(8)
doc.styles['figure caption'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
doc.styles['references'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
doc.styles['references'].paragraph_format.left_indent=Inches(.17)
doc.styles['references'].paragraph_format.first_line_indent=Inches(-.17)
doc.styles['references'].paragraph_format.space_after=Pt(4)
doc.styles['table head'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.styles['table head'].paragraph_format.keep_with_next=True
doc.styles['table head'].paragraph_format.space_before=Pt(4)
doc.styles['table head'].paragraph_format.space_after=Pt(4)
doc.styles['table col head'].font.bold=True
for name in ['table col head','table copy']:
    doc.styles[name].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER

# Remove template header/footer content and obsolete tracked edits.
for part in (sec.header,sec.footer):
    for p in part.paragraphs:p.text=''
settings=doc.settings.element
for tag in ('w:trackRevisions','w:documentProtection','w:writeProtection'):
    for node in list(settings.findall(qn(tag))):settings.remove(node)
title='Interpretable Road-Scene Classification with Concept Bottlenecks and Human Suggestions'
doc.add_paragraph(title,'paper title')
doc.add_paragraph('Jaykumar Kabra — DAL169429\nShreyas Ranga — DAL277849','Author')
section=doc.add_section(WD_SECTION_START.CONTINUOUS);columns(section,2)
COL=(8.5-2*.6201388889-.25)/2

def add_picture(key,caption):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(3)
    p.paragraph_format.keep_with_next=True;p.paragraph_format.keep_together=True
    p.add_run().add_picture(str(OUT/'figures'/f'{key}.png'),width=Inches(COL))
    caption_p=doc.add_paragraph(caption,'figure caption');caption_p.paragraph_format.keep_together=True

def add_table(key,caption):
    headers,rows,note=tables[key]
    doc.add_paragraph(caption,'table head')
    table=doc.add_table(rows=1,cols=len(headers));table.autofit=False
    widths=[COL/len(headers)]*len(headers)
    if key in ('validation','test'):widths=[.86]+[(COL-.86)/(len(headers)-1)]*(len(headers)-1)
    if key=='concepts':widths=[.78,.52]+[(COL-1.30)/4]*4
    if key=='intervention':widths=[.86]+[(COL-.86)/5]*5
    if key=='confusion':widths=[1.30]+[(COL-1.30)/3]*3
    if key=='corruptions':widths=[.70]+[(COL-.70)/5]*5
    if key=='selective':widths=[.68]+[(COL-.68)/5]*5
    for col,width in zip(table.columns,widths):col.width=Inches(width)
    for i,text in enumerate(headers):table.rows[0].cells[i].text=str(text)
    for values in rows:
        cells=table.add_row().cells
        for cell,value in zip(cells,values):cell.text=str(value)
    props=table._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for name in ['top','bottom','insideH']:
        edge=OxmlElement('w:'+name);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'808080');borders.append(edge)
    props.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for name,value in [('top',35),('bottom',35),('left',35),('right',35)]:
        edge=OxmlElement('w:'+name);edge.set(qn('w:w'),str(value));edge.set(qn('w:type'),'dxa');margins.append(edge)
    props.append(margins)
    for ri,row in enumerate(table.rows):
        trPr=row._tr.get_or_add_trPr();trPr.append(OxmlElement('w:cantSplit'))
        if ri==0:trPr.append(OxmlElement('w:tblHeader'))
        for cell,width in zip(row.cells,widths):
            cell.width=Inches(width)
            for p in cell.paragraphs:
                p.style=doc.styles['table col head' if ri==0 else 'table copy']
                p.paragraph_format.keep_with_next=ri<len(table.rows)-1
                p.paragraph_format.keep_together=True
    if note:
        p=doc.add_paragraph(note,'figure caption');p.paragraph_format.space_before=Pt(3)
    else:
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=Pt(2);p.add_run().font.size=Pt(2)

text=(OUT/'source/manuscript.md').read_text(encoding='utf-8')
mode='body';references=False
for block in re.split(r'\n\s*\n',text.strip()):
    if block.startswith('@abstract'):
        if '\n' in block:doc.add_paragraph('Abstract—'+block.split('\n',1)[1],'Abstract')
        else:mode='abstract'
        continue
    if block.startswith('@keywords'):
        if '\n' in block:doc.add_paragraph('Index Terms—'+block.split('\n',1)[1],'Keywords')
        else:mode='keywords'
        continue
    if block.startswith('## '):
        heading=block[3:];doc.add_paragraph(heading,'Heading 1');mode='body';references=heading=='REFERENCES';continue
    if block.startswith('### '):
        doc.add_paragraph(block[4:],'Heading 2');continue
    if block.startswith('{{figure:'):
        key,caption=block[len('{{figure:'):-2].split('|',1);add_picture(key,caption);continue
    if block.startswith('{{table:'):
        key,caption=block[len('{{table:'):-2].split('|',1);add_table(key,caption);continue
    if mode=='abstract':
        doc.add_paragraph('Abstract—'+block,'Abstract');mode='body'
    elif mode=='keywords':
        doc.add_paragraph('Index Terms—'+block,'Keywords');mode='body'
    else:
        p=doc.add_paragraph(block,'references' if references else 'Body Text')
        if references:p.paragraph_format.keep_together=True

doc.core_properties.title=title
doc.core_properties.author='Jaykumar Kabra; Shreyas Ranga'
doc.core_properties.subject='Coursework full draft for peer review'
doc.core_properties.keywords='concept bottleneck; ResNet18; human suggestions; selective prediction'
doc.core_properties.comments='Full draft; results verified against saved artifacts. No model training or tuning performed for report preparation.'
path=OUT/'IEEE_Coursework_Draft.docx';doc.save(path)
(OUT/'source/tables.json').write_text(json.dumps(tables,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print(f'Saved {path}; source words={len(text.split())}; figures=6; tables=8')
