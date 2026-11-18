"""Create report-only diagrams and plots from saved experiment results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'docs/draft_report/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
BLUE='#244b72'; GREEN='#27695c'; GOLD='#926b22'; INK='#1b2732'

def canvas(w,h):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,w);ax.set_ylim(0,h);ax.axis('off');fig.subplots_adjust(0,0,1,1)
    return fig,ax
def box(ax,x,y,w,h,text,color=BLUE,size=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.018,rounding_size=0.04',fc='#f5f8fb',ec=color,lw=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=INK,linespacing=1.25)
def arrow(ax,a,b,label=None,color=BLUE):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.9,color=color))
    if label:ax.text((a[0]+b[0])/2+.035,(a[1]+b[1])/2,label,fontsize=7,color=INK,va='center')
def save(fig,name):
    for ext in ('svg','pdf','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=450,facecolor='white')
    plt.close(fig)

fig,ax=canvas(3.5,3.05)
ax.text(.87,2.92,'DIRECT CLASSIFIER',ha='center',color=BLUE,fontweight='bold',fontsize=8)
ax.text(2.64,2.92,'CONCEPT PIPELINE',ha='center',color=GREEN,fontweight='bold',fontsize=8)
for x,c in [(.14,BLUE),(1.9,GREEN)]:
    box(ax,x,2.35,1.46,.36,'Road photograph',c)
    arrow(ax,(x+.73,2.34),(x+.73,2.14),color=c)
box(ax,.14,1.55,1.46,.57,'ResNet18\nthree category outputs')
arrow(ax,(.87,1.53),(.87,.90))
box(ax,.14,.40,1.46,.49,'STOP / SLOW / GO')
ax.text(.87,.16,'No explicit concept interface',ha='center',fontsize=6.9)
box(ax,1.9,1.72,1.46,.41,'ResNet18\nfive concept outputs',GREEN)
arrow(ax,(2.63,1.70),(2.63,1.53),color=GREEN)
box(ax,1.9,1.04,1.46,.47,'Probabilities → 0 / 1\nInspectable concepts',GREEN)
arrow(ax,(2.63,1.02),(2.63,.86),color=GREEN)
box(ax,1.9,.46,1.46,.37,'Saved decision tree',GREEN)
arrow(ax,(2.63,.44),(2.63,.28),color=GREEN)
ax.text(2.63,.12,'STOP / SLOW / GO',ha='center',fontsize=8,fontweight='bold',color=GREEN)
save(fig,'01_pipeline')

fig,ax=canvas(3.5,3.1)
box(ax,.10,2.55,1.45,.40,'Road photograph')
box(ax,1.93,2.55,1.45,.40,'Existing pixel labels',GREEN)
arrow(ax,(2.655,2.53),(2.655,2.33),color=GREEN)
box(ax,1.93,1.86,1.45,.43,'Fixed concept rules',GREEN)
arrow(ax,(2.655,1.84),(2.655,1.64),color=GREEN)
box(ax,1.93,1.17,1.45,.43,'Five concept targets',GREEN)
arrow(ax,(.825,2.53),(.825,1.64))
box(ax,.10,1.17,1.45,.43,'Concept-model\ntraining')
arrow(ax,(1.91,1.385),(1.57,1.385),color=GREEN)
arrow(ax,(2.655,1.15),(2.655,.96),color=GREEN)
box(ax,1.93,.48,1.45,.43,'Fixed category policy',GREEN)
arrow(ax,(2.655,.46),(2.655,.27),color=GREEN)
ax.text(2.655,.12,'STOP / SLOW / GO targets',ha='center',fontsize=7.2,color=GREEN)
ax.text(.83,.77,'Normal prediction:',ha='center',fontsize=8,fontweight='bold')
ax.text(.83,.39,'photograph only;\nno annotation mask',ha='center',fontsize=8,linespacing=1.4)
save(fig,'02_labels')

fig,ax=canvas(3.5,2.9)
box(ax,1.00,2.30,1.50,.38,'Pedestrian present?')
box(ax,.10,1.52,1.42,.38,'Road clear?')
box(ax,1.95,1.52,1.42,.38,'Obstacle close?')
arrow(ax,(1.40,2.28),(.80,1.92),'No')
arrow(ax,(2.10,2.28),(2.66,1.92),'Yes')
box(ax,.08,.75,.64,.33,'SLOW',GREEN)
box(ax,.91,.75,1.30,.33,'Cyclist present?')
arrow(ax,(.48,1.50),(.40,1.10),'No')
arrow(ax,(1.16,1.50),(1.55,1.10),'Yes')
box(ax,2.32,.75,.53,.33,'SLOW',GREEN,7)
box(ax,2.98,.75,.45,.33,'STOP',GOLD,7)
arrow(ax,(2.4,1.50),(2.58,1.10),'No')
arrow(ax,(2.96,1.50),(3.20,1.10),'Yes')
box(ax,.91,.12,.52,.30,'GO',GREEN)
box(ax,1.65,.12,.62,.30,'SLOW',GREEN)
arrow(ax,(1.23,.73),(1.17,.44),'No')
arrow(ax,(1.88,.73),(1.96,.44),'Yes')
ax.text(1.75,2.83,'Learned tree: depth 3, five leaves',ha='center',fontsize=8,fontweight='bold')
save(fig,'03_tree')

fig,ax=canvas(3.5,3.6)
box(ax,.40,3.04,2.70,.40,'Saved concept probabilities')
arrow(ax,(1.75,3.02),(1.75,2.84))
box(ax,.40,2.34,2.70,.46,'Uncertain monitored concept?\nMinimum distance from 0.5 ≤ 0.03',GOLD,7.7)
arrow(ax,(1.05,2.32),(.82,2.08),'Yes',GOLD)
arrow(ax,(2.45,2.32),(2.69,2.08),'No')
box(ax,.10,1.54,1.50,.49,'REQUEST HUMAN\nSUGGESTION',GOLD,8)
box(ax,1.92,1.54,1.45,.49,'Retain original\ntree category')
ax.text(1.75,1.32,'Separate correction pathway',ha='center',fontsize=8,fontweight='bold')
box(ax,.10,.73,1.50,.43,'User suggestion\nor annotation feedback',GREEN,7.2)
box(ax,1.92,.73,1.45,.43,'Override concept bits\nRun the same tree',GREEN,7.4)
arrow(ax,(1.62,.945),(1.90,.945),color=GREEN)
arrow(ax,(2.645,.71),(2.645,.51),color=GREEN)
box(ax,1.92,.09,1.45,.38,'Revised category',GREEN)
ax.text(.84,.29,'No retraining.\nNo automatic resolution.',ha='center',fontsize=7.3,linespacing=1.4)
save(fig,'04_suggestions')

candidates=json.loads((ROOT/'outputs/abstention/pilot_v1/candidates.json').read_bytes())
selected=json.loads((ROOT/'outputs/abstention/pilot_v1/selected.json').read_bytes())
fig,ax=plt.subplots(figsize=(3.5,2.45));valid=[c for c in candidates if c['retained']]
ax.plot([c['coverage']*100 for c in valid],[c['selective_error']*100 for c in valid],color=BLUE,marker='.',ms=3,lw=.9)
ax.axvline(70,color='#777777',ls='--',lw=.8)
ax.scatter([selected['coverage']*100],[selected['selective_error']*100],color=GOLD,s=27,zorder=4)
ax.annotate('Selected: width 0.03\n62 retained; 9 errors',xy=(selected['coverage']*100,selected['selective_error']*100),xytext=(38,35),fontsize=7,arrowprops={'arrowstyle':'->','color':GOLD,'lw':.7})
ax.set(xlabel='Automatic coverage (%)',ylabel='Retained error (%)',xlim=(0,102),ylim=(0,55))
ax.grid(alpha=.2);fig.tight_layout(pad=.7);save(fig,'05_uncertainty')

metrics=json.loads((ROOT/'outputs/final_evaluation/pilot_v1/metrics.json').read_bytes())
conditions=['clean','blur_1','blur_2','darkness_0.7','darkness_0.4','noise_0.03','noise_0.08']
labels=['Clean','Blur 1','Blur 2','Dark .7','Dark .4','Noise .03','Noise .08']
fig,axes=plt.subplots(2,1,figsize=(3.5,3.25),sharex=True)
for name,color,marker in [('balanced',GREEN,'o'),('direct',BLUE,'s')]:
    axes[0].plot(range(7),[metrics[c][name]['actions']['accuracy']*100 for c in conditions],label=name.capitalize(),color=color,marker=marker,ms=3,lw=1)
axes[0].set(ylabel='Accuracy (%)',ylim=(45,100));axes[0].legend(fontsize=7,loc='lower left',frameon=False)
axes[1].plot(range(7),[metrics[c]['balanced_selective']['coverage']*100 for c in conditions],label='Coverage',color=BLUE,marker='o',ms=3)
axes[1].plot(range(7),[metrics[c]['balanced_selective']['selective_error']*100 for c in conditions],label='Retained error',color=GOLD,marker='s',ms=3)
axes[1].set(ylabel='Percentage',ylim=(0,100),xticks=range(7),xticklabels=labels)
axes[1].tick_params(axis='x',rotation=40,labelsize=7);axes[1].legend(fontsize=7,loc='center left',frameon=False)
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout(pad=.7,h_pad=.5);save(fig,'06_robustness')
print('Created six figures in SVG, PDF and 450-dpi PNG.')
