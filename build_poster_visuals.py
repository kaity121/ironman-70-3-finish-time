from pathlib import Path
from textwrap import fill
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

root=Path(r'D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40')
out=Path('IRONMAN_Poster_Visuals')
def read(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
lock=json.loads((root/'V24/design_lock_v2.json').read_text(encoding='utf-8-sig'))['sample_ids']
period={'I':'2019–2020','II':'2021–2023'}
stage={'C0':'Pre-race','C1':'Post-swim','C2':'Post-bike'}
models={'RF_fixed':'Fixed RF','B2':'Historical benchmark'}
points={(r['evaluation'],r['checkpoint'],r['model']):r for r in read('V29/tables_rq1_final.csv') if r['role']=='test'}
cis={(r['evaluation'],r['checkpoint'],r['group'],r['left'],r['right']):r for r in read('V29/ci_dmae_final.csv')}
names={(r['evaluation'],r['checkpoint'],r['raw_tier']):r for r in read('V30/rq2_final.csv') if (r['left'],r['right'],r['status'])==('CB_point','CB_F2','scored')}
iv={(r['evaluation'],r['checkpoint'],r['nominal'],r['method']):r for r in read('V31/rq3_final.csv') if (r['seed'],r['role'])==('42','test')}
def cohort(row,e,role='test',prefix=''):
    assert (int(row[prefix+'rows']),int(row[prefix+'races']))==tuple(lock[e][role][k] for k in ('rows','races'))
def point(e,s,m):
    r=points[e,s,m]; cohort(r,e)
    return float(r['mae_minutes'])
def interval(e,s,n,m):
    r=iv[e,s,n,m]
    cohort(r,e)
    cohort(r,e,'calibration','calibration_')
    assert 0<=float(r['coverage'])<=1 and float(r['median_width_minutes'])>0
    return r
def ci(e,s,g,l,r,reverse=False):
    x=cis[e,s,g,l,r]
    cohort(x,e)
    assert x['id_sha256']==lock[e]['test']['sha256']
    a,b,c=(float(x[k]) for k in ('delta_mae_minutes','lo95','hi95'))
    assert b<=a<=c
    return (-a,-c,-b) if reverse else (a,b,c)

ink='#182C40'; teal='#006B76'; amber='#976029'; purple='#674B88'; grid='#D9E4EB'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':'#AEBCC8','xtick.color':ink,'ytick.color':ink,'legend.frameon':False,'savefig.facecolor':'white','axes.titlesize':14})
def title(fig,text):
    fig.text(.035,.965,text,size=19,weight='bold',va='top')
def note(fig,text,width=116,y=.025):
    fig.text(.037,y,fill(text,width),size=10.5,va='bottom',linespacing=1.35)
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'Title':name.replace('_',' ')})
    fig.savefig(out/(name+'.png'),dpi=150)
    plt.close(fig)
def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color=grid)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
def n(e):
    return f'{lock[e]["test"]["rows"]:,} finishes · {lock[e]["test"]["races"]} races'

fig=plt.figure(figsize=(11,3.65))
title(fig,'Figure 1. Information available at each checkpoint')
ax=fig.add_axes([.035,.17,.93,.64]); ax.set_axis_off()
cards=[('Pre-race','Athlete and event characteristics','No observed split'),('Post-swim','Add observed swim time','Keep pre-race inputs'),('Post-bike','Add observed bike time','Keep swim time and pre-race inputs')]
for i,(heading,adds,keeps) in enumerate(cards):
    x=.325*i
    ax.add_patch(FancyBboxPatch((x+.012,.40),.30,.53,boxstyle='round,pad=.008,rounding_size=.022',facecolor=['#EEF4F8','#EAF6F5','#EAF6F5'][i],edgecolor='#B6CDD4'))
    ax.text(x+.026,.80,heading,size=16,weight='bold')
    ax.text(x+.026,.64,adds,size=11.5,weight='bold' if i else 'normal')
    ax.text(x+.026,.48,keeps,size=10.5)
    if i<2: ax.annotate('',(x+.332,.665),(x+.314,.665),arrowprops={'arrowstyle':'->','color':teal,'lw':1.4})
ax.add_patch(FancyBboxPatch((.012,.04),.95,.23,boxstyle='round,pad=.008,rounding_size=.02',fc=ink,ec=ink))
ax.text(.487,.155,'Shared forecast target  ·  Total elapsed finish time',ha='center',va='center',color='white',size=15,weight='bold')
note(fig,'The model and historical benchmark both receive the observed splits. The benchmark adds the observed split sum to a historical median of the remaining time.')
save(fig,'Figure_1_Checkpoint_Timeline')

fig,aa=plt.subplots(2,2,figsize=(11,7.25),sharey='row')
title(fig,'Figure 2. Forecast error and gains from split updates')
fig.subplots_adjust(left=.105,right=.976,top=.80,bottom=.22,hspace=.49,wspace=.13)
for j,e in enumerate(period):
    top,bot=aa[:,j]
    for i,m in enumerate(models):
        col=(teal,amber)[i]
        top.plot(range(3),[point(e,s,m) for s in stage],label=models[m],color=col,ls=('-','--')[i],marker=('o','s')[i],mfc=(col,'white')[i],lw=2.1,ms=7)
        vals=[]
        for s,t in zip(('C0','C1'),('C1','C2')):
            d,lo,hi=ci(e,t+'-'+s,'checkpoint',m,m,True)
            assert abs(d-(point(e,s,m)-point(e,t,m)))<1e-8
            vals.append((d,lo,hi))
        x=np.arange(2)+(-.17,.17)[i]
        d,lo,hi=np.array(vals).T
        bot.bar(x,d,width=.29,color=col,edgecolor=col if i==0 else amber,hatch='' if i==0 else '///',alpha=.83 if i==0 else .55,yerr=[d-lo,hi-d],capsize=3.5,error_kw={'ecolor':ink,'elinewidth':1.15})
        if e=='II':
            bot.text(x[1],d[1]-2.4,f'{d[1]:.2f}',ha='center',color='white' if i==0 else ink,weight='bold',bbox=dict(fc=teal if i==0 else '#F7EDE1',ec='none',pad=1.7))
    top.set_title(f'{period[e]}\n{n(e)}',loc='left',weight='bold',linespacing=1.25)
    top.set_xticks(range(3),list(stage.values()))
    top.set_xlim(-.25,2.25); top.set_ylim(10,46)
    bot.set_xticks(range(2),['Add swim time','Add bike time'])
    bot.set_xlim(-.47,1.47); bot.set_ylim(0,21)
    for ax in (top,bot): clean(ax)
aa[0,0].set_ylabel('MAE (min)')
aa[1,0].set_ylabel('MAE reduction (min)')
fig.legend(*aa[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.985,.91),ncol=2)
rf=ci('II','C2-C1','checkpoint','RF_fixed','RF_fixed',True)[0]
b=ci('II','C2-C1','checkpoint','B2','B2',True)[0]
d,lo,hi=ci('II','C2','B2','RF_fixed','B2',True)
assert abs(d-(point('II','C2','B2')-point('II','C2','RF_fixed')))<1e-8
assert [f'{x:.2f}' for x in (rf,b,rf-b,d,lo,hi)]==['17.84','16.40','1.43','7.34','6.82','7.87']
fig.text(.11,.142,f'2021–2023 post-bike advantage: {d:.2f} min lower MAE with fixed RF (paired 95% CI {lo:.2f}–{hi:.2f})',weight='bold',size=12,bbox=dict(fc='#EAF6F5',ec='none',pad=5))
note(fig,'Same finishes at every checkpoint within each period. Error bars show a paired 95% confidence interval for one method’s reduction. The 1.43-min difference between the bike-update reductions is descriptive and was calculated before rounding.',115)
save(fig,'Figure_2_MAE_and_Checkpoint_Updates')

def table(name,heading,header,rows,widths,caption,size=(10,3.7),bold_min=False):
    fig=plt.figure(figsize=size)
    title(fig,heading)
    ax=fig.add_axes([.035,.22,.93,.59]); ax.set_axis_off()
    t=ax.table(cellText=rows,colLabels=header,colWidths=widths,cellLoc='center',bbox=[0,0,1,1])
    t.auto_set_font_size(False); t.set_fontsize(11.5)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('white'); cell.set_linewidth(1.35)
        cell.set_facecolor(ink if i==0 else '#EFF4F7' if i%2 else '#F8FAFB')
        cell.set_text_props(color='white' if i==0 else ink,weight='bold' if i==0 else 'normal')
    if bold_min:
        for i,row in enumerate(rows,1):
            j=min(range(2,len(row)),key=lambda j:float(row[j]))
            t[i,j].set_facecolor('#D3ECE8')
            t[i,j].set_text_props(weight='bold')
    note(fig,caption,105 if size[0]>=9 else 59)
    save(fig,name)
model4=('LR','RF_tuned','CB_point','q50')
tab1=[[period[e],stage[s],*[f'{point(e,s,m):.2f}' for m in model4]] for e in period for s in stage]
for e,expected in [('I',(-.66,-1.22,-.23)),('II',(.03,-.07,.12))]:
    triple=ci(e,'C2','T','CB_point','RF_tuned')
    assert tuple(round(x,2) for x in triple)==expected
    assert abs(triple[0]-(point(e,'C2','CB_point')-point(e,'C2','RF_tuned')))<1e-8
table('Table_1_Same_Checkpoint_Models','Table 1. Model accuracy with the same checkpoint information',
      ['Period','Checkpoint','OLS','Tuned RF','Point CatBoost','CatBoost median'],tab1,[.15,.17,.10,.14,.20,.24],
      'MAE in minutes. Tuned RF is used for this same-checkpoint comparison. Bold marks the lowest observed error in each row. Post-bike point CatBoost minus tuned RF: −0.66 min (95% CI −1.22 to −0.23) in 2019–2020 and +0.03 min (−0.07 to +0.12) in 2021–2023.',bold_min=True)

fig=plt.figure(figsize=(11,5.25))
title(fig,'Figure 3. Change in MAE after adding the recorded event name')
ax=fig.add_axes([.40,.25,.34,.58]); ax.set_xlim(-2,2); ax.set_ylim(.45,9.65)
ax.set_xticks(range(-2,3)); ax.set_yticks([])
ax.spines[['left','top','right']].set_visible(False)
ax.axvline(0,color=ink,ls='--',lw=1.15)
ax.axhline(4.1,color=grid)
ax.set_xlabel('MAE with name − MAE without name (min)',labelpad=8)
t=ax.get_yaxis_transform()
ax.text(-1.06,9.3,'Checkpoint and name history',transform=t,weight='bold',clip_on=False)
ax.text(1.04,9.3,'ΔMAE [paired 95% CI]',transform=t,weight='bold',clip_on=False)
keys=[('I','C2','seen_fit'),('I','C2','calibration_only'),('I','C2','new'),('II','C0','new'),('II','C1','new'),('II','C2','new')]
history={'seen_fit':'Seen in training','calibration_only':'Calibration only','new':'Unseen'}
for e,y in [('I',8.55),('II',3.8)]:
    ax.text(-1.06,y,period[e]+'  ·  '+n(e),transform=t,va='center',weight='bold',clip_on=False,size=10.8)
for y,key in zip([7.55,6.55,5.55,2.85,1.85,.85],keys):
    e,s,tier=key; r=names[key]
    delta,lo,hi=[float(r[k]) for k in ('delta_mae_minutes','lo95','hi95')]
    assert abs(delta-(float(r['mae_left_minutes'])-float(r['mae_right_minutes'])))<1e-8 and lo<=delta<=hi
    if e=='II': cohort(r,e)
    else: assert (int(r['rows']),int(r['races']))=={'seen_fit':(77565,72),'calibration_only':(27828,34),'new':(20519,21)}[tier]
    col=teal if e=='I' else amber
    ax.errorbar(delta,y,xerr=[[delta-lo],[hi-delta]],fmt='o' if e=='I' else 's',color=col,capsize=3.5,lw=1.7,ms=6)
    ax.text(-1.06,y,f'{stage[s]} · {history[tier]}  ({int(r["rows"]):,})',va='center',transform=t,clip_on=False,size=11)
    ax.text(1.04,y,f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]'.replace('-','−'),va='center',transform=t,clip_on=False,size=11)
ax.text(-.10,-.17,'← Lower MAE with name',transform=ax.transAxes,ha='right',size=10.5)
ax.text(1.10,-.17,'Higher MAE with name →',transform=ax.transAxes,ha='left',size=10.5)
note(fig,'Selected comparisons on paired finishes. Unseen event-name strings are exact names absent from both training and calibration. All names in 2021–2023 were unseen by this definition.')
save(fig,'Figure_3_Event_Name_Forest_Plot')

methods={'Residual':(teal,'o'),'Quantile':(amber,'s'),'CQR':(purple,'^')}
fig,axes=plt.subplots(2,2,figsize=(10,6.1),sharey='row',sharex='col')
title(fig,'Higher coverage came with wider intervals\nat post-bike in 2021–2023')
fig.text(.038,.83,'Figure 4. Nominal 80% prediction intervals',size=13,weight='bold')
fig.subplots_adjust(left=.125,right=.974,top=.65,bottom=.22,wspace=.13,hspace=.48)
for j,e in enumerate(period):
    axes[0,j].set_title(f'{period[e]}\n{n(e)}',loc='left',weight='bold',size=12)
    for i,(m,(col,marker)) in enumerate(methods.items()):
        rows=[interval(e,c,'0.8',m) for c in stage]
        for ax,metric in zip(axes[:,j],('coverage','median_width_minutes')):
            val=[float(r[metric])*(100 if metric=='coverage' else 1) for r in rows]
            ax.plot(np.arange(3)+(i-1)*.13,val,label=m,marker=marker,ls='None',ms=7,color=col,mfc='white' if i==1 else col)
    top,low=axes[:,j]
    top.axhline(80,ls='--',lw=1.05,color=ink,label='Nominal 80%')
    top.set_ylim(68,85.5)
    low.set_ylim(30,135); low.set_yticks([40,60,80,100,120])
    low.set_xlim(-.34,2.34)
    low.set_xticks(range(3),list(stage.values()))
    for ax in (top,low): clean(ax)
axes[0,0].set_ylabel('Empirical\ncoverage (%)')
axes[1,0].set_ylabel('Median width (min)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.57,.77),ncol=4)
note(fig,'Coverage and width are measured on the same test finishes for each period (seed 42). At post-bike in 2021–2023, residual, quantile, and CQR intervals covered 73.8%, 81.7%, and 82.7%, with median widths of 42.03, 51.43, and 52.54 min.',110)
for m,expected in zip(methods,[(73.8,42.03),(81.7,51.43),(82.7,52.54)]):
    r=interval('II','C2','0.8',m)
    assert (round(float(r['coverage'])*100,1),round(float(r['median_width_minutes']),2))==expected
save(fig,'Figure_4_Coverage_and_Width_80')

tab2=[]
for m in methods:
    r=interval('II','C2','0.9',m)
    tab2.append([m,f'{100*float(r["coverage"]):.1f}%',f'{float(r["median_width_minutes"]):.2f} min'])
assert [r[1:] for r in tab2]==[['84.8%','56.10 min'],['89.9%','65.50 min'],['90.9%','67.48 min']]
table('Table_2_Nominal_90_Post_Bike','Table 2. Nominal 90% intervals',
      ['Method','Empirical\ncoverage','Median\nwidth'],tab2,[.32,.35,.33],
      'Post-bike, 2021–2023. Same 329,366 finishes and seed 42 as the corresponding 80% comparison.',size=(5.15,2.78))

(out/'Methods_calibration.txt').write_text(
    'We fitted the point and quantile models on the training cohort. For each evaluation period and checkpoint, we used a separate calibration cohort to estimate the residual radius and the CQR adjustment. Raw quantile intervals used the sorted fitted bounds without a calibration adjustment. We evaluated all three methods on the same test finishes (seed 42).\n\n'
    '2019–2020 test: calibrated on 2017–2018 (201,778 finishes, 203 races).\n'
    '2021–2023 test: calibrated on 2019–2020 (125,912 finishes, 127 races).\n\n'
    'Sources: V24/design_lock_v2.json and scripts/score_locked.py (intervals), V31/rq3_final.csv.\n',encoding='utf-8')
print('Exported six vector PDFs and previews. V29 contrasts, V30 selections and V31 cohort sizes verified.')



