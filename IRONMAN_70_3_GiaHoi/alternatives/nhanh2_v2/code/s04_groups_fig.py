import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import config as C; O=C.OUT; T=C.T
g=pd.read_csv(T+'t07_by_year_gender_ageband.csv')
# bang giam MAE theo nhom (C0->C1, C1->C2, C0->C2) cho tung mo hinh
w=g.pivot_table(index=['split','group_type','group','model','n_test','n_races'],columns='checkpoint',values='mae').reset_index()
w=w.dropna(subset=['C1','C2'])
w['red_C0_C1']=w.C0-w.C1; w['red_C1_C2']=w.C1-w.C2; w['red_C0_C2']=w.C0-w.C2
w['pct_C0_C2']=100*w.red_C0_C2/w.C0
w.to_csv(T+'t09_checkpoint_reduction_by_group.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.float_format','{:.2f}'.format)
for gt in ['year','gender']:
    print(w[(w.group_type==gt)&(w.model.isin(['RF','CatBoost_ref','B2']))][['split','group','model','n_test','n_races','C0','C1','C2','red_C0_C2','pct_C0_C2']].to_string())
a=w[(w.group_type=='ageband')&(w.model=='RF')][['split','group','n_test','C0','C1','C2','red_C0_C2']]; print(a.to_string())
# Hinh chinh
fig,ax=plt.subplots(1,2,figsize=(12.5,5.2),sharey=True)
t=pd.read_csv(T+'t03_mae_rmse_by_checkpoint.csv')
st={'B2':dict(c='#7f7f7f',ls='--',m='s',l='Baseline B2 cùng mốc (S_t + trung vị phần còn lại theo giới × nhóm tuổi)'),'LR':dict(c='#1f77b4',ls='-',m='o',l='LR'),'RF':dict(c='#2ca02c',ls='-',m='^',l='RF (200 cây)'),'CatBoost_ref':dict(c='#d62728',ls='-',m='D',l='CatBoost_ref (cấu hình cố định)')}
lab={'I':'Giai đoạn I: fit 2004–2016, test 2019–2020 (Kaggle)\nn = 125.912 lượt, 127 giải','II':'Giai đoạn II: fit 2004–2018, test 2021–2023 (Endurance)\nn = 329.366 lượt, 258 giải'}
for a,s in zip(ax,['I','II']):
    for m,k in st.items():
        d=t[(t.split==s)&(t.model==m)].set_index('checkpoint').mae.reindex(['C0','C1','C2'])
        if m=='B2': d['C0']=t[(t.split==s)&(t.model=='B1')&(t.checkpoint=='C0')].mae.iloc[0]
        a.plot(['Trước giải','Sau bơi','Sau đạp'],d.values,color=k['c'],ls=k['ls'],marker=k['m'],lw=2,label=k['l'])
        for x,v in zip([0,1,2],d.values): 
            if m in('RF','B2'): a.annotate(f'{v:.1f}',(x,v),textcoords='offset points',xytext=(0,8 if m=='B2' else -14),ha='center',fontsize=8,color=k['c'])
    b0=t[(t.split==s)&(t.model=='B0')&(t.checkpoint=='C0')].mae.iloc[0]; a.axhline(b0,color='#bbb',lw=1,ls=':'); a.text(2,b0+0.4,f'B0 (trung vị toàn fit) {b0:.1f}',ha='right',fontsize=8,color='#888')
    a.set_title(lab[s],fontsize=10); a.grid(alpha=.3); a.set_ylim(10,48)
ax[0].set_ylabel('MAE (phút)'); ax[0].legend(fontsize=8.5,loc='lower left')
fig.suptitle('Sai số dự báo FinishTime qua ba mốc thông tin: mô hình so với baseline cùng thông tin',fontsize=12,y=1.0)
fig.text(0.5,-0.02,'Nguồn: predictions.parquet (nhóm Khuê), MAE tính lại. Mẫu test chung cho cả ba mốc. Một seed (42). Test đã được xem trước đó, nên đây không phải đánh giá độc lập.',ha='center',fontsize=8,color='#555')
plt.tight_layout(); plt.savefig(C.F+'fig1_mae_three_checkpoints.png',dpi=170,bbox_inches='tight')
# Hinh phu: giam MAE theo moc cho cac mo hinh
fig,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
r=pd.read_csv(T+'t04_checkpoint_transitions.csv')
for a,s in zip(ax,['I','II']):
    d=r[(r.split==s)&(r.to_cp.isin(['C1','C2']))&(r.from_cp.isin(['C0','C1']))&~((r.from_cp=='C0')&(r.to_cp=='C2'))]
    ms=['B2','LR','RF','CatBoost_ref']; x=np.arange(2); wd=.2
    for i,m in enumerate(ms):
        dd=d[d.model==m].sort_values('from_cp'); a.bar(x+(i-1.5)*wd,dd.reduction_mae_min,wd,color=st[m]['c'],label=st[m]['l'],yerr=[dd.reduction_mae_min+dd.ci95_delta_mae_lo*1,-dd.ci95_delta_mae_hi-dd.reduction_mae_min*-1] if False else None)
        for xi,v in zip(x+(i-1.5)*wd,dd.reduction_mae_min): a.text(xi,v+.2,f'{v:.1f}',ha='center',fontsize=7.5)
    a.set_xticks(x); a.set_xticklabels(['Thêm bơi\n(trước giải → sau bơi)','Thêm đạp\n(sau bơi → sau đạp)']); a.set_title('Giai đoạn '+s); a.grid(axis='y',alpha=.3)
ax[0].set_ylabel('Mức giảm MAE (phút)'); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.F+'fig2_reduction_by_step.png',dpi=170,bbox_inches='tight')

# ================= v2: nhom tuoi ma 70 (agegroup 70-74) o ky II =================
import numpy as np
from common import ci_boot
K=C.K
feat=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet',columns=['resultid','ageband','agegroup','gender','raceid','eventyear','eventlocation'])
mp=feat.drop_duplicates(['ageband','agegroup']); assert mp.ageband.is_unique; print('ageband -> agegroup:',dict(zip(mp.ageband,mp.agegroup)))
mp[['ageband','agegroup']].sort_values('ageband').to_csv(T+'ageband_label_map.csv',index=False)
g7=pd.read_csv(T+'t07_by_year_gender_ageband.csv'); lab=dict(zip(mp.ageband.astype(str),mp.agegroup)); lab.update({k:v for k,v in zip(mp.ageband,mp.agegroup)})
g7['group_label']=np.where(g7.group_type=='ageband',g7.group.astype(str).map(lambda v:lab.get(v,lab.get(int(float(v)),v)) if v.replace('.0','').isdigit() else v),g7.group.astype(str)); g7.to_csv(T+'t07_by_year_gender_ageband.csv',index=False)
p=pd.read_parquet(K+'predictions.parquet',filters=[('split','==','II'),('model','in',['B2','LR','RF','CatBoost_ref'])])
p=p.merge(feat[['resultid','ageband','agegroup','gender']],on='resultid'); p['e']=(p.pred_finish_seconds-p.actual_finish_seconds)/60
a=p[p.ageband==70]; print('II ageband 70: n lượt',a.resultid.nunique(),'giai',a.raceid.nunique(),'agegroup',a.agegroup.unique())
rows=[]
for m in ['B2','LR','RF','CatBoost_ref']:
    w=a[a.model==m].pivot_table(index=['resultid','raceid','eventyear','gender'],columns='checkpoint',values='e').reset_index()
    for x,y in [('C0','C1'),('C1','C2'),('C0','C2')]:
        d=w[y].abs()-w[x].abs(); r=ci_boot(w.raceid.values,w.eventyear.values,{'d':d.values},B=4000).loc['d']
        rows.append(dict(model=m,from_cp=x,to_cp=y,n=len(w),n_races=w.raceid.nunique(),mae_from=w[x].abs().mean(),mae_to=w[y].abs().mean(),delta_mae=r.point,ci95_lo=r.lo,ci95_hi=r.hi,bias_from=w[x].mean(),bias_to=w[y].mean()))
pd.DataFrame(rows).to_csv(T+'t20_age70_kyII_models.csv',index=False); print(pd.DataFrame(rows).round(2).to_string())
# phan tich do tap trung (RF, C0->C1)
w=a[a.model=='RF'].pivot_table(index=['resultid','raceid','eventyear','gender'],columns='checkpoint',values='e').reset_index(); w['d']=w.C1.abs()-w.C0.abs()
pr=w.groupby('raceid').agg(n=('d','size'),year=('eventyear','first'),sum_d=('d','sum'),mean_d=('d','mean'),mae_C0=('C0',lambda v:v.abs().mean()),mae_C1=('C1',lambda v:v.abs().mean())).reset_index().sort_values('sum_d',ascending=False)
pr=pr.merge(feat.drop_duplicates('raceid')[['raceid','eventlocation']],on='raceid'); pr.to_csv(T+'t20b_age70_kyII_RF_per_race.csv',index=False)
pos=pr[pr.sum_d>0]; tot=pos.sum_d.sum(); csum=pos.sum_d.cumsum()/tot
summ=dict(n_rows=len(w),n_races=len(pr),races_worse=int((pr.sum_d>0).sum()),races_better=int((pr.sum_d<0).sum()),share_rows_worse=float((w.d>0).mean()),
  net_excess_min_total=float(w.d.sum()),top5_races_share_of_positive=float(csum.iloc[min(4,len(csum)-1)]),top10_races_share_of_positive=float(csum.iloc[min(9,len(csum)-1)]),
  races_ge20_rows=int((pr.n>=20).sum()),median_rows_per_race=float(pr.n.median()),by_year={int(k):round(float(v),2) for k,v in w.groupby('eventyear').d.mean().items()},by_gender={k:round(float(v),2) for k,v in w.groupby('gender').d.mean().items()},
  rf_bias_C0=float(w.C0.mean()),rf_bias_C1=float(w.C1.mean()))
import json; json.dump(summ,open(T+'t20c_age70_kyII_concentration.json','w'),indent=1,ensure_ascii=False); print(json.dumps(summ,indent=1,ensure_ascii=False))
# so sanh voi cac nhom tuoi lan can o ky II (RF, C0->C1)
ng=p[(p.model=='RF')].pivot_table(index=['resultid','ageband'],columns='checkpoint',values='e').reset_index(); ng['d']=ng.C1.abs()-ng.C0.abs()
o=ng.groupby('ageband').agg(n=('d','size'),delta_C0_C1=('d','mean')).reset_index(); o.to_csv(T+'t20d_RF_kyII_delta_C0C1_by_ageband.csv',index=False); print(o.round(2).to_string())

# ---- v2: hinh 2b: mo hinh hon B2 cung moc (delta MAE < 0 = tot hon), CI 95% theo giai ----
t5=pd.read_csv(T+'t05_model_vs_B2_same_info.csv'); fig,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for a,s in zip(ax,['I','II']):
    for i,m in enumerate(['LR','RF','CatBoost_ref']):
        d=t5[(t5.split==s)&(t5.model==m)].sort_values('checkpoint'); x=np.arange(3)+(i-1)*.25
        a.bar(x,-d.delta_mae,.23,color=st[m]['c'],label=st[m]['l'],yerr=[-d.delta_mae-(-d.ci95_hi),(-d.ci95_lo)-(-d.delta_mae)],capsize=2)
        for xi,v,h in zip(x,-d.delta_mae,-d.ci95_lo): a.text(xi,h+.12,f'{v:.1f}',ha='center',fontsize=7.5)
    a.set_xticks(range(3)); a.set_xticklabels(['Trước giải','Sau bơi','Sau đạp']); a.set_title('Giai đoạn '+s); a.grid(axis='y',alpha=.3)
ax[0].set_ylabel('Mô hình hơn B2 cùng mốc: MAE(B2) − MAE(mô hình), phút'); ax[0].legend(fontsize=8)
fig.suptitle('Mức mô hình hơn B2 tại cùng mốc (thanh sai số: CI 95%, bootstrap theo giải)',fontsize=11); plt.tight_layout(); plt.savefig(C.F+'fig2b_model_vs_B2_same_checkpoint.png',dpi=170,bbox_inches='tight')

# ---- v2: co mau fit/test theo nhom tuoi (dung trong bao cao muc 1d) ----
dd=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet')
for s_ in ['I','II']:
    f_=dd[dd['split_'+s_]=='fit']; t_=dd[dd['split_'+s_]=='test']
    x_=pd.DataFrame({'fit_n':f_.groupby('ageband').size(),'test_n':t_.groupby('ageband').size(),'fit_median_finish_min':f_.groupby('ageband').finishtime.median()/60,'test_median_finish_min':t_.groupby('ageband').finishtime.median()/60}).round(1)
    x_.insert(0,'split',s_); x_.reset_index().to_csv(T+f't20e_fit_test_size_by_ageband_{s_}.csv',index=False)
