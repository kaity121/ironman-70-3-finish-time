"""Kiem tra du lieu Endurance tren du lieu nhanh Khue: (a) 113 luot da loai vs 144 luot con trong test II; (b) do nhay du bao diem; (c) do nhay khoang du bao."""
import pandas as pd, numpy as np, config as C
r=pd.read_csv(C.D+'results.csv',encoding='utf-8-sig',usecols=['resultid','transition1time','transition2time','runtime','swimtime','biketime','finishtime'])
d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet',columns=['resultid','eventyear','raceid','split_I','split_II','gender']); x=d.merge(r,on='resultid'); x['src']=np.where(x.eventyear>=2021,'Endurance','Kaggle')
z=x.groupby('src').apply(lambda g:pd.Series(dict(n=len(g),t1_zero=int((g.transition1time==0).sum()),t2_zero=int((g.transition2time==0).sum()),runtime_pos=int((g.runtime>0).sum())))).reset_index(); z.to_csv(C.T+'t19c_transition_zero_by_source.csv',index=False); print(z.to_string())
g113=x[(x.finishtime<=x.swimtime+x.biketime)]; te=x[x.split_II=='test']; g144=te[te.finishtime<te.swimtime+te.biketime+te.runtime]
assert set(g113.resultid)==set(x[x.split_II=='excluded_total'].resultid) and not (set(g113.resultid)&set(g144.resultid))
tab=pd.DataFrame([dict(group='113 luot da loai (excluded_total)',definition='FinishTime <= Swim + Bike',n_rows=len(g113),n_races=g113.raceid.nunique(),years=str(g113.eventyear.value_counts().sort_index().to_dict()),status_in_manifest='excluded_total (khong nam trong test II)',in_test_II=0),
 dict(group='144 luot con trong test II',definition='FinishTime < Swim + Bike + Run (va khong thuoc nhom 113)',n_rows=len(g144),n_races=g144.raceid.nunique(),years=str(g144.eventyear.value_counts().sort_index().to_dict()),status_in_manifest='test (nam trong 329.366 luot cua ky II)',in_test_II=len(g144))]); tab.to_csv(C.T+'t25_flag_groups_113_vs_144.csv',index=False); print(tab.to_string())
g144[['resultid','raceid','eventyear']].to_csv(C.T+'flagged_ids_test_II.csv',index=False); print('144: T1=T2=0 chiem',((g144.transition1time==0)&(g144.transition2time==0)).mean())
# (b) do nhay du bao diem
p=pd.read_parquet(C.K+'predictions.parquet',filters=[('split','==','II')]); p['e']=(p.pred_finish_seconds-p.actual_finish_seconds)/60; p['flag']=p.resultid.isin(g144.resultid); rows=[]
for (cp,m),g in p.groupby(['checkpoint','model']):
    b=g[~g.flag]; rows.append(dict(split='II',checkpoint=cp,model=m,n_all=len(g),n_drop=len(b),mae_all=g.e.abs().mean(),mae_drop=b.e.abs().mean(),delta_mae=b.e.abs().mean()-g.e.abs().mean(),rmse_all=np.sqrt((g.e**2).mean()),rmse_drop=np.sqrt((b.e**2).mean()),delta_rmse=np.sqrt((b.e**2).mean())-np.sqrt((g.e**2).mean())))
S=pd.DataFrame(rows); S.to_csv(C.T+'t19_sensitivity_drop_flagged_test_II.csv',index=False)
i=S.delta_mae.abs().idxmax(); j=S.delta_rmse.abs().idxmax(); print('max|dMAE|=%.4f (%s %s) | max|dRMSE|=%.4f (%s %s)'%(S.delta_mae.abs().max(),S.loc[i,'model'],S.loc[i,'checkpoint'],S.delta_rmse.abs().max(),S.loc[j,'model'],S.loc[j,'checkpoint']))
# (c) do nhay khoang: giu nguyen mo hinh + calibration, chi bo 144 luot khoi test II
RL=pd.read_parquet(C.T+'rowlevel_predictions_and_intervals.parquet'); RL=RL[RL.split=='II']; RL['flag']=RL.resultid.isin(g144.resultid); out=[]
for cp in ['C0','C1','C2']:
  for lev,al in [(80,.2),(90,.1)]:
    for m in ['residual','quantile','CQR']:
        for tag,sub in [('all',RL[RL.checkpoint==cp]),('drop144',RL[(RL.checkpoint==cp)&(~RL.flag)])]:
            lo,hi,y=sub[f'{m}{lev}_lo'].values,sub[f'{m}{lev}_hi'].values,sub.actual_min.values
            out.append(dict(checkpoint=cp,level=lev,method=m,sample=tag,n=len(sub),coverage_pct=100*((y>=lo)&(y<=hi)).mean(),mean_width=(hi-lo).mean(),median_width=np.median(hi-lo),mean_interval_score=((hi-lo)+(2/al)*np.maximum(lo-y,0)+(2/al)*np.maximum(y-hi,0)).mean()))
O=pd.DataFrame(out); W=O.pivot_table(index=['checkpoint','level','method'],columns='sample',values=['n','coverage_pct','mean_width','median_width','mean_interval_score']).reset_index(); W.columns=['_'.join(c).strip('_') for c in W.columns]
for k in ['coverage_pct','mean_width','median_width','mean_interval_score']: W['d_'+k]=W[k+'_drop144']-W[k+'_all']
W.to_csv(C.T+'t19b_interval_sensitivity_drop144.csv',index=False); print('khoang: max|d coverage| = %.3f diem %%, max|d mean_width| = %.3f phut, max|d IS| = %.3f'%(W.d_coverage_pct.abs().max(),W.d_mean_width.abs().max(),W.d_mean_interval_score.abs().max()))
