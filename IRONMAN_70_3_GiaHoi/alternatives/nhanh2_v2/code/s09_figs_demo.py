import pandas as pd, numpy as np, matplotlib, config as C
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv(C.T+'t12_interval_quality_test.csv'); RL=pd.read_parquet(C.T+'rowlevel_predictions_and_intervals.parquet')
col={'residual':'#7f7f7f','quantile':'#1f77b4','CQR':'#d62728'}; lab={'residual':'Sai số lịch sử','quantile':'CatBoost Quantile (chưa hiệu chỉnh)','CQR':'CQR'}
def fig(level,fn):
    f,ax=plt.subplots(2,2,figsize=(12.5,8),sharex=True)
    tg=R[R.level==level].target.iloc[0]
    for j,s in enumerate(['I','II']):
        for i,m in enumerate(['residual','quantile','CQR']):
            for k,cp in enumerate(['C0','C1','C2']):
                r=R[(R.split==s)&(R.checkpoint==cp)&(R.level==level)&(R.method==m)].iloc[0]; x=k+(i-1)*.25
                ax[0][j].errorbar(x,r.coverage_pct,yerr=[[r.coverage_pct-r.cov_ci95_lo],[r.cov_ci95_hi-r.coverage_pct]],fmt='o',color=col[m],capsize=3,label=lab[m] if k==0 else None)
                ax[1][j].bar(x,r.mean_width,.22,color=col[m],label=lab[m] if k==0 else None); ax[1][j].text(x,r.mean_width+1,f'{r.mean_width:.0f}',ha='center',fontsize=7.5)
        ax[0][j].axhline(tg,color='k',ls='--',lw=1); ax[0][j].grid(alpha=.3); ax[1][j].grid(axis='y',alpha=.3)
        ax[0][j].set_title(('Giai đoạn I: calibration 2017–2018, test 2019–2020 (n=125.912; 127 giải)' if s=='I' else 'Giai đoạn II: calibration 2019–2020 (Kaggle), test 2021–2023 (Endurance)\n(n=329.366; 258 giải)'),fontsize=9.5)
        ax[1][j].set_xticks([0,1,2]); ax[1][j].set_xticklabels(['Trước giải','Sau bơi','Sau đạp'])
    ax[0][0].set_ylabel(f'Độ phủ thực nghiệm (%), mục tiêu {tg:.0f}%\n(CI 95% bootstrap theo giải)'); ax[1][0].set_ylabel('Độ rộng trung bình (phút)'); ax[0][0].legend(fontsize=8,loc='lower left')
    lo_=R[R.level==level].cov_ci95_lo.min()-1; hi_=max(R[R.level==level].cov_ci95_hi.max(),tg)+1
    for j in (0,1): ax[0][j].set_ylim(lo_,hi_)
    f.suptitle(f'Khoảng dự báo {tg:.0f}%: độ phủ (trên) và độ rộng (dưới)',fontsize=12)
    f.text(.5,.005,'Nguồn: thí nghiệm bổ sung nhánh 2 (CatBoost cấu hình cố định của Khuê, seed 42). CI chỉ phản ánh dao động giữa các giải test, không gồm dao động của calibration và seed.',ha='center',fontsize=7.5,color='#555')
    plt.tight_layout(rect=(0,.02,1,.97)); plt.savefig(C.F+fn,dpi=160); plt.close()
fig(80,'fig3_interval_80_coverage_width.png'); fig(90,'fig4_interval_90_coverage_width.png')
# ---- ca demo: chon theo vi tri ID (khong theo sai so), kiem doi chieu voi du bao tung luot cua Khue ----
d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet').set_index('resultid'); kp=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','==','CatBoost_ref'),('split','==','II')])
te=RL[(RL.split=='II')&(RL.checkpoint=='C0')].sort_values('resultid'); pick=te.resultid.values[[int(len(te)*f) for f in (.1,.5,.9)]]; rows=[];chk=[]
for rid in pick:
    g=RL[(RL.split=='II')&(RL.resultid==rid)].set_index('checkpoint'); m=d.loc[rid]; k=kp[kp.resultid==rid].set_index('checkpoint')
    for cp in ['C0','C1','C2']:
        chk.append(dict(resultid=rid,checkpoint=cp,pred_match_khue_sec=abs(g.loc[cp,'pred_point_min']*60-k.loc[cp,'pred_finish_seconds']),actual_match_cohort_sec=abs(g.loc[cp,'actual_min']*60-m.finishtime),
             pred_is_total_finish=bool(g.loc[cp,'pred_point_min']>(m.swimtime+(m.biketime if cp=='C2' else 0))/60)))
    rows.append(dict(resultid=rid,gender=m.gender,agegroup=m.agegroup,country=m.countryiso,event=m.eventlocation,year=m.eventyear,swim_min=m.swimtime/60,bike_min=m.biketime/60,
        **{f'pred_{c}_min':g.loc[c,'pred_point_min'] for c in ['C0','C1','C2']},**{f'cqr80_{c}':f"[{g.loc[c,'CQR80_lo']:.0f}, {g.loc[c,'CQR80_hi']:.0f}]" for c in ['C0','C1','C2']},
        **{f'cqr90_{c}':f"[{g.loc[c,'CQR90_lo']:.0f}, {g.loc[c,'CQR90_hi']:.0f}]" for c in ['C0','C1','C2']},actual_finish_min=g.loc['C0','actual_min']))
dm=pd.DataFrame(rows); ck=pd.DataFrame(chk); dm.to_csv(C.T+'demo_cases_II.csv',index=False); ck.to_csv(C.T+'demo_cases_II_check.csv',index=False)
assert (ck.pred_match_khue_sec<1e-6).all() and (ck.actual_match_cohort_sec<1e-6).all() and ck.pred_is_total_finish.all()
print('demo: 3 ca khop du bao Khue & cohort; du bao la tong FinishTime'); print(dm.T.to_string())
