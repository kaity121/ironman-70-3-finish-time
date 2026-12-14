import subprocess
from locked_eval import *

def conclusions():
    check("PASS:" in (OUT/"check_completeness.txt").read_text(),"Completeness check missing")
    q1=csv(OUT/"tables_rq1_final.csv")
    ci=csv(OUT/"ci_dmae_final.csv")
    q2=csv(OUT/"rq2_final.csv")
    q3=csv(OUT/"rq3_final.csv")
    decision=js(OUT/"qc_sensitivity_decision.json")
    lock=verify_lock()
    major=q1.loc[q1.model.isin(T_MODELS+["RF_fixed","Hier","B2"])].copy()
    q1_out=major.pivot(index=["evaluation","checkpoint"],columns="model",values="mae_minutes").reset_index()
    leaders=[]
    for (p,c),g in major.loc[major.model.isin(T_MODELS)].groupby(["evaluation","checkpoint"]):
        winner=g.sort_values(["mae_minutes","model"]).iloc[0]
        leaders.append({"evaluation":p,"checkpoint":c,"model":winner.model,"mae_minutes":float(winner.mae_minutes),
                        "rows":int(winner.rows),"races":int(winner.races)})
    rf=ci.loc[ci.group.eq("checkpoint")&ci.left.eq("RF_fixed")]
    geography=q2.loc[q2.left.eq("CB_point")&q2.right.eq("CB_F2")]
    prepared=[]
    for row in geography.itertuples():
        if row.status=="scored":
            delta=float(row.delta_mae_minutes)
            ci_zero=str(row.ci_contains_zero).strip().lower()=="true"
        else:
            delta=None;ci_zero=None
        prepared.append(dict(evaluation=row.evaluation,checkpoint=row.checkpoint,tier=row.raw_tier,
                             rows=int(row.rows),races=int(row.races),delta_minutes=delta,ci_contains_zero=ci_zero))
    ok=q3.copy()
    ok["coverage_minus_nominal"]=ok.coverage-ok.nominal
    sum_rank=[]
    for (p,c,level),g in ok.groupby(["evaluation","checkpoint","nominal"]):
        best=g.sort_values(["interval_score_minutes","method"]).iloc[0]
        sum_rank.append(dict(evaluation=p,checkpoint=c,nominal=float(level),method=best.method,coverage=float(best.coverage),
                             score=float(best.interval_score_minutes),rows=int(best.rows),races=int(best.races)))
    atomic(OUT/"final_rq1_numbers.csv",q1_out)
    atomic(OUT/"final_rq2_numbers.csv",geography)
    atomic(OUT/"final_rq3_numbers.csv",ok)
    atomic(OUT/"final_numbers.json",dict(lock_sha256=sha(LOCK),test_dimensions={p:lock["sample_ids"][p]["test"] for p in PERIODS},
           rq1_leaders=leaders,rf_fixed_checkpoint_deltas=rf.to_dict("records"),rq2=prepared,rq3_min_score=sum_rank,qc144=decision,
           V37="Historical V1 only; no V2-versus-V1 superiority claim"))
    note=["# V38 · Số chốt", "", "Bảng RQ1: final_rq1_numbers.csv, CI: ci_dmae_final.csv. Bảng RQ2: final_rq2_numbers.csv. Bảng RQ3: final_rq3_numbers.csv.", "",
          "MAE nhỏ nhất trong bộ T theo từng kỳ và mốc", ""]
    note.extend(f"- {l['evaluation']} {l['checkpoint']}: {l['model']}, {l['mae_minutes']:.3f} phút, {l['rows']} lượt / {l['races']} giải." for l in leaders)
    note+=["","RQ2 diễn giải theo tên trong dữ liệu. Chỉ báo chênh lệch ở tầng đủ dữ liệu theo quy tắc đã khóa.",
           "RQ3 báo riêng coverage, độ rộng và interval score. Điểm interval nhỏ nhất không mặc định đáp ứng mức phủ.",
           "Evaluation II đồng thời đổi năm và nguồn giữa calibration và test.","",
           f"V32 báo cả hai mẫu theo ngưỡng khóa: {decision['report_both']}. Max |ΔMAE| = {decision['max_abs_mae_change']:.6f} phút."]
    atomic(OUT/"v38_conclusions.md","\n".join(note)+"\n")

def generate_doc(base=BASE):
    path=base/"Bao_cao_Codex_V24_V40.docx"
    build=BASE/"scripts/report_doc.py"
    subprocess.run([sys.executable,"-X","utf8","-B",str(build),str(base)],check=True)
    check(path.stat().st_size<3_000_000,"Report should stay small")
    return path

def make_report():
    data=js(OUT/"final_numbers.json")
    check(data["lock_sha256"]==sha(LOCK),"V38 linked to wrong lock")
    atomic(OUT/"report_data.json",data)
    generate_doc()

def make_poster(base=BASE):
    out=base/"out"
    lock=out/"design_lock_v2.json"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    from matplotlib.backends.backend_pdf import PdfPages
    d1=csv(out/"final_rq1_numbers.csv")
    d2=csv(out/"final_rq2_numbers.csv")
    d3=csv(out/"final_rq3_numbers.csv")
    data=js(out/"final_numbers.json")
    check(data["lock_sha256"]==sha(lock),"Poster data linked to wrong lock")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    colors={"LR":"#5D7390","RF_tuned":"#B25D29","CB_point":"#08645F","q50":"#703A7D"}
    names={"LR":"LR","RF_tuned":"RF tinh chỉnh","CB_point":"CatBoost điểm","q50":"Quantile q50 gốc"}
    fig=plt.figure(figsize=(17,12),facecolor="#F5F8F8")
    form=fig.add_gridspec(2,2,left=.07,right=.96,bottom=.195,top=.79,hspace=.58,wspace=.35)
    ax=fig.add_subplot(form[0,0]); ax2=fig.add_subplot(form[0,1])
    geo=fig.add_subplot(form[1,0]); cover=fig.add_subplot(form[1,1])
    limits=d1[["LR","RF_tuned","CB_point","q50","B2"]].astype(float).to_numpy()
    padding=max(1.,float(np.ptp(limits))*.06)
    for p,axis in [("I",ax),("II",ax2)]:
        table=d1.loc[d1.evaluation.eq(p)].set_index("checkpoint").loc[list(CP)]
        for key,color in colors.items():
            axis.plot(list(CP),table[key].astype(float),color=color,marker="o",linewidth=2.5,label=names[key])
        axis.plot(list(CP),table.B2.astype(float),color="#535353",ls="--",label="B2")
        axis.set(title=f"RQ1 · Evaluation {p}",ylabel="MAE (phút)")
        axis.grid(axis="y",alpha=.25)
        axis.set_ylim(float(limits.min())-padding,float(limits.max())+padding)
        n=data["test_dimensions"][p]
        axis.text(0,-.24,f"{n['rows']:,} lượt / {n['races']} giải · test",transform=axis.transAxes,fontsize=10)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.55,.86),ncol=5,frameon=False)
    for j,(p,tier,label,col) in enumerate([
        ("I","seen_fit","I · gặp khi fit","#426899"),("I","calibration_only","I · chỉ calibration","#B25D29"),
        ("I","new","I · chưa gặp","#08645F"),("II","new","II · chưa gặp","#703A7D")]):
        g=d2.loc[d2.evaluation.eq(p)&d2.raw_tier.eq(tier)&d2.status.eq("scored")].set_index("checkpoint")
        check(len(g)==3,f"Poster RQ2 {p}/{tier}")
        n=int(g.iloc[0].rows);races=int(g.iloc[0].races)
        geo.bar(np.arange(3)+(j-1.5)*.19,g.loc[list(CP),"delta_mae_minutes"].astype(float),
                width=.17,label=f"{label} ({n:,} / {races})",color=col)
    geo.axhline(0,color="#666666",lw=1)
    geo.set_xticks(np.arange(3),list(CP))
    geo.set(title="RQ2 · Giá trị tên giải",ylabel="MAE(F3) − MAE(F2) (phút)")
    geo.legend(ncol=2,loc="upper left",bbox_to_anchor=(0,-.15),frameon=False,fontsize=9)

    plot=d3.loc[d3.checkpoint.eq("C2")].copy()
    plot["group"]=plot.evaluation+" · "+plot.nominal.map(lambda x:f"{float(x):.0%}")
    labels=["I · 80%","I · 90%","II · 80%","II · 90%"]
    for j,(method,col) in enumerate([("Residual","#426899"),("Quantile","#B25D29"),("CQR","#08645F")]):
        xx=plot.loc[plot.method.eq(method)].set_index("group").loc[labels]
        cover.bar(np.arange(4)+(j-1)*.24,xx.coverage*100,width=.21,color=col,label=method)
    cover.scatter(np.arange(4),[80,90,80,90],marker="_",s=450,color="#222222",label="Mức danh nghĩa")
    cover.set_xticks(np.arange(4),labels)
    cover.set_ylim(0,105)
    cover.yaxis.set_major_formatter(mt.PercentFormatter())
    cover.set(title="RQ3 · Khoảng dự báo ở C2",ylabel="Độ phủ thực tế",xlabel="Kỳ và mức danh nghĩa · seed 42")
    cover.legend(ncol=2,loc="upper left",bbox_to_anchor=(0,-.22),frameon=False,fontsize=9)
    fig.text(.07,.94,"IRONMAN 70.3 V2",fontsize=37,fontweight="bold",color="#122E36")
    fig.text(.07,.895,"Dự báo tổng thời gian hoàn thành theo thông tin có tại mỗi mốc",fontsize=20,color="#264E53")
    fig.text(.07,.048,"Test I 2019–2020 · Test II 2021–2023. Kỳ II đồng thời đổi năm và nguồn dữ liệu. V1 là tham chiếu lịch sử.",
             fontsize=11,color="#28434B")
    fig.text(.07,.026,"Nguồn: bảng đã chốt V38. Chú giải RQ2 ghi lượt / giải theo raw_tier.",
             fontsize=9,color="#506168")
    path=out/"poster_V40.pdf"
    with PdfPages(path) as pdf:
        pdf.savefig(fig,facecolor=fig.get_facecolor())
    plt.close(fig)
    check(path.stat().st_size>10000,"Poster missing or empty")
    atomic(out/"poster_plot_data_rq1.csv",d1)
    atomic(out/"poster_plot_data_rq2.csv",d2)
    atomic(out/"poster_plot_data_rq3_c2.csv",plot)
    # Regenerate the small final report with its V40 artifact and checks included.
    generate_doc(base)

