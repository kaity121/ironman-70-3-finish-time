import msvcrt
from contextlib import contextmanager
from locked_eval import *

@contextmanager
def ownership(name):
    path=LOG/f"{name}.runlock"
    with path.open("a+b") as handle:
        handle.seek(0,os.SEEK_END)
        if handle.tell()==0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

DEPS={
 "V25":("V24",),"V26":("V24",),"V27":("V24",),"V28":("V25","V26","V27"),
 "V29":("V28",),"V30":("V28",),"V31":("V28",),"V31fit":("V27",),"V32":("V29","V30","V31"),
 "V33":("V29",),"V34":("V24",),"V35":("V26",),"V36":("V26",),
 "V38":("V29","V30","V31","V32","V33","V34","V35","V36"),
 "V39":("V38",),"V40":("V39",)}
OUTPUT={
 "V25":"pred_locked_a.parquet","V26":"pred_locked_catboost.parquet","V27":"pred_locked_quantile.parquet",
 "V28":"v28_prediction_checks.csv","V29":"tables_rq1_final.csv","V30":"rq2_final.csv",
 "V31":"rq3_final.csv","V32":"qc_sensitivity_final.csv","V33":"legacy_vs_locked.csv",
 "V34":"robustness.csv","V35":"rq_e3_rt.csv","V36":"rq_runtime.csv",
 "V38":"final_numbers.json","V39":"report_data.json","V40":"poster_V40.pdf"}
ALIASES={"baseline":"V25a","V31fit":"V31_extra"}

def status(step):
    p=LOG/"steps"/(step+".json")
    return js(p)["status"] if p.exists() else "pending"

def require_ready(step):
    check(js(OUT/"first_combination_gate.json")["passed"],"First gate missing or failed")
    check(js(OUT/"first_combination_gate.json")["lock_sha256"]==sha(LOCK),"First gate lock mismatch")
    absent=[s for s in DEPS.get(step,()) if status(s) not in ("complete","not_applicable")]
    check(not absent,f"{step}: dependencies pending {absent}")
    if step=="V26":check((OUT/"b2_check.csv").exists(),"V26 waits for V25a B2 audit")

def execute(step,m,cfg,threads):
    if step=="V25a":
        baseline(m,cfg)
        return "B2 checks complete for 6 combinations"
    if step in ("V25","V26","V27"):
        core_steps(step,m,cfg,threads)
        return f"Verified prediction partitions: {len(list(jobs(step)))}"
    if step=="V31fit":
        pred=fit_group("V31_extra",m,cfg,threads)
        check(len(pred)==48,"Incomplete V31 sensitivity fits")
        return "48 cached sensitivity fits"
    if step in ("V28","V29","V30","V31","V32","V33"):
        import score_locked as score
        if step=="V28":score.validate(m,cfg)
        if step=="V29":score.rq1(m)
        if step=="V30":score.rq2(m)
        if step=="V31":score.intervals(m,cfg,threads)
        if step=="V32":score.sensitivity(m)
        if step=="V33":score.compare_legacy(m)
    if step in ("V34","V35","V36"):
        import extra_locked as extra
        if step=="V34":extra.robustness(m,cfg,threads)
        if step=="V35":extra.remaining(m,cfg,threads)
        if step=="V36":extra.runtime(m,cfg,threads)
    if step in ("V38","V39","V40"):
        import report_locked as report
        if step=="V38":report.conclusions()
        if step=="V39":report.make_report()
        if step=="V40":report.make_poster()
    return "Outputs verified and saved"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("steps",nargs="+",choices=["V25a","V31fit",*(s for s in STEPS[1:] if s!="V37")])
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    cfg=verify_lock()
    m=load_sample()
    for step in args.steps:
        with ownership(step):
            if status(step) in ("complete","not_applicable") and (OUT/OUTPUT.get(step,"b2_check.csv")).exists():
                log(f"{step}: existing verified outputs")
                continue
            try:
                require_ready(step)
                state(step,"running","See per-trial cache and logs")
                log(f"START {step}")
                info=execute(step,m,cfg,args.threads)
                state(step,"complete",info)
                log(f"PASS {step}: {info}")
            except Exception as err:
                where=traceback.extract_tb(err.__traceback__)[-1]
                incident(step,f"{where.filename}:{where.lineno}",str(err),"Step and dependent outputs are incomplete",
                         "Keep locked design; fix technical issue and resume verified caches or review validity if needed")
                state(step,"blocked" if isinstance(err,InvalidDesign) else "failed",str(err))
                traceback.print_exc()
                return 1
    return 0

if __name__=="__main__":
    sys.exit(main())

