"""Run the Codex experiment in dependency order on the frozen IRONMAN snapshots."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_data import ROOT, check_inputs, sha256

WORK = ROOT / "work"
P1 = ROOT / "pipeline/V01_V06"
P2 = ROOT / "pipeline/V06_V15"
DEV = ROOT / "pipeline/V16_V23"
EVAL = ROOT / "pipeline/V24_V40"
NEW = EVAL / "V37_moi"
REF = ROOT / "reference/results/evaluation"
CORE = ("V25", "V26", "V27", "V28", "V29", "V30", "V31", "V32", "V33", "V34", "V35", "V36")


def pprint(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require_files(*paths):
    missing = [path.relative_to(ROOT).as_posix() for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Missing previous-stage output: " + ", ".join(missing))


@contextmanager
def single_runner():
    WORK.mkdir(exist_ok=True)
    with (WORK / "run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise RuntimeError("Another run_all process is using this copy.") from err
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def environment(stage):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32:
        raise ValueError("Verified runtime: Windows x64, Python 3.13.")
    if sys.flags.optimize:
        raise ValueError("Run without -O or PYTHONOPTIMIZE. Verification requires Python assertions.")
    installed = {}
    publishing = stage in ("Full","Check","Publish","Reports")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            package, expected = line.split("==")
            report_package = package in {"python-docx","pypdf","reportlab"}
            if report_package and not publishing:
                continue
            actual = version(package)
            if actual != expected:
                raise ValueError(f"{package}: found {actual}, expected {expected} from requirements.txt")
            if not report_package:
                installed[package] = actual
    return {"python": list(sys.version_info[:3]), "packages": installed}


def guard_run(externals, env):
    # In particular the original Development cache keys do not cover changes to
    # every predictor/label. The repository runner freezes the inputs for resuming.
    keys = [*ROOT.glob("pipeline/**/scripts/*.py"), *ROOT.glob("pipeline/**/scripts/*.csv"),
            *ROOT.glob("pipeline/**/evidence/*"), *ROOT.glob("config/*.json"),
            *(ROOT/"docs"/n for n in ("Checklist_V01-V40_V2.txt","Ke_hoach_thuc_nghiem_01-17_V2.txt","De_cuong_thuc_nghiem_IRONMAN_70_3.docx")), *ROOT.glob("reference/khue/config/*.json"),
            *ROOT.glob("reference/khue/v1/*"), *ROOT.glob("reference/khue/metrics/*")]
    attrs = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(keys) if p.is_file()}
    attrs.update({r["path"]: r["sha256"] for r in externals})
    identity = {"inputs_and_source": attrs, "runtime": env}
    path = WORK / "run_identity.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("Inputs, source or packages changed. Start a clean copy for a different run.")
    if not path.exists():
        pprint(identity, path)


def run(script, *args, logfile=None):
    path = ROOT / script
    if not path.is_file():
        raise ValueError(f"Script missing: {script}")
    argv = [sys.executable, "-X", "utf8", "-B", "-u", str(path), *map(str, args)]
    entry = f"{script} {' '.join(map(str, args))}".rstrip()
    print(f"[run] {entry}", flush=True)
    logfile = logfile or WORK / "logs" / (path.stem + ".log")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a", encoding="utf-8") as log:
        log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {entry}\n")
        log.flush()
        with subprocess.Popen(argv, cwd=ROOT, stderr=subprocess.STDOUT, stdout=subprocess.PIPE,
                              encoding="utf-8", errors="replace") as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except BaseException:
                child.terminate()
                child.wait()
                raise
            code = child.wait()
        log.write(f"Exit code {code}\n")
    if code:
        raise ValueError(f"Exit {code} in {script}. See {logfile.relative_to(ROOT)}")


def stage_dir(base):
    for name in ("out", "logs"):
        (base / name).mkdir(parents=True, exist_ok=True)


def is_done(name, outputs):
    marker = WORK / "state" / f"{name}.json"
    if marker.is_file():
        old = read_json(marker)["outputs"]
        if any(old.get(path.relative_to(ROOT).as_posix()) != sha256(path) if path.is_file()
               else True for path in outputs):
            raise ValueError(f"Existing {name} output missing or changed after verification. See {marker.relative_to(ROOT)}.")
        print(f"[ok] {name}: existing verified outputs", flush=True)
        return True
    return False


def done(name, outputs):
    require_files(*outputs)
    pprint({"outputs": {p.relative_to(ROOT).as_posix(): sha256(p) for p in outputs}},
           WORK / "state" / f"{name}.json")


def data():
    baseline_outputs = tuple(P1 / "out" / n for n in (
        "flagged_ids.csv", "sample_waterfall.csv", "transition_convention.md", "source_equivalence.csv"))
    if not is_done("V01_V06", baseline_outputs):
        stage_dir(P1)
        run("pipeline/V01_V06/scripts/run_v01_v06.py")
        shutil.copyfile(P1 / "evidence/v05_site_vs_data.csv", P1 / "out/v05_site_vs_data.csv")
        run("pipeline/V01_V06/scripts/v05_write_convention.py")
        done("V01_V06", baseline_outputs)
    sample_outputs = tuple(P2 / "out" / name for name in (
        "sample_master.csv", "sample_by_checkpoint.csv", "split_roles.csv", "location_tiers.csv", "test_seen_log.md",
        "country_continent.csv", "split_role_summary.csv", "feature_allowlist.csv", "v1_count_reproduction.csv",
        "v1_mae_reproduction.csv"))
    if not is_done("V06_V15", sample_outputs):
        stage_dir(P2)
        run("pipeline/V06_V15/scripts/v08_v09.py", "--fit")
        shutil.copyfile(P2 / "evidence/web_sources.md", P2 / "out/web_sources.md")
        run("pipeline/V06_V15/scripts/run_v06_v15.py")
        run("pipeline/V06_V15/scripts/verify_delivery.py")
        done("V06_V15", sample_outputs)


def development(threads):
    require_files(P2 / "out/sample_master.csv", P2 / "out/split_roles.csv", P2 / "out/test_seen_log.md")
    stage_dir(DEV)
    outputs = tuple(DEV / p for p in ("out/delivery_status.csv", "logs/completion.log",
                                     "out/V18_selected.csv", "out/V19_selected.csv", "out/V22_selected.csv"))
    if is_done("V16_V23", outputs):
        return
    # Each successful fit writes its own cache. V19 and V20 run before V21.
    for step in ("V16", "V17", "V18", "V19", "V20", "V21", "V22"):
        run("pipeline/V16_V23/scripts/run_development.py", step, "--threads", threads,
            logfile=DEV / f"logs/{step}.log")
    run("pipeline/V16_V23/scripts/test_intervals.py")
    run("pipeline/V16_V23/scripts/verify_development.py")
    (DEV / "logs/completion.log").write_text("Verification exit code 0\n", encoding="utf-8")
    done("V16_V23", outputs)


def first_gate(threads):
    require_files(DEV / "out/delivery_status.csv", DEV / "logs/completion.log")
    run("pipeline/V24_V40/scripts/locked_eval.py", "lock", "--threads", threads)
    lock_path = EVAL / "out/design_lock_v2.json"
    gate_path = EVAL / "out/first_combination_gate.json"
    if gate_path.is_file():
        gate = read_json(gate_path)
        if gate.get("passed") and gate["lock_sha256"] == sha256(lock_path):
            print("[ok] First test combination already validated")
            return
    run("pipeline/V24_V40/scripts/locked_eval.py", "gate", "--threads", threads)


def eval_steps(threads, steps):
    run("pipeline/V24_V40/scripts/run_stage.py", *steps, "--threads", threads)


def run_v37(threads):
    require_files(EVAL / "out/final_rq1_numbers.csv", EVAL / "out/v28_prediction_checks.csv",
                  EVAL / "out/locked_scoring_labels.parquet")
    outputs = tuple(NEW / "out" / n for n in ("v1_vs_v2_same_ids.csv", "v37_paired_predictions.parquet",
                                             "v37_verification.json", "v1_historical.csv", "v37_v2_c1.csv"))
    if not is_done("V37_moi", outputs):
        run("pipeline/V24_V40/V37_moi/scripts/run_v37.py", "--threads", threads)
        done("V37_moi", outputs)


def publish(threads):
    require_files(NEW / "out/v37_verification.json", EVAL / "out/final_numbers.json")
    outputs = (NEW / "Bao_cao_Codex_V24_V40.docx", NEW / "Bao_cao_V37.docx", NEW / "out/poster_V40.pdf")
    if not is_done("Publish", outputs):
        eval_steps(threads, ("V39", "V40"))
        run("pipeline/V24_V40/V37_moi/scripts/publish_v37.py")
        done("Publish", outputs)
    print(f"[ok] Final report and poster: {NEW.relative_to(ROOT)}")


def from_snapshot():
    # Reconstruct Word/poster from small published tables without accessing raw data.
    mode = WORK / "reports_snapshot"
    shutil.copytree(REF, mode, dirs_exist_ok=True)
    old = mode / "out"
    new = mode / "V37_moi/out"
    lock_file = old / "design_lock_v2.json"
    shutil.copyfile(ROOT / "config/design_lock_reference.json", lock_file)
    lock_hash = sha256(lock_file)
    for path, field in ((old / "final_numbers.json", "lock_sha256"),
                        (old / "first_combination_gate.json", "lock_sha256"),
                        (new / "v37_protocol.json", "v24_sha256"),
                        (new / "v37_verification.json", "v24_sha256")):
        obj = read_json(path)
        obj["original_" + field] = obj[field]
        obj[field] = lock_hash
        pprint(obj, path)
    verified = read_json(new / "v37_verification.json")
    verified["original_protocol_sha256"] = verified["protocol_sha256"]
    verified["protocol_sha256"] = sha256(new / "v37_protocol.json")
    pprint(verified, new / "v37_verification.json")
    sys.path.insert(0, str(EVAL / "scripts"))
    from report_locked import make_poster

    make_poster(mode)
    run("pipeline/V24_V40/V37_moi/scripts/publish_v37.py", "--base", mode.relative_to(ROOT))
    print(f"[ok] Reports rebuilt from published tables: {mode.relative_to(ROOT) / 'V37_moi'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="Full", choices=("Full", "Check", "Data", "Development",
                        "FirstGate", "Evaluation", "V37", "Publish", "Reports", "Demo"))
    parser.add_argument("--threads", type=int, choices=range(1,13), default=4)
    args = parser.parse_args()
    env = environment(args.stage)
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name] = "2"
    if args.stage == "Demo":
        run("tools/demo_khue.py", "--threads", args.threads)
        return
    with single_runner():
        if args.stage in ("Check", "Reports"):
            run("tools/verify_package.py")
            if args.stage == "Reports":
                from_snapshot()
                return
        inputs = check_inputs()
        if args.stage == "Check":
            return
        guard_run(inputs, env)
        task, threads = args.stage, args.threads
        if task in ("Full", "Data"):
            data()
        if task in ("Full", "Development"):
            development(threads)
        if task in ("Full", "FirstGate", "Evaluation"):
            first_gate(threads)
        if task in ("Full", "Evaluation"):
            # V38 base numbers are an input for V37. The final V38–V40 are rebuilt
            # after V37 finishes, from the same locked results plus the new comparison.
            eval_steps(threads, ("V25a", *CORE, "V38"))
        if task in ("Full", "V37"):
            run_v37(threads)
        if task in ("Full", "Publish"):
            publish(threads)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        raise SystemExit(1) from error
