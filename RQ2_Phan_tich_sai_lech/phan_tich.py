"""Chấm dự báo đã lưu, không huấn luyện mô hình."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
BUNDLE = ROOT / "Ban_giao_Thao_RQ2_CatBoost_diem"
BASE = BUNDLE / "01_CatBoost_diem_ma_dia_diem"
CHAT1 = ROOT / "RQ2_Dia_diem_ERA5_cung_mau" / "predictions.parquet"
IDS = ["resultid", "raceid", "eventyear"]
ACTUAL = "finishtime"
PRED = "pred_finish_seconds"
SEEDS = (42, 2026, 31415)
STAGES = {"C0": "Trước đua", "C1": "Sau bơi", "C2": "Sau đạp xe"}
TIERS = {
    "seen_fit": "Đã gặp trong huấn luyện",
    "calibration_only": "Chỉ gặp trong hiệu chỉnh",
    "new": "Mới hoàn toàn",
    "unverified": "Chưa xác minh",
}
MODELS = ("F2", "F3", "F2+ERA5", "F3+ERA5")
METRICS = ("Lệch (phút)", "MAE (phút)", "Sớm >30 (%)", "Muộn >30 (%)", "Sớm (%)", "Muộn (%)")
KEYS = ["Kỳ đánh giá", "Mốc", "Nhóm địa điểm"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def id_hash(frame):
    return hashlib.sha256(np.sort(frame.resultid.to_numpy(dtype="<i8")).tobytes()).hexdigest()


def load_test():
    inputs = BASE / "inputs"
    sample = pd.read_csv(inputs / "sample_master.csv.gz", usecols=IDS + [ACTUAL])
    roles = pd.read_csv(inputs / "split_roles.csv.gz", usecols=IDS + ["role_I", "role_II"])
    manifest = pd.read_parquet(inputs / "cohort_manifest.parquet").set_index("resultid").sort_index()
    master = sample.merge(roles, on=IDS, validate="one_to_one").set_index("resultid").sort_index()
    require(master.index.is_unique and master.index.equals(manifest.index), "ID nguồn lệch manifest")
    require(master[IDS[1:]].equals(manifest[IDS[1:]]), "Kỳ giải hoặc năm lệch manifest")
    tiers = pd.read_csv(inputs / "location_tiers.csv", keep_default_na=False)
    summary = pd.read_csv(inputs / "location_tier_summary.csv").set_index(["evaluation", "tier"])
    config = json.loads((BASE / "config_run.json").read_text(encoding="utf-8-sig"))
    require(tuple(config["seeds"]) == SEEDS, "Seed của lượt chạy đã thay đổi")
    blocks = {}
    for period in ("I", "II"):
        test_mask = master[f"role_{period}"].eq("test")
        require(test_mask.equals(manifest[f"split_{period}"].eq("test")), f"Vai trò test lệch ở kỳ {period}")
        test = master.loc[test_mask].reset_index()[IDS + [ACTUAL]]
        groups = tiers.loc[tiers.evaluation.eq(period)].set_index("raceid")
        require(groups.index.is_unique, f"Trùng mã kỳ giải trong bảng tầng ở kỳ {period}")
        require(test.groupby("raceid").size().to_dict() == groups.rows.to_dict(),
                f"Số lượt mỗi kỳ giải lệch ở kỳ {period}")
        metadata = groups[["tier", "location_id", "status", "eventyear"]].rename(
            columns={"eventyear": "eventyear_tier"}
        )
        test = test.join(metadata, on="raceid", validate="many_to_one")
        require(test.eventyear.eq(test.eventyear_tier).all(), f"Năm bảng tầng lệch ở kỳ {period}")
        require(test.status.eq("verified").equals(test.tier.ne("unverified")), "Trạng thái xác minh lệch")
        require(test[ACTUAL].gt(0).all() and np.isfinite(test[ACTUAL]).all(), "FinishTime nguồn không hợp lệ")
        verified = test.loc[test.tier.ne("unverified")].reset_index(drop=True)
        for role, frame in (("test", verified), ("test_full", test)):
            lock = config["blocks"][period][role]
            require(len(frame) == lock["rows"] and id_hash(frame) == lock["id_sha256"],
                    f"ID test lệch khóa {period}/{role}")
        for tier in TIERS:
            group = test.loc[test.tier.eq(tier)]
            counts = summary.loc[period, tier]
            require((len(group), group.raceid.nunique()) == (counts.rows, counts.races),
                    f"Số lượng lệch bảng nguồn {period}/{tier}")
        blocks[period] = test, verified
    return blocks, config


def align_test_rows(pred, expected, label):
    require(pred.resultid.notna().all() and pred.resultid.is_unique, f"ID thiếu hoặc trùng: {label}")
    indexed = pred.set_index("resultid")
    ids = pd.Index(expected.resultid)
    require(len(indexed) == len(ids) and ids.isin(indexed.index).all(), f"ID test không khớp: {label}")
    indexed = indexed.reindex(ids)
    for col in [col for col in [ACTUAL] + IDS[1:] + ["location_id"] if col in indexed]:
        require(np.array_equal(indexed[col].to_numpy(), expected[col].to_numpy()), f"{col} lệch: {label}")
    return indexed


def aligned_error(pred, expected, label):
    require(ACTUAL in pred, f"Thiếu FinishTime thực tế: {label}")
    indexed = align_test_rows(pred, expected, label)
    values = indexed[PRED].to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"Dự báo không hữu hạn: {label}")
    return (values - expected[ACTUAL].to_numpy()) / 60


def baseline_errors(period, stage, test, config):
    errors = {}
    for model in MODELS[:2]:
        values = []
        for seed in SEEDS:
            label = f"{period}_{stage}_{model}_{seed}"
            pred = pd.read_parquet(BASE / "predictions" / f"{label}.parquet", filters=[("role", "==", "test")])
            require(pred.model.eq(model).all() and pred.seed.eq(seed).all(), f"Nhãn mô hình/seed lệch: {label}")
            require(pred.fit_id_sha256.eq(config["blocks"][period]["fit"]["id_sha256"]).all(),
                    f"Khóa ID fit lệch: {label}")
            values.append(aligned_error(pred, test, label))
        errors[model] = np.stack(values)
    return errors


def metric_matrix(error):
    return np.column_stack([
        error, np.abs(error), (error < -30) * 100, (error > 30) * 100,
        (error < 0) * 100, (error > 0) * 100,
    ])


def bootstrap(data, values, seed=42):
    columns = pd.RangeIndex(values.shape[1])
    sums = pd.DataFrame(values, columns=columns).assign(n=1).groupby(
        [data.eventyear.to_numpy(), data.raceid.to_numpy()], sort=True
    ).sum()
    rng = np.random.default_rng(seed)
    numer = np.zeros((10_000, len(columns)))
    denom = np.zeros(10_000)
    for _, year in sums.groupby(level=0, sort=True):
        n = len(year)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=len(denom))
        numer += draws @ year[columns].to_numpy()
        denom += draws @ year.n.to_numpy()
    return values.mean(axis=0), numer / denom[:, None]


def estimates(center, draws):
    low, high = np.quantile(draws, (.025, .975), axis=0)
    result = {}
    for name, value, lo, hi in zip(METRICS, center, low, high):
        result[name] = value
        result[f"{name} · KTC dưới"] = lo
        result[f"{name} · KTC trên"] = hi
    return result


def summarize(period, stage, tier, full, test, errors, comparisons):
    n = int(full.tier.eq(tier).sum())
    races = full.loc[full.tier.eq(tier), "raceid"].nunique()
    status = "Có chấm"
    if tier == "unverified":
        status = "Chỉ báo số lượng · chưa xác minh"
    elif races < 20 or n < 200:
        status = "Chỉ báo số lượng · chưa đủ ngưỡng"
    scored = status == "Có chấm"
    info = dict(zip(KEYS, (period, STAGES[stage], TIERS[tier])))
    info.update({"Số kỳ giải": races, "Số lượt test": n, "Số lượt được chấm": n if scored else 0,
                 "Trạng thái": status})
    rows = [dict(info, **{"Phiên bản": model}) for model in errors]
    pairs = [dict(info, **{"Phép so": f"{left} trừ {right}"}) for left, right in comparisons]
    if scored:
        mask = test.tier.eq(tier).to_numpy()
        require(mask.sum() == n, f"Thiếu lượt được chấm ở {period}/{stage}/{tier}")
        values = [metric_matrix(error[:, mask].mean(axis=0)) for error in errors.values()]
        center, draws = bootstrap(test.loc[mask], np.concatenate(values, axis=1))
        centers = dict(zip(errors, np.split(center, len(errors))))
        samples = dict(zip(errors, np.split(draws, len(errors), axis=1)))
        for model, row in zip(errors, rows):
            row.update(estimates(centers[model], samples[model]))
        for (left, right), row in zip(comparisons, pairs):
            row.update(estimates(centers[left] - centers[right], samples[left] - samples[right]))
    return rows, pairs


def save_csv(frame, name):
    target = OUT / name
    tmp = target.with_suffix(".tmp")
    frame.to_csv(tmp, encoding="utf-8-sig", index=False, float_format="%.8f")
    tmp.replace(target)


def location_tables(blocks, config):
    original = pd.read_csv(BASE / "rq2_location_final.csv").set_index(["evaluation", "checkpoint", "tier"])
    rows, pairs, differences = [], [], []
    for period, stage in product(blocks, STAGES):
        full, test = blocks[period]
        errors = baseline_errors(period, stage, test, config)
        for tier in TIERS:
            results, paired = summarize(period, stage, tier, full, test, errors, [("F3", "F2")])
            rows.extend(results)
            pairs.extend(paired)
            source = original.loc[period, stage, tier]
            for output_col, source_col in (("Số kỳ giải", "races"), ("Số lượt test", "rows"),
                                           ("Số lượt được chấm", "scored_rows")):
                require(results[0][output_col] == source[source_col], f"Lệch số lượng bảng RQ2: {period}/{stage}/{tier}")
            if source.status == "scored":
                mask = test.tier.eq(tier).to_numpy()
                for model, error in errors.items():
                    # Reproduce the original aggregation as an independent input check.
                    old_mae = np.abs(error[:, mask]).mean(axis=0).mean()
                    difference = abs(old_mae - source[f"mae_{model.lower()}_minutes"])
                    require(difference < 1e-9, f"Lệch MAE nguồn: {period}/{stage}/{tier}/{model}")
                    differences.append(difference)
    return pd.DataFrame(rows), pd.DataFrame(pairs), max(differences)


def normalize_model(value):
    decomposed = unicodedata.normalize("NFKD", str(value).lower().replace("đ", "d"))
    return re.sub("[^a-z0-9]", "", decomposed)


def read_chat1(path, mapping):
    pred = pd.read_parquet(path)
    aliases = {
        "evaluation": ("evaluation", "period", "ky"),
        "checkpoint": ("checkpoint", "stage", "moc"),
        "model": ("model", "variant", "version", "model_version", "method", "feature_set"),
        ACTUAL: (ACTUAL, "actual_finish_seconds", "actual_seconds", "y_true_seconds", "y_true"),
        PRED: (PRED, "prediction_seconds", "pred_seconds", "y_pred_seconds", "y_pred"),
    }
    rename = {}
    for canonical, candidates in aliases.items():
        present = [col for col in candidates if col in pred]
        if present:
            rename[present[0]] = canonical
    pred = pred.rename(columns=rename)
    if "role" in pred:
        pred = pred.loc[pred.role.astype(str).str.strip().str.lower().eq("test")]
    if "evaluation" in pred:
        pred = pred.loc[pred.evaluation.astype(str).str.strip().str.upper().isin(["II", "2"])]
    elif "split" in pred:
        pred = pred.loc[pred.split.astype(str).str.strip().str.upper().isin(["II", "2", "TEST"])]
    required = {"resultid", ACTUAL, PRED, "checkpoint", "model", "seed"}
    require(required.issubset(pred.columns), f"Thiếu cột Chat 1: {sorted(required - set(pred.columns))}")
    auto = {
        "f2": "F2", "base": "F2", "baseline": "F2", "f3": "F3", "f2location": "F3",
        "f2diadiem": "F3", "f2locationid": "F3", "f2era5": "F2+ERA5", "f3era5": "F3+ERA5",
        "f2locationera5": "F3+ERA5", "f2era5location": "F3+ERA5", "f2diadiemera5": "F3+ERA5",
        "f2locationidera5": "F3+ERA5", "f2era5locationid": "F3+ERA5",
    }
    raw = pred.model.astype(str)
    labels = {value: mapping.get(value, auto.get(normalize_model(value))) for value in raw.dropna().unique()}
    unknown = sorted(value for value, canonical in labels.items() if canonical is None)
    require(not unknown and raw.notna().all(), f"Nhãn Chat 1 thiếu hoặc chưa nhận diện: {unknown}. Dùng --model-map.")
    require(len(labels) == len(MODELS) and set(labels.values()) == set(MODELS),
            "Cần đúng bốn nhãn mô hình Chat 1 và ánh xạ một-một")
    return pred.assign(
        model=raw.map(labels),
        checkpoint=pred.checkpoint.astype(str).str.strip().str.upper(),
        seed=pd.to_numeric(pred.seed, errors="raise"),
    ), labels


def chat1_tables(path, mapping, expected):
    require((len(expected), expected.raceid.nunique()) == (92966, 85), "Mẫu khóa kỳ II không đủ 85 kỳ")
    matched = pd.read_csv(BUNDLE / "02_CatBoost_diem_ERA5_ca_ngay" / "matched_editions.csv")
    matched = matched.loc[matched.role.eq("test") & matched.selection.eq("included")]
    require(matched.raceid.is_unique and expected.groupby("raceid").size().to_dict() ==
            matched.set_index("raceid").matched_rows.to_dict(), "Danh sách 85 kỳ lệch bảng ERA5 đã ghép")
    pred, used_mapping = read_chat1(path, mapping)
    if "location_group" in pred:
        require(pred.location_group.eq("new").all(), "Chat 1 có dự báo ngoài nhóm địa điểm mới")
    sample_path = path.with_name("sample_ids.parquet")
    if sample_path.is_file():
        sample = pd.read_parquet(sample_path, filters=[("role", "==", "test")])
        align_test_rows(sample, expected, "Danh sách ID test Chat 1")
    mae_path, ci_path = (path.with_name(name) for name in ("mae.csv", "paired_ci.csv"))
    original_mae = pd.read_csv(mae_path).set_index(["checkpoint", "model"]) if mae_path.is_file() else None
    original_ci = pd.read_csv(ci_path) if ci_path.is_file() else None
    groups = pred.groupby(["checkpoint", "model", "seed"], dropna=False, sort=False)
    require(set(groups.indices) == set(product(STAGES, MODELS, SEEDS)),
            "Chat 1 cần đủ 3 mốc × 4 phiên bản × 3 seed")
    comparisons = [("F3", "F2"), ("F3+ERA5", "F2+ERA5"), ("F2+ERA5", "F2"), ("F3+ERA5", "F3"),
                   ("F3+ERA5", "F2")]
    rows, pairs = [], []
    for stage in STAGES:
        errors = {}
        for model in MODELS:
            errors[model] = np.stack([
                aligned_error(groups.get_group((stage, model, seed)), expected, f"Chat 1/{stage}/{model}/{seed}")
                for seed in SEEDS
            ])
        if original_mae is not None or original_ci is not None:
            old_errors = {model: np.abs(errors[canonical]).mean(axis=0)
                          for model, canonical in used_mapping.items()}
            if original_mae is not None:
                for model, error in old_errors.items():
                    np.testing.assert_allclose(error.mean(), original_mae.loc[(stage, model), "mae_minutes"],
                                               rtol=0, atol=1e-9)
            if original_ci is not None:
                source = original_ci.loc[original_ci.checkpoint.eq(stage)]
                paired_errors = np.column_stack([old_errors[row.augmented] - old_errors[row.baseline]
                                                for row in source.itertuples()])
                center, draws = bootstrap(expected, paired_errors)
                np.testing.assert_allclose(np.vstack([center, np.quantile(draws, (.025, .975), axis=0)]),
                                           source[["delta_mae_minutes", "lo95", "hi95"]].to_numpy().T,
                                           rtol=0, atol=1e-9)
        results, paired = summarize("II", stage, "new", expected, expected, errors, comparisons)
        rows.extend(results)
        pairs.extend(paired)
    return pd.DataFrame(rows), pd.DataFrame(pairs), used_mapping


def number(value, signed=False):
    return format(value, "+.2f" if signed else ".2f").replace(".", ",").replace("-", "−")


def integer(value):
    return format(value, ",d").replace(",", ".")


def cell(row, metric, signed=False):
    return (f"{number(row[metric], signed)} [{number(row[f'{metric} · KTC dưới'], signed)}"
            f" đến {number(row[f'{metric} · KTC trên'], signed)}]")


def table(frame, columns, metrics, paired=False):
    lines = [
        "| " + " | ".join(columns + metrics) + " |",
        "| " + " | ".join(["---"] * len(columns) + ["---:"] * len(metrics)) + " |",
    ]
    for row in frame.to_dict("records"):
        labels = [integer(row[c]) if c.startswith("Số ") else row[c] for c in columns]
        values = [
            cell(row, metric, paired or metric == METRICS[0]) if row["Trạng thái"] == "Có chấm" else "—"
            for metric in metrics
        ]
        lines.append("| " + " | ".join(labels + values) + " |")
    return "\n".join(lines)


def write_report(location, deltas, mae_difference, chat_note):
    scored = location.loc[location["Trạng thái"].eq("Có chấm")]
    counts = location[KEYS[:1] + KEYS[2:] + ["Số kỳ giải", "Số lượt test", "Trạng thái"]].drop_duplicates()
    report = f"""# RQ2 bổ sung — Mô hình dự báo về đích sớm hay muộn?

## Kết luận về địa điểm

- **Dự báo sớm tập trung rõ nhất ở nhóm địa điểm đã gặp trong huấn luyện, kỳ II.** Trước đua, F2 lệch **−9,13 phút** và F3 lệch **−10,33 phút**. Khoảng 32,62–33,57% lượt được dự báo sớm hơn thực tế trên 30 phút, so với 23,32–23,88% muộn hơn trên 30 phút. Xu hướng sớm giảm còn khoảng 5 phút sau bơi và 1,6–1,8 phút sau đạp xe. KTC của sai lệch trung bình đều nằm dưới 0 ở cả ba mốc.
- **Dự báo muộn tập trung ở nhóm chỉ gặp trong hiệu chỉnh, kỳ I.** Sau bơi, F2 lệch **+5,64 phút** và F3 **+6,70 phút**. Tỷ lệ muộn trên 30 phút lần lượt là 24,10% và 25,80%, so với 14,43% và 13,88% sớm trên 30 phút. Sau đạp xe, F2 lệch **+7,41 phút** với KTC hoàn toàn trên 0. F3 lệch **+7,19 phút**, với KTC còn chứa 0. Kỳ I ở nhóm đã gặp trong huấn luyện, KTC của sai lệch trung bình chứa 0 ở cả ba mốc.
- **Thêm mã địa điểm làm dự báo sớm hơn rõ nhất ở nhóm địa điểm mới kỳ II sau đạp xe.** Trên 85 kỳ và 92.966 lượt, sai lệch trung bình từ **+0,06 phút** (F2) chuyển thành **−3,02 phút** (F3). Chênh lệch ghép cặp là **−3,08 phút** (KTC 95% [−3,98 đến −2,15]). Tỷ lệ sớm trên 30 phút tăng từ 7,92% lên 9,48% và tỷ lệ muộn trên 30 phút giảm từ 5,54% xuống 3,86%. Tỷ lệ dự báo sớm ở mọi mức tăng từ 46,50% lên 53,19%. Ở 11 tổ hợp còn lại được chấm, KTC ghép cặp của chênh lệch sai lệch trung bình đều chứa 0.

Sai lệch trung bình đo hướng và độ lớn tính theo phút. Tỷ lệ sớm hoặc muộn đo tần suất theo lượt. Chẳng hạn, sau đạp xe ở nhóm đã gặp kỳ II, hơn một nửa số lượt được dự báo muộn, đồng thời sai lệch trung bình âm và tỷ lệ sớm trên 30 phút cao hơn tỷ lệ muộn trên 30 phút.

## Phạm vi và đối chiếu

Đã đối chiếu 36 tệp dự báo theo từng kỳ đánh giá, mốc, phiên bản và seed. Kỳ I có 125.912 lượt test tại 127 kỳ giải, tất cả đều có dự báo. Kỳ II có 329.366 lượt test tại 258 kỳ giải, trong đó 323.319 lượt tại 257 kỳ giải có dự báo. Đã khớp tập ID test với manifest và khóa SHA-256, đồng thời khớp mã kỳ giải, năm, mã địa điểm và FinishTime thực tế theo từng ID. Nhóm chưa xác minh kỳ II gồm 6.047 lượt tại Lahti 2023, được giữ trong số đếm nguồn.

Nguồn trong gói bàn giao `01_CatBoost_diem_ma_dia_diem` gồm `predictions/`, `config_run.json`, `inputs/cohort_manifest.parquet`, `inputs/sample_master.csv.gz`, `inputs/split_roles.csv.gz`, `inputs/location_tiers.csv`, `inputs/location_tier_summary.csv` và `rq2_location_final.csv`. Tái tính MAE theo công thức gốc để kiểm tra đầu vào cho chênh lệch tuyệt đối lớn nhất {mae_difference:.2g} phút so với bảng RQ2 nguồn.

## Cách tính

- Sai số từng seed bằng (dự báo − FinishTime thực tế) / 60, tính bằng phút. Lấy trung bình ba seed 42, 2026 và 31415 theo từng lượt. Giá trị âm nghĩa là dự báo sớm và dương nghĩa là dự báo muộn.
- Sai lệch trung bình lấy trung bình các lượt. MAE lấy trung bình trị tuyệt đối **sau khi** đã lấy trung bình sai số ba seed trên mỗi lượt. RQ2 gốc lấy trị tuyệt đối trước khi gộp seed, nên hai bảng MAE có thể khác nhau.
- Sớm trên 30 phút dùng sai số < −30 và muộn trên 30 phút dùng sai số > +30. Hai tỷ lệ lấy tất cả lượt được chấm làm mẫu số. CSV cũng có tỷ lệ sớm và muộn ở mọi mức theo dấu của sai số.
- KTC 95% dùng bách phân vị 2,5% và 97,5% của 10.000 mẫu bootstrap theo cụm kỳ giải (`raceid`), phân tầng theo năm, seed 42. Mỗi lần lấy lại cả cụm và tính theo trọng số số lượt. Các phiên bản trong phép so ghép cặp dùng chung mẫu bootstrap. KTC là theo từng chỉ số và từng tổ hợp.
- Quy tắc RQ2 yêu cầu ít nhất 20 kỳ giải và 200 lượt trong nhóm đã xác minh để báo chỉ số. Các hàng chỉ báo số lượng áp dụng cho cả ba mốc.

## Số kỳ và số lượt theo bảng nguồn

{table(counts, counts.columns.tolist(), [])}

## Sai lệch, MAE và tỷ lệ quá 30 phút

Mỗi ô ghi ước lượng và KTC 95%. Các tỷ lệ tính theo phần trăm số lượt.

{table(scored, KEYS + ["Phiên bản", "Số kỳ giải", "Số lượt test"], list(METRICS[:4]))}

## Thay đổi khi thêm mã địa điểm

Chênh lệch dưới đây tính bằng F3 trừ F2. Chênh lệch tỷ lệ dùng điểm phần trăm. Hai bảng CSV lưu đủ chỉ số và KTC, kể cả tỷ lệ theo dấu ở mọi mức.

{table(deltas.loc[deltas["Trạng thái"].eq("Có chấm")], KEYS, list(METRICS[:4]), paired=True)}

## Đối chiếu với Chat 1

{chat_note}
"""
    (OUT / "bao_cao_RQ2_sai_lech.md").write_text(report, encoding="utf-8")


def chat1_note(rows, pairs, mapping):
    labels = ", ".join(f"`{raw}` → {model}" for raw, model in sorted(mapping.items()))
    effects = pairs.set_index(["Mốc", "Phép so"])
    metric = METRICS[0]
    era5 = [cell(effects.loc[stage, "F2+ERA5 trừ F2"], metric, True) for stage in STAGES.values()]
    era5_after_location = cell(effects.loc["Sau bơi", "F3+ERA5 trừ F3"], metric, True)
    location_c2 = cell(effects.loc["Sau đạp xe", "F3 trừ F2"], metric, True)
    location_after_era5_c2 = cell(effects.loc["Sau đạp xe", "F3+ERA5 trừ F2+ERA5"], metric, True)
    c1_location = rows.set_index(["Mốc", "Phiên bản"]).loc["Sau bơi"]
    early_f3, early_era5 = (number(c1_location.loc[model, METRICS[2]]) for model in ("F3", "F3+ERA5"))
    late_f3, late_era5 = (number(c1_location.loc[model, METRICS[3]]) for model in ("F3", "F3+ERA5"))
    return f"""Đã đối chiếu đúng cùng 85 kỳ giải địa điểm mới kỳ II và 92.966 ID test mỗi mốc, phiên bản và seed. Nhãn trong tệp được ánh xạ như sau. {labels}. Phạm vi là toàn bộ 85 kỳ ghép, dùng chung quy tắc chấm ở trên.

Phép so này dùng dự báo từ lượt fit chung của Chat 1 với 640 kỳ giải và 689.346 lượt. Đây là phân tích hồi cứu dùng ERA5 của cả ngày thi. Các chỉ số được tính chung trên 85 kỳ. MAE trong hai bảng dưới đo sai số của dự báo đã gộp seed theo yêu cầu của phân tích này. Bảng MAE của Chat 1 dùng công thức RQ2 gốc.

### ERA5 thay đổi hướng sai lệch ở đâu?

- **Khi chưa có mã địa điểm**, ERA5 dịch dự báo về phía sớm ở cả ba mốc. Chênh lệch sai lệch có dấu lần lượt là **{era5[0]}**, **{era5[1]}** và **{era5[2]} phút** theo thứ tự trước đua, sau bơi và sau đạp xe.
- **Khi đã có mã địa điểm**, tác động rõ nhất ở mốc sau bơi. ERA5 dịch dự báo về phía sớm **{era5_after_location} phút**. Tỷ lệ sớm trên 30 phút tăng từ **{early_f3}% lên {early_era5}%**, tỷ lệ muộn trên 30 phút giảm từ **{late_f3}% xuống {late_era5}%**. KTC của chênh lệch sai lệch có dấu trước đua và sau đạp xe đều chứa 0.
- **Thêm mã địa điểm khi chưa có ERA5** làm dự báo sớm hơn sau đạp xe **{location_c2} phút**, cùng chiều với kết quả địa điểm ở trên. Khi đã có ERA5, chênh lệch ở mốc này là **{location_after_era5_c2} phút** và KTC chứa 0. KTC của tác động lên sai lệch có dấu trước đua và sau bơi cũng chứa 0, ở cả hai phép so thêm địa điểm.

### Sai lệch của bốn phiên bản

{table(rows, ["Mốc", "Phiên bản", "Số kỳ giải", "Số lượt test"], list(METRICS[:4]))}

### Tác động của địa điểm và ERA5 trên cùng mẫu

Các ô là chênh lệch ghép cặp và KTC 95%. Chênh lệch tỷ lệ tính bằng điểm phần trăm.

{table(pairs, ["Mốc", "Phép so"], list(METRICS[:4]), paired=True)}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat1", type=Path, default=CHAT1, help="Đường dẫn dự báo parquet của Chat 1.")
    parser.add_argument("--model-map", type=Path, help="JSON ánh xạ bốn nhãn mô hình sang F2, F3, F2+ERA5, F3+ERA5.")
    args = parser.parse_args()
    blocks, config = load_test()
    location, deltas, mae_difference = location_tables(blocks, config)
    save_csv(location, "bang_sai_lech_dia_diem.csv")
    save_csv(deltas, "bang_chenh_lech_dia_diem.csv")

    chat_available = args.chat1.is_file()
    if chat_available:
        mapping = json.loads(args.model_map.read_text(encoding="utf-8-sig")) if args.model_map else {}
        expected = blocks["II"][1].loc[lambda d: d.tier.eq("new")]
        rows, pairs, used_mapping = chat1_tables(args.chat1, mapping, expected)
        save_csv(rows, "bang_sai_lech_85_ky_chat1.csv")
        save_csv(pairs, "bang_chenh_lech_85_ky_chat1.csv")
        note = chat1_note(rows, pairs, used_mapping)
    else:
        note = f"""**Đang chờ tệp dự báo Chat 1** tại `{args.chat1}`. Hiện chưa có kết quả sai lệch có dấu trên cùng mẫu cho bốn phiên bản, nên chưa xác định ERA5 làm xu hướng sớm hoặc muộn thay đổi ra sao. Bảng MAE ERA5 trong gói bàn giao chỉ có độ lớn sai số và không xác định được hướng sai lệch.

Để cập nhật khi tệp xuất hiện, chạy `python RQ2_Phan_tich_sai_lech/phan_tich.py` từ thư mục dự án. Mã đọc dự báo đã lưu và kiểm tra đủ 36 tổ hợp mốc × phiên bản × seed trên đúng 92.966 ID test ở 85 kỳ, rồi xuất hai bảng CSV cho Chat 1 và cập nhật mục này. Dữ liệu dự kiến ở dạng dài, mỗi dòng có `resultid`, mốc (`C0/C1/C2`), phiên bản, seed, thời gian dự báo và thực tế tính bằng giây. Mã kiểm thêm mã kỳ giải, năm và mã địa điểm khi các cột này có trong tệp. Nếu nhãn phiên bản khác, dùng `--model-map` với JSON ánh xạ từng nhãn sang `F2`, `F3`, `F2+ERA5`, `F3+ERA5`. Phần ERA5 dùng chung toàn bộ 85 kỳ."""
    write_report(location, deltas, mae_difference, note)
    print(f"RQ2: 36 baseline files verified. Chat 1: {'scored' if chat_available else 'pending'}.")


if __name__ == "__main__":
    main()
