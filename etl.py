from datetime import date
import pandas as pd
import numpy as np

from database import (
    SessionLocal, User, PatientProfile, DataSource,
    DailyMetric, SelfReport, hash_password, log_event
)


def _to_int(val):
    return None if pd.isna(val) else int(round(float(val)))


def _to_float(val):
    return None if pd.isna(val) else round(float(val), 2)


def validate_row(wear_min, steps, sleep_min, resting_hr) -> str:
    # если часы носили меньше 10 часов — день неполный; заодно отсекаем явные выбросы датчика
    if wear_min is not None and wear_min < 600:
        return "low_wear"
    if steps is not None and (steps < 0 or steps > 50000):
        return "outlier"
    if sleep_min is not None and (sleep_min < 60 or sleep_min > 960):
        return "outlier"
    if resting_hr is not None and (resting_hr < 40 or resting_hr > 130):
        return "outlier"
    return "valid"


def _get_or_create_patient(session, external_code: str, doctor_id: int, group_name: str = "Участник"):
    profile = session.query(PatientProfile).filter_by(external_code=external_code).first()
    if profile:
        return profile

    login = f"patient_{external_code.lower()}"
    user = session.query(User).filter_by(login=login).first()
    if not user:
        user = User(
            login=login,
            password_hash=hash_password("patient123"),
            role="patient",
            full_name=f"Пациент {external_code}",
        )
        session.add(user)
        session.flush()

    profile = PatientProfile(
        user_id=user.user_id,
        doctor_id=doctor_id,
        external_code=external_code,
        participant_group=group_name,
        consent_given=True,
        consent_date=date.today(),
    )
    session.add(profile)
    session.flush()
    return profile


def import_zenodo_activity(csv_path_or_buffer, actor_user_id: int = None) -> dict:
    # загрузка основного набора Zenodo 8018238 (суточные показатели Fitbit)
    df = pd.read_csv(csv_path_or_buffer)
    required = {"user_id", "date"}
    if not required.issubset(df.columns):
        raise ValueError(f"В файле нет обязательных столбцов: {required - set(df.columns)}")

    df["date"] = pd.to_datetime(df["date"]).dt.date
    session = SessionLocal()

    stats = {
        "total": len(df),
        "valid": 0,
        "low_wear": 0,
        "outlier": 0,
        "mvpa_zeros_filled": 0,
        "skipped_no_consent": 0,
        "users": 0,
    }
    try:
        doctor = session.query(User).filter_by(role="doctor").first()
        source = session.query(DataSource).filter_by(source_name="Fitbit (Zenodo 8018238)").first()
        if not source:
            source = DataSource(
                source_name="Fitbit (Zenodo 8018238)",
                device_category="consumer",
                description="Основной открытый набор данных (Fitbit)",
            )
            session.add(source)
            session.flush()

        profiles_cache = {}
        for code in df["user_id"].dropna().unique():
            code_str = str(code)
            profiles_cache[code_str] = _get_or_create_patient(session, code_str, doctor.user_id)
        stats["users"] = len(profiles_cache)

        # кэшируем существующие записи, чтобы при повторной загрузке не было дубликатов
        existing_map = {
            (m.patient_id, m.source_id, m.record_date): m
            for m in session.query(DailyMetric).filter_by(source_id=source.source_id).all()
        }

        for row in df.to_dict(orient="records"):
            pat = profiles_cache[str(row["user_id"])]
            # если пациент отозвал согласие на обработку данных, новые записи не загружаем
            if not pat.consent_given:
                stats["skipped_no_consent"] += 1
                continue

            rec_date = row["date"]
            wear_min = _to_int(row.get("active_fitbit__sum"))
            steps = _to_int(row.get("steps__sum"))
            mvpa = _to_int(row.get("steps__mvpa__sum"))
            light_act = _to_int(row.get("steps__light_activity__sum"))
            sedentary = _to_int(row.get("steps__sedentary__sum"))
            resting_hr = _to_float(row.get("heart_rate__resting_heart_rate"))
            total_sleep = _to_int(row.get("sleep__total_asleep_minutes"))

            q_flag = validate_row(wear_min, steps, total_sleep, resting_hr)
            stats[q_flag] += 1

            # в исходном файле Zenodo вместо 0 минут активности стоят пропуски — заменяем на 0 для корректных дней
            if q_flag == "valid" and steps is not None:
                if mvpa is None:
                    mvpa = 0
                    stats["mvpa_zeros_filled"] += 1
                if light_act is None:
                    light_act = 0

            key = (pat.patient_id, source.source_id, rec_date)
            metric = existing_map.get(key)
            if not metric:
                metric = DailyMetric(patient_id=pat.patient_id, source_id=source.source_id, record_date=rec_date)
                session.add(metric)
                existing_map[key] = metric

            metric.wear_minutes = wear_min
            metric.hr_valid_minutes = _to_int(row.get("heart_rate__count"))
            metric.steps_sum = steps
            metric.mvpa_minutes = mvpa
            metric.light_activity_minutes = light_act
            metric.sedentary_minutes = sedentary
            metric.resting_hr = resting_hr
            metric.mean_hr = _to_float(row.get("heart_rate__mean"))
            metric.min_hr = _to_float(row.get("heart_rate__min"))
            metric.max_hr = _to_float(row.get("heart_rate__max"))
            metric.asleep_mean_hr = _to_float(row.get("heart_rate__asleep__mean"))
            metric.awake_mean_hr = _to_float(row.get("heart_rate__awake__mean"))
            metric.total_asleep_minutes = total_sleep
            metric.main_asleep_minutes = _to_int(row.get("sleep__main_asleep_minutes"))
            metric.main_in_bed_minutes = _to_int(row.get("sleep__main_in_bed_minutes"))
            metric.sleep_efficiency = _to_float(row.get("sleep__main_efficiency"))
            metric.sleep_start_minute = _to_int(row.get("sleep__main_start_minute"))
            metric.quality_flag = q_flag

        session.commit()
        log_event(
            session, actor_user_id, "IMPORT_CSV",
            f"Zenodo 8018238: загружено {stats['total']} строк (valid={stats['valid']}, "
            f"low_wear={stats['low_wear']}, outlier={stats['outlier']}, skipped={stats['skipped_no_consent']})"
        )
        return stats
    finally:
        session.close()


def import_zenodo_surveys(csv_path_or_buffer, actor_user_id: int = None) -> dict:
    # загрузка ежедневных анкет самооценки только для пациентов с действующим согласием
    df = pd.read_csv(csv_path_or_buffer)
    dt_col = "survey_start_datetime" if "survey_start_datetime" in df.columns else "one_click_submitted_datetime"
    df["report_date"] = pd.to_datetime(df[dt_col], errors="coerce").dt.date
    df = df.dropna(subset=["user_id", "report_date"])

    session = SessionLocal()
    loaded = 0
    try:
        profiles = {
            p.external_code: p.patient_id
            for p in session.query(PatientProfile).filter_by(consent_given=True).all()
        }
        existing = {(r.patient_id, r.report_date): r for r in session.query(SelfReport).all()}

        act_col = next((c for c in df.columns if "usual_activities" in c.lower()), None)
        fat_col = next((c for c in df.columns if "fatigue" in c.lower()), None)
        rating_map = {"good": 3, "average": 5, "bad": 8}

        for row in df.to_dict(orient="records"):
            pat_id = profiles.get(str(row["user_id"]))
            if not pat_id:
                continue
            r_date = row["report_date"]
            rating = str(row.get("day_rating")).strip().lower() if pd.notna(row.get("day_rating")) else None

            key = (pat_id, r_date)
            rep = existing.get(key)
            if not rep:
                rep = SelfReport(patient_id=pat_id, report_date=r_date)
                session.add(rep)
                existing[key] = rep

            rep.day_rating = rating
            if act_col and pd.notna(row.get(act_col)):
                rep.activity_difficulty = str(row.get(act_col))
            if fat_col and pd.notna(row.get(fat_col)):
                try:
                    rep.fatigue_score = int(float(row.get(fat_col)))
                except (ValueError, TypeError):
                    rep.fatigue_score = rating_map.get(rating)
            else:
                rep.fatigue_score = rating_map.get(rating)
            loaded += 1

        session.commit()
        log_event(session, actor_user_id, "IMPORT_SURVEYS", f"Загружено самооценок: {loaded}")
        return {"loaded_surveys": loaded}
    finally:
        session.close()


def import_garmin_xlsx(xlsx_path_or_buffer, actor_user_id: int = None) -> dict:
    # адаптер под Excel-файл Garmin Vivosmart 5: читаем листы Sleep и Activities и переводим секунды в минуты
    df_sleep = pd.read_excel(xlsx_path_or_buffer, sheet_name="Sleep")
    df_act = pd.read_excel(xlsx_path_or_buffer, sheet_name="Activities")
    df_spo2 = pd.read_excel(xlsx_path_or_buffer, sheet_name="Spo2")

    all_raw_users = (
        set(df_sleep["username"].dropna().astype(str))
        | set(df_act["username"].dropna().astype(str))
        | set(df_spo2["username"].dropna().astype(str))
    )

    # вечерний отход ко сну (например, 22:40) сдвигаем на дату следующего утра (+4 ч)
    df_sleep["ts"] = pd.to_datetime(df_sleep["timestamp"], errors="coerce")
    df_sleep = df_sleep.dropna(subset=["username", "ts"]).copy()
    df_sleep["record_date"] = (df_sleep["ts"] + pd.Timedelta(hours=4)).dt.date
    df_sleep["sleep_start_minute"] = df_sleep["ts"].dt.hour * 60 + df_sleep["ts"].dt.minute

    stage_sum = (
        df_sleep["deep_sleep_duration_sec"].fillna(0)
        + df_sleep["light_sleep_duration_sec"].fillna(0)
        + df_sleep["rem_sleep_duration_sec"].fillna(0)
    )
    df_sleep["asleep_sec"] = np.where(stage_sum > 0, stage_sum, df_sleep["total_duration_sec"])
    df_sleep["in_bed_sec"] = df_sleep["asleep_sec"] + df_sleep["awake_duration_sec"].fillna(0)

    sleep_daily = (
        df_sleep.sort_values("asleep_sec", ascending=False)
        .groupby(["username", "record_date"], as_index=False)
        .agg(
            total_asleep_sec=("asleep_sec", "sum"),
            main_asleep_sec=("asleep_sec", "first"),
            main_in_bed_sec=("in_bed_sec", "first"),
            sleep_start_minute=("sleep_start_minute", "first"),
        )
    )
    sleep_daily["total_asleep_minutes"] = (sleep_daily["total_asleep_sec"] / 60.0).round()
    sleep_daily["main_asleep_minutes"] = (sleep_daily["main_asleep_sec"] / 60.0).round()
    sleep_daily["main_in_bed_minutes"] = (sleep_daily["main_in_bed_sec"] / 60.0).round()
    sleep_daily["sleep_efficiency"] = (
        (sleep_daily["main_asleep_sec"] / sleep_daily["main_in_bed_sec"].replace(0, np.nan)) * 100.0
    ).clip(0, 100).round(1)

    df_act["ts"] = pd.to_datetime(df_act["timestamp"], errors="coerce")
    df_act = df_act.dropna(subset=["username", "ts"]).copy()
    df_act["record_date"] = df_act["ts"].dt.date

    act_daily = (
        df_act.groupby(["username", "record_date"], as_index=False)
        .agg(
            steps_sum=("steps", lambda s: s.sum(min_count=1)),
            mvpa_sec=("duration_sec", lambda s: s.sum(min_count=1)),
            mean_hr=("avg_heart_rate_min", "mean"),
            max_hr=("max_heart_rate_min", "max"),
        )
    )
    act_daily["mvpa_minutes"] = (act_daily["mvpa_sec"] / 60.0).round()

    merged = pd.merge(sleep_daily, act_daily, on=["username", "record_date"], how="outer")
    merged["username"] = merged["username"].astype(str)

    # сокращаем длинные SHA-256 логины до удобного вида GAR_fb79f8
    def make_code(raw_u: str) -> str:
        clean = raw_u.strip()
        return f"GAR_{clean}" if len(clean) <= 10 else f"GAR_{clean[:6]}"

    session = SessionLocal()
    stats = {
        "raw_users_total": len(all_raw_users),
        "sleep_rows_raw": len(df_sleep),
        "activity_rows_raw": len(df_act),
        "spo2_rows_raw": len(df_spo2),
        "daily_merged": len(merged),
        "users_loaded": 0,
        "valid": 0,
        "low_wear": 0,
        "outlier": 0,
        "skipped_no_consent": 0,
        "date_min": str(merged["record_date"].min()),
        "date_max": str(merged["record_date"].max()),
    }

    try:
        doctor = session.query(User).filter_by(role="doctor").first()
        src_name = "Garmin Vivosmart 5 (Zenodo 17967723)"
        source = session.query(DataSource).filter_by(source_name=src_name).first()
        if not source:
            source = DataSource(
                source_name=src_name,
                device_category="consumer",
                description="Дополнительный открытый набор Garmin Vivosmart 5 (2024–2025 гг.)",
            )
            session.add(source)
            session.flush()

        profiles_cache = {}
        for raw_u in merged["username"].unique():
            profiles_cache[raw_u] = _get_or_create_patient(session, make_code(raw_u), doctor.user_id, group_name="Garmin (тест)")
        stats["users_loaded"] = len(profiles_cache)

        existing_map = {
            (m.patient_id, m.source_id, m.record_date): m
            for m in session.query(DailyMetric).filter_by(source_id=source.source_id).all()
        }

        for row in merged.to_dict(orient="records"):
            pat = profiles_cache[row["username"]]
            if not pat.consent_given:
                stats["skipped_no_consent"] += 1
                continue

            rec_date = row["record_date"]
            steps = _to_int(row.get("steps_sum"))
            mvpa = _to_int(row.get("mvpa_minutes"))
            total_sleep = _to_int(row.get("total_asleep_minutes"))
            main_sleep = _to_int(row.get("main_asleep_minutes"))
            in_bed = _to_int(row.get("main_in_bed_minutes"))
            eff = _to_float(row.get("sleep_efficiency"))
            start_min = _to_int(row.get("sleep_start_minute"))
            mean_hr = _to_float(row.get("mean_hr"))
            max_hr = _to_float(row.get("max_hr"))

            q_flag = validate_row(None, steps, total_sleep, None)
            stats[q_flag] += 1

            key = (pat.patient_id, source.source_id, rec_date)
            metric = existing_map.get(key)
            if not metric:
                metric = DailyMetric(patient_id=pat.patient_id, source_id=source.source_id, record_date=rec_date)
                session.add(metric)
                existing_map[key] = metric

            metric.steps_sum = steps
            metric.mvpa_minutes = mvpa
            metric.mean_hr = mean_hr
            metric.max_hr = max_hr
            metric.total_asleep_minutes = total_sleep
            metric.main_asleep_minutes = main_sleep
            metric.main_in_bed_minutes = in_bed
            metric.sleep_efficiency = eff
            metric.sleep_start_minute = start_min
            metric.quality_flag = q_flag

        session.commit()
        log_event(
            session, actor_user_id, "IMPORT_EXTERNAL_CSV",
            f"{src_name}: загружено {stats['daily_merged']} записей, участников: {stats['users_loaded']} "
            f"(valid={stats['valid']}, outlier={stats['outlier']}, skipped={stats['skipped_no_consent']})"
        )
        return stats
    finally:
        session.close()


def import_generic_wearable_csv(csv_path_or_buffer, source_name: str = "Внешний набор (CSV)", actor_user_id: int = None) -> dict:
    # универсальный загрузчик для сторонних CSV с автопоиском названий колонок
    df = pd.read_csv(csv_path_or_buffer)
    cols_lower = {c.lower(): c for c in df.columns}

    def find_col(candidates):
        for cand in candidates:
            for low, orig in cols_lower.items():
                if cand in low:
                    return orig
        return None

    c_user = find_col(["user_id", "participant", "subject", "id"])
    c_date = find_col(["date", "day", "timestamp"])
    c_steps = find_col(["steps", "step_count"])
    c_sleep = find_col(["sleep_min", "asleep", "sleep_duration", "sleep"])
    c_rhr = find_col(["resting_hr", "resting_heart", "rhr"])
    c_mvpa = find_col(["mvpa", "active_min", "moderate"])

    if not c_date:
        raise ValueError("В загружаемом CSV не найден столбец с датой.")

    df["_date"] = pd.to_datetime(df[c_date], errors="coerce").dt.date
    df = df.dropna(subset=["_date"])

    session = SessionLocal()
    stats = {"loaded": 0, "valid": 0, "low_wear": 0, "outlier": 0, "skipped_no_consent": 0}
    try:
        doctor = session.query(User).filter_by(role="doctor").first()
        source = session.query(DataSource).filter_by(source_name=source_name).first()
        if not source:
            source = DataSource(source_name=source_name, device_category="consumer", description="Дополнительный открытый набор данных")
            session.add(source)
            session.flush()

        for row in df.to_dict(orient="records"):
            u_code = f"EXT_{row[c_user]}" if c_user and pd.notna(row.get(c_user)) else "EXT_01"
            pat = _get_or_create_patient(session, u_code, doctor.user_id, group_name="Внешний тест")
            if not pat.consent_given:
                stats["skipped_no_consent"] += 1
                continue

            steps = _to_int(row.get(c_steps)) if c_steps else None
            sleep_m = _to_int(row.get(c_sleep)) if c_sleep else None
            rhr = _to_float(row.get(c_rhr)) if c_rhr else None
            mvpa = _to_int(row.get(c_mvpa)) if c_mvpa else None

            q_flag = validate_row(None, steps, sleep_m, rhr)
            stats[q_flag] += 1

            metric = session.query(DailyMetric).filter_by(
                patient_id=pat.patient_id, source_id=source.source_id, record_date=row["_date"]
            ).first()
            if not metric:
                metric = DailyMetric(patient_id=pat.patient_id, source_id=source.source_id, record_date=row["_date"])
                session.add(metric)
            metric.steps_sum = steps
            metric.total_asleep_minutes = sleep_m
            metric.resting_hr = rhr
            metric.mvpa_minutes = mvpa
            metric.quality_flag = q_flag
            stats["loaded"] += 1

        session.commit()
        log_event(session, actor_user_id, "IMPORT_EXTERNAL_CSV", f"{source_name}: загружено {stats['loaded']} строк")
        return stats
    finally:
        session.close()


if __name__ == "__main__":
    print("Загрузка основного набора Zenodo 8018238...")
    print("Итоги показателей:", import_zenodo_activity("data/day_activity_features.csv"))
    print("Итоги самооценок:", import_zenodo_surveys("data/daily_surveys_one_click_responses.csv"))