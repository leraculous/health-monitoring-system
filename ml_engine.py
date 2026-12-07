from datetime import timedelta
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database import SessionLocal, DailyMetric, DataSource, AnalysisResult
from recommendations import generate_recommendations_for_patient


def center_sleep_start_minute(minute_val):
    # переводим время отхода ко сну в смещение от полуночи (например, 23:30 -> -30 мин, 00:20 -> +20 мин)
    if pd.isna(minute_val):
        return np.nan
    m = float(minute_val)
    return m - 1440.0 if m > 720.0 else m


def _is_meaningful_deviation(metric_key: str, val: float, base: float, z_val: float, dev_pct: float) -> bool:
    # считаем отклонение заметным только если оно значимо и статистически (|z| > 2), и практически
    if pd.isna(val) or pd.isna(base) or pd.isna(z_val) or abs(z_val) <= 2.0:
        return False
    diff = abs(val - base)
    if metric_key == "resting_hr":
        return diff >= 5.0
    if metric_key == "sleep":
        return diff >= 60.0
    if metric_key == "steps":
        return diff >= 1500.0 and (pd.notna(dev_pct) and abs(dev_pct) >= 25.0)
    return False


def load_valid_metrics_df(session, source_id: int = None) -> pd.DataFrame:
    # выгружаем только корректные дни и не смешиваем данные разных источников
    q = session.query(DailyMetric).filter(DailyMetric.quality_flag == "valid")
    if source_id is not None:
        q = q.filter(DailyMetric.source_id == source_id)
    rows = q.order_by(DailyMetric.patient_id, DailyMetric.record_date).all()

    return pd.DataFrame([
        {
            "patient_id": r.patient_id,
            "source_id": r.source_id,
            "record_date": pd.to_datetime(r.record_date),
            "steps_sum": r.steps_sum,
            "mvpa_minutes": r.mvpa_minutes,
            "light_activity_minutes": r.light_activity_minutes,
            "sedentary_minutes": r.sedentary_minutes,
            "resting_hr": r.resting_hr,
            "mean_hr": r.mean_hr,
            "total_asleep_minutes": r.total_asleep_minutes,
            "sleep_efficiency": r.sleep_efficiency,
            "sleep_start_minute": r.sleep_start_minute,
        }
        for r in rows
    ])


def build_lag_dataset(df: pd.DataFrame, target_col: str):
    # собираем лаги и скользящие статистики отдельно по каждому пользователю со сдвигом shift(1)
    d = df[["patient_id", "record_date", target_col]].dropna().copy()
    d = d.sort_values(["patient_id", "record_date"])

    g = d.groupby("patient_id")[target_col]
    d["lag_1"] = g.shift(1)
    d["lag_2"] = g.shift(2)
    d["lag_3"] = g.shift(3)
    d["lag_7"] = g.shift(7)
    d["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    d["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=2).std()).fillna(0.0)
    d["dayofweek"] = d["record_date"].dt.day_of_week
    d["is_weekend"] = (d["dayofweek"] >= 5).astype(int)

    for c in ["lag_2", "lag_3", "lag_7"]:
        d[c] = d[c].fillna(d["roll_mean_7"])

    feature_cols = ["lag_1", "lag_2", "lag_3", "lag_7", "roll_mean_7", "roll_std_7", "dayofweek", "is_weekend"]
    d = d.dropna(subset=feature_cols + [target_col]).sort_values(["patient_id", "record_date"]).reset_index(drop=True)
    return d, feature_cols


def chronological_user_split(d: pd.DataFrame, test_frac: float = 0.25):
    # первые 75% дней каждого пользователя в обучение, последние 25% в тест — без перемешивания дат
    train_idx, test_idx = [], []
    for _, grp in d.groupby("patient_id", sort=False):
        n = len(grp)
        if n < 4:
            train_idx.extend(grp.index.tolist())
            continue
        split_pos = max(1, int(round(n * (1.0 - test_frac))))
        train_idx.extend(grp.index[:split_pos].tolist())
        test_idx.extend(grp.index[split_pos:].tolist())
    return d.loc[train_idx], d.loc[test_idx]


def run_ml_benchmark(session=None, source_name: str = "Fitbit (Zenodo 8018238)"):
    own_session = session is None
    if own_session:
        session = SessionLocal()

    try:
        src = session.query(DataSource).filter_by(source_name=source_name).first()
        df = load_valid_metrics_df(session, source_id=src.source_id if src else None)

        targets = {
            "steps_sum": "Шаги (сут.)",
            "total_asleep_minutes": "Сон (мин)",
            "resting_hr": "ЧСС в покое (уд/мин)",
        }

        models_def = {
            "LinearRegression": lambda: Pipeline([("scaler", StandardScaler()), ("m", LinearRegression())]),
            "Ridge": lambda: Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=1.0))]),
            "RandomForest": lambda: RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
            "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        }

        model_rows, val_rows, ols_stats = [], [], []

        for col, label in targets.items():
            if col not in df.columns or df[col].notna().sum() < 40:
                continue

            d_full, feature_cols = build_lag_dataset(df, col)
            if len(d_full) < 40:
                continue

            d_train, d_test = chronological_user_split(d_full, test_frac=0.25)
            if len(d_test) < 10:
                continue

            X_train, y_train = d_train[feature_cols], d_train[col]
            X_test, y_test = d_test[feature_cols], d_test[col]

            # проверка значимости линейной модели по критерию Фишера
            ols_model = sm.OLS(y_train, sm.add_constant(X_train)).fit()
            ols_stats.append({
                "Показатель": label,
                "Обуч. / Тест": f"{len(X_train)} / {len(X_test)}",
                "F-статистика": round(float(ols_model.fvalue), 2),
                "p-value (Фишер)": f"{ols_model.f_pvalue:.2e}",
            })

            # базовый ориентир: вчерашнее значение как прогноз на сегодня
            naive_preds = X_test["lag_1"].values
            model_rows.append({
                "Показатель": label,
                "Модель": "Базовый ориентир (последнее значение)",
                "R² (хрон. тест)": round(float(r2_score(y_test, naive_preds)), 3),
                "MAE": round(float(mean_absolute_error(y_test, naive_preds)), 2),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, naive_preds))), 2),
            })

            best_name, best_mae, best_chrono_r2 = None, float("inf"), 0.0

            for m_name, m_fn in models_def.items():
                model = m_fn()
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                r2 = float(r2_score(y_test, preds))
                mae = float(mean_absolute_error(y_test, preds))
                rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

                model_rows.append({
                    "Показатель": label,
                    "Модель": m_name,
                    "R² (хрон. тест)": round(r2, 3),
                    "MAE": round(mae, 2),
                    "RMSE": round(rmse, 2),
                })
                if mae < best_mae:
                    best_mae, best_name, best_chrono_r2 = mae, m_name, r2

            # временная кросс-валидация с сохранением порядка дат
            d_chrono = d_full.sort_values("record_date").reset_index(drop=True)
            X_all, y_all = d_chrono[feature_cols], d_chrono[col]
            tscv = TimeSeriesSplit(n_splits=5)

            ts_r2 = cross_val_score(models_def[best_name](), X_all, y_all, cv=tscv, scoring="r2").mean()
            ts_mae = -cross_val_score(
                models_def[best_name](), X_all, y_all, cv=tscv, scoring="neg_mean_absolute_error"
            ).mean()

            val_rows.append({
                "Показатель": label,
                "Лучшая модель": best_name,
                "Хрон. тест внутри польз. (R²)": round(best_chrono_r2, 3),
                "Хрон. тест (MAE)": round(best_mae, 2),
                "TimeSeriesSplit 5 фолдов (R²)": round(float(ts_r2), 3),
                "TimeSeriesSplit (MAE)": round(float(ts_mae), 2),
            })

        # группировка пользователей на 3 режима активности через K-Means
        cluster_summary = pd.DataFrame()
        sil_score = 0.0
        user_cluster_map = {}

        if not df.empty:
            df_cl = df.copy()
            df_cl["sleep_start_centered"] = df_cl["sleep_start_minute"].apply(center_sleep_start_minute)
            user_agg = (
                df_cl.groupby("patient_id")
                .agg(
                    steps_sum=("steps_sum", "mean"),
                    mvpa_minutes=("mvpa_minutes", "mean"),
                    total_asleep_minutes=("total_asleep_minutes", "mean"),
                    resting_hr=("resting_hr", "mean"),
                    sleep_reg_std=("sleep_start_centered", "std"),
                )
                .dropna(subset=["steps_sum", "mvpa_minutes", "total_asleep_minutes", "resting_hr"])
            )

            if len(user_agg) >= 10:
                scaler = StandardScaler()
                X_cl = scaler.fit_transform(
                    user_agg[["steps_sum", "mvpa_minutes", "total_asleep_minutes", "resting_hr"]]
                )
                km = KMeans(n_clusters=3, n_init=10, random_state=42)
                labels_raw = km.fit_predict(X_cl)
                sil_score = float(silhouette_score(X_cl, labels_raw))

                user_agg["cluster_id"] = labels_raw
                order = user_agg.groupby("cluster_id")["steps_sum"].mean().sort_values().index.tolist()
                cluster_names = {
                    order[0]: "Малоподвижный",
                    order[1]: "Умеренно активный",
                    order[2]: "Высокоактивный",
                }
                user_agg["Режим"] = user_agg["cluster_id"].map(cluster_names)
                user_cluster_map = user_agg["Режим"].to_dict()

                cluster_summary = (
                    user_agg.groupby("Режим")
                    .agg(
                        Участников=("steps_sum", "count"),
                        Средние_шаги=("steps_sum", "mean"),
                        Средний_MVPA=("mvpa_minutes", "mean"),
                        Средний_сон=("total_asleep_minutes", "mean"),
                        Средняя_ЧСС_покоя=("resting_hr", "mean"),
                        Разброс_начала_сна_мин=("sleep_reg_std", "mean"),
                    )
                    .round(1)
                    .reset_index()
                )

        return {
            "models_df": pd.DataFrame(model_rows),
            "validation_df": pd.DataFrame(val_rows),
            "ols_df": pd.DataFrame(ols_stats),
            "clusters_df": cluster_summary,
            "silhouette_score": round(sil_score, 3),
            "user_cluster_map": user_cluster_map,
        }
    finally:
        if own_session:
            session.close()


def _forecast_next_days(df_all: pd.DataFrame, df_pat: pd.DataFrame, target_col: str, horizon: int = 3):
    # пошаговый прогноз на 3 дня вперед с помощью Ridge-регрессии
    d_full, feature_cols = build_lag_dataset(df_all, target_col)
    if len(d_full) < 30:
        return [], "InsufficientData"

    model = Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=1.0))])
    model.fit(d_full[feature_cols], d_full[target_col])

    series = df_pat[["record_date", target_col]].dropna().sort_values("record_date").copy()
    if len(series) < 5:
        return [], "Ridge"

    vals = series[target_col].tolist()
    last_date = series["record_date"].iloc[-1]
    preds = []

    for step in range(1, horizon + 1):
        next_date = last_date + timedelta(days=step)
        recent_7 = vals[-7:]
        roll_mean = float(np.mean(recent_7))
        roll_std = float(np.std(recent_7)) if len(recent_7) > 1 else 0.0
        row = pd.DataFrame([{
            "lag_1": vals[-1],
            "lag_2": vals[-2] if len(vals) >= 2 else roll_mean,
            "lag_3": vals[-3] if len(vals) >= 3 else roll_mean,
            "lag_7": vals[-7] if len(vals) >= 7 else roll_mean,
            "roll_mean_7": roll_mean,
            "roll_std_7": roll_std,
            "dayofweek": next_date.day_of_week,
            "is_weekend": int(next_date.day_of_week >= 5),
        }])[feature_cols]

        pred_val = float(model.predict(row)[0])
        if target_col == "steps_sum":
            pred_val = max(0.0, pred_val)
        elif target_col == "total_asleep_minutes":
            pred_val = float(np.clip(pred_val, 180.0, 720.0))
        elif target_col == "resting_hr":
            pred_val = float(np.clip(pred_val, 45.0, 120.0))

        preds.append((next_date.date(), round(pred_val, 1)))
        vals.append(pred_val)

    return preds, "Ridge"


def analyze_patient(patient_id: int, session=None, cluster_name: str = None):
    own_session = session is None
    if own_session:
        session = SessionLocal()

    try:
        first_m = session.query(DailyMetric).filter_by(patient_id=patient_id, quality_flag="valid").first()
        if not first_m:
            return {"status": "not_enough_data", "valid_days": 0}

        # берем историю только того же источника данных, что и у пациента
        df_all = load_valid_metrics_df(session, source_id=first_m.source_id)
        df_pat = df_all[df_all["patient_id"] == patient_id].sort_values("record_date").copy()
        if len(df_pat) < 5:
            return {"status": "not_enough_data", "valid_days": len(df_pat)}

        if cluster_name is None:
            mean_s = df_pat["steps_sum"].mean()
            if pd.isna(mean_s):
                cluster_name = "Не определен"
            elif mean_s < 6000:
                cluster_name = "Малоподвижный"
            elif mean_s < 11000:
                cluster_name = "Умеренно активный"
            else:
                cluster_name = "Высокоактивный"

        session.query(AnalysisResult).filter_by(patient_id=patient_id).delete(synchronize_session=False)

        # ищем только самые редкие нетипичные дни (верхние 5%) по сочетанию всех трех метрик
        iso_flags = {}
        iso_cols = [c for c in ["steps_sum", "total_asleep_minutes", "resting_hr"] if df_pat[c].notna().sum() >= 14]
        if len(iso_cols) >= 2:
            sub = df_pat[["record_date"] + iso_cols].dropna()
            if len(sub) >= 14:
                iso = IsolationForest(contamination=0.05, random_state=42)
                preds_iso = iso.fit_predict(sub[iso_cols])
                for dt, fl in zip(sub["record_date"], preds_iso):
                    iso_flags[dt.date()] = (fl == -1)

        metrics_cfg = [
            ("steps_sum", "steps", "шаги"),
            ("total_asleep_minutes", "sleep", "сон"),
            ("resting_hr", "resting_hr", "пульс в покое"),
        ]

        # считаем скользящую норму за 14 дней и фиксируем только практически значимые отклонения
        prepared = {}
        deviated_by_date = {}
        hr_anomaly_streak = 0

        for col, m_key, ru_name in metrics_cfg:
            s = df_pat[["record_date", col]].dropna().copy()
            if len(s) < 5:
                continue

            s["baseline"] = s[col].shift(1).rolling(14, min_periods=4).median().bfill()
            s["std"] = s[col].shift(1).rolling(14, min_periods=4).std().bfill().fillna(1.0)
            s["std"] = s["std"].replace(0, 1.0)
            s["dev_pct"] = ((s[col] - s["baseline"]) / s["baseline"].replace(0, np.nan)) * 100
            s["z"] = (s[col] - s["baseline"]) / s["std"]
            prepared[m_key] = (col, s)

            for r in s.to_dict(orient="records"):
                dt = r["record_date"].date()
                if _is_meaningful_deviation(m_key, r[col], r["baseline"], r["z"], r["dev_pct"]):
                    deviated_by_date.setdefault(dt, []).append(ru_name)

            if m_key == "resting_hr":
                streak = 0
                for val, base, z_val in reversed(list(zip(s[col], s["baseline"], s["z"]))):
                    if pd.notna(z_val) and z_val > 2.0 and (val - base) >= 5.0:
                        streak += 1
                    else:
                        break
                hr_anomaly_streak = streak

        forecasts_summary = {}
        for m_key, (col, s) in prepared.items():
            for r in s.to_dict(orient="records"):
                dt = r["record_date"].date()
                dev_list = deviated_by_date.get(dt, [])
                iso_flag = bool(iso_flags.get(dt, False))
                is_anom = bool(len(dev_list) > 0 or iso_flag)

                if dev_list:
                    reason_lbl = " " + ", ".join(dev_list)
                elif iso_flag:
                    reason_lbl = "Нетипичное сочетание шагов, сна и пульса"
                else:
                    reason_lbl = "В пределах нормы"

                session.add(AnalysisResult(
                    patient_id=patient_id,
                    target_date=dt,
                    metric_name=m_key,
                    baseline_value=round(float(r["baseline"]), 1),
                    predicted_value=None,
                    deviation_pct=round(float(r["dev_pct"]), 1) if pd.notna(r["dev_pct"]) else 0.0,
                    is_anomaly=is_anom,
                    activity_cluster=cluster_name,
                    model_name=reason_lbl,
                ))

            f_list, model_used = _forecast_next_days(df_all, df_pat, col, horizon=3)
            forecasts_summary[m_key] = [v for _, v in f_list]
            last_base = round(float(s["baseline"].iloc[-1]), 1)
            for f_date, f_val in f_list:
                session.add(AnalysisResult(
                    patient_id=patient_id,
                    target_date=f_date,
                    metric_name=m_key,
                    baseline_value=last_base,
                    predicted_value=f_val,
                    deviation_pct=round(((f_val - last_base) / last_base) * 100, 1) if last_base else 0.0,
                    is_anomaly=False,
                    activity_cluster=cluster_name,
                    model_name=model_used,
                ))

        session.commit()

        recs = generate_recommendations_for_patient(
            session, patient_id, df_pat, forecasts_summary, hr_anomaly_streak=hr_anomaly_streak
        )
        return {
            "status": "ok",
            "cluster": cluster_name,
            "forecasts": forecasts_summary,
            "recommendations_created": len(recs),
        }
    finally:
        if own_session:
            session.close()


if __name__ == "__main__":
    for src_title in ["Fitbit (Zenodo 8018238)", "Garmin Vivosmart 5 (Zenodo 17967723)"]:
        print(f"\n================ ИСТОЧНИК: {src_title} ================")
        res = run_ml_benchmark(source_name=src_title)
        if not res["ols_df"].empty:
            print("\n--- Статистическая значимость (OLS, Фишер) ---")
            print(res["ols_df"].to_string(index=False))
        if not res["models_df"].empty:
            print("\n--- Сравнение моделей (хронологический тест 75/25) ---")
            print(res["models_df"].to_string(index=False))
            print("\n--- Хронологическая валидация и TimeSeriesSplit ---")
            print(res["validation_df"].to_string(index=False))
        if not res["clusters_df"].empty:
            print(f"\n--- Кластеры K-Means (Silhouette = {res['silhouette_score']}) ---")
            print(res["clusters_df"].to_string(index=False))