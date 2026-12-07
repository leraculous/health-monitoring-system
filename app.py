from datetime import date, timedelta
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from database import (
    SessionLocal, init_db, User, PatientProfile, DataSource,
    DailyMetric, SelfReport, AnalysisResult, Recommendation, AuditLog,
    verify_password, hash_password, log_event
)
from etl import (
    import_zenodo_activity, import_zenodo_surveys,
    import_garmin_xlsx, import_generic_wearable_csv
)
from ml_engine import analyze_patient, run_ml_benchmark
from recommendations import moderate_recommendation

st.set_page_config(
    page_title="ООО «МДЦ» — Мониторинг здоровья и активности",
    layout="wide",
)

init_db()

# оформление в цветах МДЦ и скрытие служебной панели Streamlit сверху справа
CUSTOM_CSS = (
    "<style>"
    "#MainMenu, [data-testid='stToolbar'], .stAppDeployButton {visibility: hidden; display: none;}"
    "[data-testid='stSidebar'] {background-color: #EEF5F2;}"
    "button[kind='primary'], button[kind='primaryFormSubmit'], "
    "[data-testid='stBaseButton-primary'], [data-testid='stBaseButton-primaryFormSubmit'] {"
    "background-color: #37B992 !important; border-color: #37B992 !important; color: #FFFFFF !important; border-radius: 8px;}"
    "button[kind='primary']:hover, button[kind='primaryFormSubmit']:hover, "
    "[data-testid='stBaseButton-primary']:hover, [data-testid='stBaseButton-primaryFormSubmit']:hover {"
    "background-color: #2B9A78 !important; border-color: #2B9A78 !important;}"
    ".mdc-header {"
    "display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;"
    "background: linear-gradient(90deg, #EEF5F2 0%, #FFFFFF 100%);"
    "border: 1px solid #D5E6DF; border-left: 6px solid #37B992; border-radius: 10px;"
    "padding: 14px 20px; margin-bottom: 12px;}"
    ".mdc-brand {display: flex; align-items: center; gap: 14px;}"
    ".mdc-title {font-size: 1.25rem; font-weight: 700; color: #133A27; line-height: 1.25; margin: 0;}"
    ".mdc-subtitle {font-size: 0.9rem; color: #2B8A6E; font-weight: 600; margin-top: 2px;}"
    ".mdc-contacts {text-align: left; font-size: 0.84rem; color: #3D5A4C; line-height: 1.45;}"
    ".mdc-disclaimer {"
    "background-color: #F4FAF7; border: 1px dashed #8ACBB6; border-radius: 8px;"
    "padding: 9px 14px; font-size: 0.88rem; color: #234937; margin-bottom: 16px;}"
    "[data-testid='stMetric'] {"
    "background-color: #FFFFFF; border: 1px solid #DCEAE4; border-top: 3px solid #37B992;"
    "border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(19, 58, 39, 0.05);}"
    "[data-testid='stMetricLabel'] {font-size: 0.88rem; color: #3B5C4D;}"
    "[data-testid='stMetricValue'] {font-size: 1.45rem; color: #133A27; font-weight: 700;}"
    "[data-testid='stMetricDelta'] {font-size: 0.82rem;}"
    ".stButton > button {border-radius: 8px;}"
    "</style>"
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MDC_LOGO_SVG = (
    '<svg width="56" height="56" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="50" cy="50" r="47" fill="#37B992"/>'
    '<circle cx="50" cy="50" r="42" fill="none" stroke="#FFFFFF" stroke-width="2.2"/>'
    '<path d="M27 28 C27 42 40 46 50 46 C60 46 73 42 73 28 Z" fill="#FFFFFF"/>'
    '<rect x="47" y="45" width="6" height="17" rx="2" fill="#FFFFFF"/>'
    '<rect x="37" y="61" width="26" height="4" rx="2" fill="#FFFFFF"/>'
    '<path d="M50 22 C43 22 42 30 50 32 C58 34 57 42 50 44 C45 45 45 53 50 56" fill="none" stroke="#37B992" stroke-width="3.2" stroke-linecap="round"/>'
    '<text x="50" y="83" text-anchor="middle" fill="#FFFFFF" font-family="Georgia, serif" font-size="16" font-weight="bold">МДЦ</text>'
    '</svg>'
)

DISCLAIMER_TEXT = (
    "Справочная информация: система не является медицинским изделием, "
    "не предназначена для постановки диагноза и не заменяет клиническое решение врача."
)

# подписи для перевода технических кодов из БД в понятный русский текст
ROLE_RU = {"doctor": "Медицинский специалист", "patient": "Пациент", "admin": "Администратор"}
CAT_RU = {
    "activity": "Физическая активность",
    "sleep": "Режим сна",
    "complex": "Активность и сон",
    "heart_rate": "Сердечный ритм",
}
QUALITY_RU = {
    "valid": "Корректный день",
    "low_wear": "Ношение менее 10 ч",
    "outlier": "Подозрительный выброс",
}
RATING_RU = {"good": "Хорошо", "average": "Средне", "bad": "Плохо"}
ACTION_RU = {
    "LOGIN_SUCCESS": "Успешный вход в систему",
    "LOGIN_FAILED": "Неудачная попытка входа",
    "LOGOUT": "Выход из системы",
    "IMPORT_CSV": "Загрузка основного набора данных",
    "IMPORT_SURVEYS": "Загрузка анкет самооценки",
    "IMPORT_EXTERNAL_CSV": "Загрузка данных стороннего устройства",
    "RUN_ML_ANALYSIS": "Обновление прогноза и рекомендаций",
    "RECOMMENDATION_ACTIVE": "Подтверждение рекомендации врачом",
    "RECOMMENDATION_EDITED": "Редактирование рекомендации врачом",
    "RECOMMENDATION_DISABLED": "Отключение рекомендации врачом",
    "SELF_REPORT_SUBMIT": "Ввод ежедневной самооценки",
    "CONSENT_UPDATED": "Изменение согласия (152-ФЗ)",
    "USER_CREATED": "Создание учетной записи",
}


def render_brand_header(section_title: str):
    html = (
        '<div class="mdc-header">'
        '<div class="mdc-brand">'
        + MDC_LOGO_SVG +
        '<div>'
        f'<div class="mdc-title">{section_title}</div>'
        '<div class="mdc-subtitle">ООО «Медико-Диагностический Центр» — система мониторинга здоровья и активности</div>'
        '</div>'
        '</div>'
        '<div class="mdc-contacts">'
        'г. Кызыл, ул. Калинина, 3/3<br/>'
        '+7 (39422) 5-33-03 &bull; +7 (913) 345-33-03'
        '</div>'
        '</div>'
        f'<div class="mdc-disclaimer">{DISCLAIMER_TEXT}</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def get_user_session():
    if "user" not in st.session_state:
        st.session_state["user"] = None
    return st.session_state["user"]


def render_login():
    render_brand_header("Автоматизированная система удаленного мониторинга")

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.subheader("Вход в личный кабинет")
        with st.form("login_form"):
            login = st.text_input("Логин", placeholder="Введите логин")
            password = st.text_input("Пароль", type="password", placeholder="Введите пароль")
            submitted = st.form_submit_button("Войти", type="primary")

        if submitted:
            session = SessionLocal()
            try:
                user = session.query(User).filter_by(login=login.strip()).first()
                if user and verify_password(password, user.password_hash):
                    st.session_state["user"] = {
                        "user_id": user.user_id,
                        "login": user.login,
                        "role": user.role,
                        "full_name": user.full_name,
                    }
                    log_event(session, user.user_id, "LOGIN_SUCCESS", f"Роль: {ROLE_RU.get(user.role, user.role)}")
                    st.rerun()
                else:
                    log_event(session, None, "LOGIN_FAILED", f"Логин: {login}")
                    st.error("Неверный логин или пароль.")
            finally:
                session.close()

        with st.expander("Тестовые учетные записи для демонстрации"):
            st.markdown(
                "- **Врач ООО «МДЦ»:** логин `doctor`, пароль `doctor123`\n"
                "- **Пациент (FS003):** логин `patient_fs003`, пароль `patient123`\n"
                "- **Администратор:** логин `admin`, пароль `admin123`"
            )


def load_patient_dataframe(session, patient_id: int):
    metrics = (
        session.query(DailyMetric)
        .filter_by(patient_id=patient_id)
        .order_by(DailyMetric.record_date)
        .all()
    )
    reports = (
        session.query(SelfReport)
        .filter_by(patient_id=patient_id)
        .order_by(SelfReport.report_date)
        .all()
    )
    analysis = (
        session.query(AnalysisResult)
        .filter_by(patient_id=patient_id)
        .order_by(AnalysisResult.target_date)
        .all()
    )

    df_m = pd.DataFrame([
        {
            "date": m.record_date,
            "source_id": m.source_id,
            "wear_minutes": m.wear_minutes,
            "steps_sum": m.steps_sum,
            "mvpa_minutes": m.mvpa_minutes,
            "light_activity_minutes": m.light_activity_minutes,
            "sedentary_minutes": m.sedentary_minutes,
            "resting_hr": m.resting_hr,
            "mean_hr": m.mean_hr,
            "total_asleep_minutes": m.total_asleep_minutes,
            "sleep_efficiency": m.sleep_efficiency,
            "quality_flag": m.quality_flag,
        }
        for m in metrics
    ])

    df_r = pd.DataFrame([
        {
            "date": r.report_date,
            "day_rating": r.day_rating,
            "fatigue_score": r.fatigue_score,
            "patient_comment": r.patient_comment,
        }
        for r in reports
    ])

    df_a = pd.DataFrame([
        {
            "date": a.target_date,
            "metric_name": a.metric_name,
            "baseline_value": a.baseline_value,
            "predicted_value": a.predicted_value,
            "deviation_pct": a.deviation_pct,
            "is_anomaly": a.is_anomaly,
            "activity_cluster": a.activity_cluster,
            "model_name": a.model_name,
        }
        for a in analysis
    ])
    return df_m, df_r, df_a


def build_metric_chart(df_m, df_r, df_a, metric_key, show_base, show_pred, show_anom, show_self, show_bad):
    col_map = {
        "steps": ("steps_sum", "Динамика суточного количества шагов", "Количество шагов"),
        "sleep": ("total_asleep_minutes", "Динамика продолжительности сна", "Минуты сна"),
        "resting_hr": ("resting_hr", "Динамика частоты сердечных сокращений в покое", "уд/мин"),
    }
    col, title, y_label = col_map[metric_key]

    plot_df = df_m.copy() if show_bad else df_m[df_m["quality_flag"] == "valid"].copy()
    valid_df = plot_df[(plot_df["quality_flag"] == "valid") & (plot_df[col].notna())]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=valid_df["date"],
        y=valid_df[col],
        mode="lines+markers",
        name="Фактические значения",
        line=dict(color="#208B6B", width=2.8),
        marker=dict(size=6, color="#133A27"),
        hovertemplate="%{y:.0f}",
    ))

    if show_bad:
        bad_df = plot_df[(plot_df["quality_flag"] != "valid") & (plot_df[col].notna())]
        if not bad_df.empty:
            fig.add_trace(go.Scatter(
                x=bad_df["date"],
                y=bad_df[col],
                mode="markers",
                name="Неполное ношение / выброс",
                marker=dict(color="#94A89F", size=9, symbol="x"),
                text=bad_df["quality_flag"].map(QUALITY_RU),
                hovertemplate="%{y:.0f} (%{text})",
            ))

    if not df_a.empty:
        sub_a = df_a[df_a["metric_name"] == metric_key].sort_values("date")
        hist_a = sub_a[sub_a["predicted_value"].isna()]
        pred_a = sub_a[sub_a["predicted_value"].notna()]

        if show_base and not hist_a.empty:
            fig.add_trace(go.Scatter(
                x=hist_a["date"],
                y=hist_a["baseline_value"],
                mode="lines",
                name="Обычный уровень пациента (14 дн.)",
                line=dict(color="#6B8278", width=1.6, dash="dot"),
                hovertemplate="%{y:.0f}",
            ))

        if show_pred and not pred_a.empty:
            if not valid_df.empty:
                px_x = [valid_df["date"].iloc[-1]] + pred_a["date"].tolist()
                px_y = [valid_df[col].iloc[-1]] + pred_a["predicted_value"].tolist()
            else:
                px_x = pred_a["date"].tolist()
                px_y = pred_a["predicted_value"].tolist()
            fig.add_trace(go.Scatter(
                x=px_x,
                y=px_y,
                mode="lines+markers",
                name="Прогноз на 3 дня",
                line=dict(color="#E05A74", width=2.6, dash="dash"),
                marker=dict(size=7, color="#E05A74"),
                hovertemplate="%{y:.0f}",
            ))

        if show_anom and not hist_a.empty:
            anom_df = hist_a[hist_a["is_anomaly"] == True][["date", "model_name"]]
            anom_pts = valid_df.merge(anom_df, on="date", how="inner")
            if not anom_pts.empty:
                fig.add_trace(go.Scatter(
                    x=anom_pts["date"],
                    y=anom_pts[col],
                    mode="markers",
                    name="Заметное отклонение",
                    marker=dict(color="#D6455D", size=11, symbol="circle-open", line=dict(width=2.5)),
                    text=anom_pts["model_name"],
                    hovertemplate="%{text}",
                ))

    if metric_key == "sleep":
        fig.add_hline(y=420, line_dash="dash", line_color="#133A27", annotation_text="Ориентир ВОЗ: 7 ч (420 мин)")

    if show_self and not df_r.empty and not valid_df.empty:
        merged_sr = valid_df.merge(df_r, on="date", how="inner")
        bad_sr = merged_sr[merged_sr["day_rating"] == "bad"]
        if not bad_sr.empty:
            fig.add_trace(go.Scatter(
                x=bad_sr["date"],
                y=bad_sr[col],
                mode="markers+text",
                name="Самооценка дня «плохо»",
                marker=dict(color="#E69F00", size=12, symbol="triangle-up"),
                text=["Плохо"] * len(bad_sr),
                textposition="bottom center",
                hovertemplate="Плохо",
            ))

    # при малом числе дней фиксируем шаг оси X в 1 сутки, чтобы даты не повторялись
    x_cfg = dict(
        title="Дата наблюдения",
        tickformat="%d.%m.%Y",
        hoverformat="%d.%m.%Y",
        showgrid=True,
        gridcolor="#EDF3F0",
    )
    if valid_df["date"].nunique() <= 5:
        x_cfg["dtick"] = 86400000

    fig.update_layout(
        title=dict(text=title, y=0.97, x=0.0, xanchor="left", font=dict(color="#133A27")),
        font=dict(color="#133A27"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hovermode="x unified",
        xaxis=x_cfg,
        yaxis=dict(title=y_label, tickformat="d" if metric_key != "resting_hr" else ".0f", showgrid=True, gridcolor="#EDF3F0"),
        height=460,
        margin=dict(l=20, r=20, t=95, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def render_doctor_cabinet(user):
    render_brand_header("Кабинет медицинского специалиста")

    session = SessionLocal()
    try:
        patients = (
            session.query(PatientProfile)
            .filter_by(doctor_id=user["user_id"])
            .order_by(PatientProfile.external_code)
            .all()
        )
        if not patients:
            st.info("Нет прикрепленных пациентов. Загрузите данные в панели администратора.")
            return

        st.sidebar.header("Параметры просмотра")
        pat_options = {f"Пациент {p.external_code}": p for p in patients}
        default_idx = list(pat_options.keys()).index("Пациент FS003") if "Пациент FS003" in pat_options else 0
        selected_label = st.sidebar.selectbox("Выберите пациента", list(pat_options.keys()), index=default_idx)
        patient = pat_options[selected_label]

        period_choice = st.sidebar.selectbox(
            "Период наблюдения",
            ["Последние 7 дней", "Последние 14 дней", "Последние 30 дней", "Весь период"],
            index=1,
        )
        metric_choice = st.sidebar.radio(
            "Показатель на графике",
            ["Шаги за сутки", "Продолжительность сна (мин)", "Пульс в покое (уд/мин)"],
        )
        metric_key = {
            "Шаги за сутки": "steps",
            "Продолжительность сна (мин)": "sleep",
            "Пульс в покое (уд/мин)": "resting_hr",
        }[metric_choice]

        st.sidebar.markdown("**Дополнительные отметки:**")
        show_base = st.sidebar.checkbox("Обычный уровень пациента", value=True)
        show_pred = st.sidebar.checkbox("Прогноз на ближайшие 3 дня", value=True)
        show_anom = st.sidebar.checkbox("Заметные отклонения", value=True)
        show_self = st.sidebar.checkbox("Жалобы и самооценка", value=True)
        show_bad = st.sidebar.checkbox("Неполное ношение / выбросы", value=True)

        if st.sidebar.button("Обновить прогноз и рекомендации", type="primary"):
            with st.spinner("Идет расчет прогноза и проверка правил..."):
                res = analyze_patient(patient.patient_id, session=session)
                log_event(session, user["user_id"], "RUN_ML_ANALYSIS", f"Пациент {patient.external_code}")
            if res.get("status") == "ok":
                st.sidebar.success(f"Обновлено! Режим: {res.get('cluster')}, рекомендаций: {res.get('recommendations_created')}")
            else:
                st.sidebar.warning("Для прогноза нужно минимум 5 корректных дней наблюдений.")
            st.rerun()

        df_m, df_r, df_a = load_patient_dataframe(session, patient.patient_id)

        if not df_m.empty and df_a.empty:
            analyze_patient(patient.patient_id, session=session)
            df_m, df_r, df_a = load_patient_dataframe(session, patient.patient_id)

        src_name = "Не указан"
        if not df_m.empty:
            src_obj = session.query(DataSource).filter_by(source_id=int(df_m["source_id"].iloc[-1])).first()
            if src_obj:
                src_name = src_obj.source_name
        cluster_label = (
            df_a["activity_cluster"].dropna().iloc[-1]
            if (not df_a.empty and df_a["activity_cluster"].notna().any())
            else "Не определен"
        )

        st.sidebar.divider()
        st.sidebar.markdown(
            f"**Источник данных:** {src_name}\n\n"
            f"**Согласие (152-ФЗ):** {'Подтверждено' if patient.consent_given else 'Отозвано'}\n\n"
            f"**Режим активности:** {cluster_label}"
        )

        tab1, tab2 = st.tabs([
            "Карточка пациента и графики",
            "Сравнение периодов и список пациентов",
        ])

        with tab1:
            if df_m.empty:
                st.info("Для выбранного пациента пока нет загруженных показателей.")
            else:
                days_map = {"Последние 7 дней": 7, "Последние 14 дней": 14, "Последние 30 дней": 30, "Весь период": None}
                n_days = days_map[period_choice]
                if n_days is not None:
                    max_d = df_m["date"].max()
                    min_d = max_d - timedelta(days=n_days - 1)
                    df_m_view = df_m[df_m["date"] >= min_d].copy()
                    df_a_view = df_a[df_a["date"] >= min_d].copy() if not df_a.empty else df_a
                    df_r_view = df_r[df_r["date"] >= min_d].copy() if not df_r.empty else df_r
                else:
                    df_m_view, df_a_view, df_r_view = df_m, df_a, df_r

                valid_view = df_m_view[df_m_view["quality_flag"] == "valid"]
                valid_all = df_m[df_m["quality_flag"] == "valid"]

                c1, c2, c3, c4 = st.columns(4)

                avg_steps = valid_view["steps_sum"].mean()
                base_steps = valid_all["steps_sum"].median()
                if pd.notna(avg_steps):
                    steps_str = f"{int(round(avg_steps)):,}".replace(",", " ")
                    if pd.notna(base_steps) and base_steps > 0:
                        delta_steps = f"{((avg_steps - base_steps) / base_steps * 100):+.1f}% (норма {int(round(base_steps)):,})".replace(",", " ")
                        c1.metric("Шаги (ср. / сут)", steps_str, delta_steps)
                    else:
                        c1.metric("Шаги (ср. / сут)", steps_str, "справочно", delta_color="off", delta_arrow="off")
                else:
                    c1.metric("Шаги (ср. / сут)", "—", "нет данных", delta_color="off", delta_arrow="off")

                avg_sleep = valid_view["total_asleep_minutes"].mean()
                if pd.notna(avg_sleep):
                    sleep_str = f"{int(avg_sleep // 60)} ч {int(avg_sleep % 60)} мин"
                    if avg_sleep >= 420:
                        c2.metric("Сон (средний)", sleep_str, "в норме ВОЗ (≥ 7 ч)", delta_color="green", delta_arrow="off")
                    else:
                        c2.metric("Сон (средний)", sleep_str, "ниже нормы (7 ч)", delta_color="red", delta_arrow="down")
                else:
                    c2.metric("Сон (средний)", "—", "нет данных", delta_color="off", delta_arrow="off")

                avg_hr = valid_view["resting_hr"].mean()
                if pd.notna(avg_hr):
                    c3.metric("Пульс покоя", f"{avg_hr:.1f} уд/мин", "справочно", delta_color="off", delta_arrow="off")
                else:
                    c3.metric("Пульс покоя", "—", "нет данных", delta_color="off", delta_arrow="off")

                bad_cnt = len(df_m_view) - len(valid_view)
                c4.metric("Качество данных", f"{len(valid_view)} из {len(df_m_view)} дн.", f"проблемных: {bad_cnt}", delta_color="off", delta_arrow="off")
                
                col_check = {"steps": "steps_sum", "sleep": "total_asleep_minutes", "resting_hr": "resting_hr"}[metric_key]
                if df_m_view[col_check].notna().sum() == 0:
                    st.info("По выбранному показателю за этот период записей нет. Переключите показатель в левой панели (например, на «Продолжительность сна»).")
                else:
                    fig = build_metric_chart(
                        df_m_view, df_r_view, df_a_view,
                        metric_key, show_base, show_pred, show_anom, show_self, show_bad
                    )
                    st.plotly_chart(fig)

                st.subheader("Последние записи самооценки и жалобы пациента")
                if df_r.empty:
                    st.info("Пациент еще не отправлял записей о самочувствии.")
                else:
                    latest_sr = df_r.sort_values("date", ascending=False).head(5).copy()
                    latest_sr["date"] = pd.to_datetime(latest_sr["date"]).dt.strftime("%d.%m.%Y")
                    latest_sr["day_rating"] = latest_sr["day_rating"].map(lambda x: RATING_RU.get(x, "—"))
                    latest_sr["patient_comment"] = latest_sr["patient_comment"].fillna("").replace("", "—")
                    latest_sr = latest_sr.rename(columns={
                        "date": "Дата записи",
                        "day_rating": "Оценка самочувствия",
                        "fatigue_score": "Усталость (1–10)",
                        "patient_comment": "Комментарий пациента",
                    })
                    st.dataframe(latest_sr, hide_index=True)

                st.subheader("Рекомендации для пациента (проверка врачом)")
                recs = (
                    session.query(Recommendation)
                    .filter_by(patient_id=patient.patient_id)
                    .order_by(Recommendation.rec_id.desc())
                    .all()
                )
                if not recs:
                    st.success("За выбранный период отклонений, требующих формирования рекомендаций, не выявлено.")
                else:
                    status_ru = {
                        "pending": "Ожидает проверки врача",
                        "active": "Подтверждена врачом (видна пациенту)",
                        "edited": "Отредактирована врачом (видна пациенту)",
                        "disabled": "Отключена врачом (скрыта от пациента)",
                        "doctor_alert": "Приоритетное уведомление только для врача",
                    }
                    for rec in recs:
                        with st.container(border=True):
                            st.markdown(
                                f"**Направление:** {CAT_RU.get(rec.category, rec.category)}  |  "
                                f"**Статус:** {status_ru.get(rec.status, rec.status)}"
                            )
                            if rec.trigger_reason:
                                st.caption(f"Причина формирования: {rec.trigger_reason}")
                            new_txt = st.text_area("Текст рекомендации", value=rec.message_text, key=f"txt_{rec.rec_id}", height=85)
                            doc_comm = st.text_input("Комментарий врача (при необходимости)", value=rec.doctor_comment or "", key=f"comm_{rec.rec_id}")
                            b1, b2, b3 = st.columns(3)
                            if b1.button("Подтвердить", key=f"ok_{rec.rec_id}", type="primary"):
                                moderate_recommendation(session, rec.rec_id, user["user_id"], "active", new_txt, doc_comm)
                                st.success("Рекомендация подтверждена и теперь видна пациенту.")
                                st.rerun()
                            if b2.button("Сохранить правку", key=f"ed_{rec.rec_id}"):
                                moderate_recommendation(session, rec.rec_id, user["user_id"], "edited", new_txt, doc_comm)
                                st.success("Текст рекомендации обновлен.")
                                st.rerun()
                            if b3.button("Отключить", key=f"off_{rec.rec_id}"):
                                moderate_recommendation(session, rec.rec_id, user["user_id"], "disabled", new_txt, doc_comm)
                                st.warning("Рекомендация отключена и скрыта от пациента.")
                                st.rerun()

                with st.expander("Подробная таблица показателей и самооценки по дням"):
                    tbl = df_m_view[["date", "steps_sum", "mvpa_minutes", "total_asleep_minutes", "resting_hr", "wear_minutes", "quality_flag"]].copy()
                    if not df_r_view.empty:
                        tbl = tbl.merge(df_r_view[["date", "day_rating", "fatigue_score", "patient_comment"]], on="date", how="outer")
                        tbl["day_rating"] = tbl["day_rating"].map(lambda x: RATING_RU.get(x, "—") if pd.notna(x) else "—")
                    tbl["quality_flag"] = tbl["quality_flag"].map(lambda x: QUALITY_RU.get(x, "Только самооценка") if pd.notna(x) else "Только самооценка")
                    tbl = tbl.sort_values("date", ascending=False)
                    tbl["date"] = pd.to_datetime(tbl["date"]).dt.strftime("%d.%m.%Y")
                    tbl = tbl.rename(columns={
                        "date": "Дата",
                        "steps_sum": "Шаги",
                        "mvpa_minutes": "Активные мин.",
                        "total_asleep_minutes": "Сон (мин)",
                        "resting_hr": "Пульс в покое",
                        "wear_minutes": "Ношение (мин)",
                        "quality_flag": "Качество дня",
                        "day_rating": "Оценка дня",
                        "fatigue_score": "Усталость (1–10)",
                        "patient_comment": "Комментарий пациента",
                    })
                    st.dataframe(tbl, hide_index=True)

        with tab2:
            st.subheader(f"Сравнение первой и второй половины периода наблюдения (Пациент {patient.external_code})")
            valid_all = df_m[df_m["quality_flag"] == "valid"].sort_values("date")
            if len(valid_all) >= 6:
                mid = len(valid_all) // 2
                p1, p2 = valid_all.iloc[:mid], valid_all.iloc[mid:]
                comp = pd.DataFrame([
                    {"Показатель": "Средние шаги в сутки", "Первая половина": round(p1["steps_sum"].mean(), 1), "Вторая половина": round(p2["steps_sum"].mean(), 1)},
                    {"Показатель": "Умеренная и высокая активность (мин/сут)", "Первая половина": round(p1["mvpa_minutes"].mean(), 1), "Вторая половина": round(p2["mvpa_minutes"].mean(), 1)},
                    {"Показатель": "Средняя длительность сна (мин/сут)", "Первая половина": round(p1["total_asleep_minutes"].mean(), 1), "Вторая половина": round(p2["total_asleep_minutes"].mean(), 1)},
                    {"Показатель": "Средний пульс в покое (уд/мин)", "Первая половина": round(p1["resting_hr"].mean(), 1), "Вторая половина": round(p2["resting_hr"].mean(), 1)},
                ])
                comp["Изменение"] = (comp["Вторая половина"] - comp["Первая половина"]).round(1)
                st.dataframe(comp, hide_index=True)
            else:
                st.info("Недостаточно корректных дней для сравнения периодов.")

            st.subheader("Сводный список наблюдаемых пациентов (первые 25)")
            summary_rows = []
            for p in patients[:25]:
                pm = session.query(DailyMetric).filter_by(patient_id=p.patient_id, quality_flag="valid").all()
                if pm:
                    steps_l = [x.steps_sum for x in pm if x.steps_sum is not None]
                    sleep_l = [x.total_asleep_minutes for x in pm if x.total_asleep_minutes is not None]
                    hr_l = [x.resting_hr for x in pm if x.resting_hr is not None]
                    summary_rows.append({
                        "Пациент": p.external_code,
                        "Корректных дней": len(pm),
                        "Средние шаги": int(round(sum(steps_l) / len(steps_l), 0)) if steps_l else None,
                        "Средний сон (мин)": int(round(sum(sleep_l) / len(sleep_l), 0)) if sleep_l else None,
                        "Средний пульс покоя": round(sum(hr_l) / len(hr_l), 1) if hr_l else None,
                        "Согласие (152-ФЗ)": "Да" if p.consent_given else "Нет",
                    })
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True)
    finally:
        session.close()


def render_patient_cabinet(user):
    render_brand_header(f"Личный кабинет пациента ({user['full_name']})")

    session = SessionLocal()
    try:
        profile = session.query(PatientProfile).filter_by(user_id=user["user_id"]).first()
        if not profile:
            st.error("Профиль пациента не найден.")
            return

        df_m, df_r, _ = load_patient_dataframe(session, profile.patient_id)
        valid_df = df_m[df_m["quality_flag"] == "valid"].tail(14) if not df_m.empty else pd.DataFrame()

        c1, c2, c3 = st.columns(3)
        if not valid_df.empty:
            recent_7 = valid_df.tail(7)
            avg_s = recent_7["steps_sum"].mean()
            c1.metric("Средние шаги (7 дн.)", f"{int(round(avg_s)):,}".replace(",", " ") if pd.notna(avg_s) else "—")
            avg_sl = recent_7["total_asleep_minutes"].mean()
            c2.metric("Средний сон (7 дн.)", f"{int(avg_sl // 60)} ч {int(avg_sl % 60)} мин" if pd.notna(avg_sl) else "—")
            avg_hr = recent_7["resting_hr"].mean()
            c3.metric("Пульс покоя", f"{avg_hr:.1f} уд/мин" if pd.notna(avg_hr) else "—")

        col_left, col_right = st.columns([1.4, 1])

        with col_left:
            st.subheader("Мои показатели за последние 14 дней")
            if not valid_df.empty:
                fig_p = go.Figure()
                fig_p.add_trace(go.Bar(
                    x=valid_df["date"],
                    y=valid_df["steps_sum"],
                    name="Шаги",
                    marker_color="#37B992",
                    hovertemplate="Дата: %{x|%d.%m.%Y}<br>Шаги: %{y:.0f}<extra></extra>",
                ))
                fig_p.update_layout(
                    title="Ежедневные шаги",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(color="#133A27"),
                    xaxis=dict(title="Дата", tickformat="%d.%m.%Y"),
                    yaxis=dict(title="Шаги", tickformat="d", gridcolor="#EDF3F0"),
                    height=310,
                    margin=dict(l=15, r=15, t=40, b=35),
                )
                st.plotly_chart(fig_p)

                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(
                    x=valid_df["date"],
                    y=valid_df["total_asleep_minutes"],
                    mode="lines+markers",
                    name="Сон (мин)",
                    line=dict(color="#208B6B", width=2.5),
                    hovertemplate="Дата: %{x|%d.%m.%Y}<br>Сон: %{y:.0f} мин<extra></extra>",
                ))
                fig_s.add_hline(y=420, line_dash="dash", line_color="#133A27", annotation_text="Ориентир: 7 часов (420 мин)")
                fig_s.update_layout(
                    title="Продолжительность сна",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(color="#133A27"),
                    xaxis=dict(title="Дата", tickformat="%d.%m.%Y"),
                    yaxis=dict(title="Минуты", tickformat="d", gridcolor="#EDF3F0"),
                    height=290,
                    margin=dict(l=15, r=15, t=40, b=35),
                )
                st.plotly_chart(fig_s)

        with col_right:
            st.subheader("Ежедневная самооценка самочувствия")
            with st.form("self_report_form"):
                rep_date = st.date_input("Дата наблюдения", value=date.today(), format="DD.MM.YYYY")
                rating_ru = st.radio("Как вы оцениваете самочувствие?", ["Хорошо", "Средне", "Плохо"], horizontal=True)
                fatigue = st.slider("Уровень усталости (1 — бодрость, 10 — сильная усталость)", 1, 10, 5)
                comment = st.text_area("Комментарий для врача", placeholder="Например: плохо спал ночью, чувствую усталость")
                save_rep = st.form_submit_button("Сохранить самооценку", type="primary")

            if save_rep:
                rating_code = {"Хорошо": "good", "Средне": "average", "Плохо": "bad"}[rating_ru]
                existing = session.query(SelfReport).filter_by(patient_id=profile.patient_id, report_date=rep_date).first()
                if not existing:
                    existing = SelfReport(patient_id=profile.patient_id, report_date=rep_date)
                    session.add(existing)
                existing.day_rating = rating_code
                existing.fatigue_score = fatigue
                existing.patient_comment = comment
                session.commit()
                log_event(session, user["user_id"], "SELF_REPORT_SUBMIT", f"Дата: {rep_date.strftime('%d.%m.%Y')}, оценка: {rating_ru}")
                st.success("Самооценка сохранена и передана вашему врачу.")

            st.subheader("Рекомендации по режиму (согласованы с врачом)")
            approved_recs = (
                session.query(Recommendation)
                .filter(
                    Recommendation.patient_id == profile.patient_id,
                    Recommendation.status.in_(["active", "edited"]),
                )
                .order_by(Recommendation.rec_id.desc())
                .all()
            )
            if not approved_recs:
                st.info("Новых рекомендаций от врача пока нет.")
            else:
                for r in approved_recs:
                    st.success(r.message_text)

            st.divider()
            st.subheader("Согласие на обработку данных (152-ФЗ)")
            consent_val = st.checkbox(
                "Я подтверждаю согласие на обработку сведений о моих показателях в системе",
                value=profile.consent_given,
            )
            if consent_val != profile.consent_given:
                profile.consent_given = consent_val
                profile.consent_date = date.today()
                session.commit()
                log_event(session, user["user_id"], "CONSENT_UPDATED", f"Статус: {'дано' if consent_val else 'отозвано'}")
                st.info("Статус согласия сохранен.")
                st.rerun()
    finally:
        session.close()


def render_admin_cabinet(user):
    render_brand_header("Панель администратора системы")

    session = SessionLocal()
    try:
        tab1, tab2, tab3, tab4 = st.tabs([
            "Загрузка данных и источники",
            "Пользователи и роли",
            "Журнал событий доступа",
            "Оценка моделей прогнозирования",
        ])

        with tab1:
            st.subheader("Подключенные источники данных")
            sources = session.query(DataSource).all()
            cat_dev = {"consumer": "Потребительское устройство", "medical": "Медицинское изделие"}
            st.dataframe(pd.DataFrame([
                {"№": s.source_id, "Источник данных": s.source_name, "Категория": cat_dev.get(s.device_category, s.device_category), "Описание": s.description}
                for s in sources
            ]), hide_index=True)

            st.subheader("Загрузка файла данных (CSV или Excel)")
            adapter_type = st.selectbox(
                "Формат загружаемого файла",
                [
                    "Основной набор Zenodo 8018238 (показатели, CSV)",
                    "Основной набор Zenodo 8018238 (анкеты самооценки, CSV)",
                    "Garmin Vivosmart 5 (Zenodo 17967723, Excel)",
                    "Стороннее устройство (универсальный CSV)",
                ],
            )
            ext_src_name = st.text_input("Название источника (для универсального CSV)", value="Внешний набор (CSV)")
            uploaded = st.file_uploader("Выберите файл", type=["csv", "xlsx"])
            if uploaded and st.button("Загрузить и проверить качество данных", type="primary"):
                try:
                    if "показатели" in adapter_type:
                        res = import_zenodo_activity(uploaded, actor_user_id=user["user_id"])
                    elif "анкеты" in adapter_type:
                        res = import_zenodo_surveys(uploaded, actor_user_id=user["user_id"])
                    elif "Garmin" in adapter_type:
                        res = import_garmin_xlsx(uploaded, actor_user_id=user["user_id"])
                    else:
                        res = import_generic_wearable_csv(uploaded, source_name=ext_src_name, actor_user_id=user["user_id"])
                    st.success(f"Загрузка выполнена. Итоги: {res}")
                except Exception as exc:
                    st.error(f"Ошибка при загрузке файла: {exc}")

        with tab2:
            st.subheader("Зарегистрированные пользователи (первые 30)")
            users = session.query(User).limit(30).all()
            st.dataframe(pd.DataFrame([
                {"№": u.user_id, "Логин": u.login, "Роль": ROLE_RU.get(u.role, u.role), "ФИО / обозначение": u.full_name}
                for u in users
            ]), hide_index=True)

            st.subheader("Добавление новой учетной записи")
            with st.form("create_user_form"):
                new_login = st.text_input("Логин")
                new_pass = st.text_input("Пароль", type="password")
                new_name = st.text_input("ФИО пользователя")
                new_role_ru = st.selectbox("Роль в системе", ["Медицинский специалист", "Пациент", "Администратор"])
                add_u = st.form_submit_button("Создать учетную запись", type="primary")
            if add_u and new_login and new_pass and new_name:
                role_code = {"Медицинский специалист": "doctor", "Пациент": "patient", "Администратор": "admin"}[new_role_ru]
                if session.query(User).filter_by(login=new_login.strip()).first():
                    st.error("Пользователь с таким логином уже существует.")
                else:
                    u_obj = User(
                        login=new_login.strip(),
                        password_hash=hash_password(new_pass),
                        role=role_code,
                        full_name=new_name.strip(),
                    )
                    session.add(u_obj)
                    session.commit()
                    log_event(session, user["user_id"], "USER_CREATED", f"Логин: {new_login}, роль: {new_role_ru}")
                    st.success("Учетная запись создана.")
                    st.rerun()

        with tab3:
            st.subheader("Журнал событий безопасности и доступа")
            logs = session.query(AuditLog).order_by(AuditLog.log_id.desc()).limit(50).all()
            st.dataframe(pd.DataFrame([
                {
                    "№": l.log_id,
                    "Время события": l.event_time.strftime("%d.%m.%Y %H:%M:%S") if l.event_time else "",
                    "Событие": ACTION_RU.get(l.action_type, l.action_type),
                    "Подробности": l.details,
                }
                for l in logs
            ]), hide_index=True)

        with tab4:
            st.subheader("Техническая оценка качества моделей прогнозирования и кластеризации")
            all_sources = [s.source_name for s in session.query(DataSource).all()]
            bench_src = st.selectbox("Источник данных для оценки (наборы анализируются отдельно)", all_sources)

            if st.button("Рассчитать точность моделей и кластеры активности", type="primary"):
                with st.spinner("Идет обучение и хронологическая проверка моделей..."):
                    st.session_state["ml_bench"] = run_ml_benchmark(session=session, source_name=bench_src)

            bench = st.session_state.get("ml_bench")
            if bench:
                model_ru = {
                    "LinearRegression": "Линейная регрессия",
                    "Ridge": "Гребневая регрессия (Ridge)",
                    "RandomForest": "Случайный лес (Random Forest)",
                    "GradientBoosting": "Градиентный бустинг",
                }
                if not bench["ols_df"].empty:
                    st.markdown("**1. Проверка статистической значимости базовой модели (критерий Фишера)**")
                    st.dataframe(bench["ols_df"], hide_index=True)

                if not bench["models_df"].empty:
                    st.markdown("**2. Сравнение моделей и базового ориентира (хронологический тест 75/25 внутри пользователя)**")
                    m_df = bench["models_df"].copy()
                    m_df["Модель"] = m_df["Модель"].map(lambda x: model_ru.get(x, x))
                    m_df = m_df.rename(columns={"MAE": "Средняя ошибка (MAE)"})
                    st.dataframe(m_df, hide_index=True)

                if not bench["validation_df"].empty:
                    st.markdown("**3. Итоги хронологической валидации и TimeSeriesSplit (5 фолдов)**")
                    v_df = bench["validation_df"].copy()
                    v_df["Лучшая модель"] = v_df["Лучшая модель"].map(lambda x: model_ru.get(x, x))
                    st.dataframe(v_df, hide_index=True)

                if not bench["clusters_df"].empty:
                    st.markdown(f"**4. Типичные режимы активности и сна (коэффициент силуэта = {bench['silhouette_score']})**")
                    cl_df = bench["clusters_df"].rename(columns={
                        "Средние_шаги": "Средние шаги",
                        "Средний_MVPA": "Активные мин./сут",
                        "Средний_сон": "Средний сон (мин)",
                        "Средняя_ЧСС_покоя": "Средний пульс покоя",
                        "Разброс_начала_сна_мин": "Разброс начала сна (мин)",
                    })
                    st.dataframe(cl_df, hide_index=True)

                    fig_cl = px.bar(
                        cl_df, x="Режим", y="Средние шаги", color="Режим",
                        text="Участников", title="Группы пользователей по уровню повседневной активности",
                        color_discrete_sequence=["#93CEBA", "#37B992", "#1B6B53"],
                    )
                    fig_cl.update_layout(
                        plot_bgcolor="#FFFFFF",
                        paper_bgcolor="#FFFFFF",
                        font=dict(color="#133A27"),
                        yaxis=dict(tickformat="d", gridcolor="#EDF3F0"),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_cl)
            else:
                st.info("Выберите источник и нажмите кнопку выше, чтобы рассчитать точность моделей.")
    finally:
        session.close()


# выбор экрана в зависимости от роли пользователя
current_user = get_user_session()
if not current_user:
    render_login()
else:
    with st.sidebar:
        st.markdown(f"**{current_user['full_name']}**")
        st.caption(f"Роль: {ROLE_RU.get(current_user['role'], current_user['role'])}")
        if st.button("Выйти из системы"):
            s = SessionLocal()
            log_event(s, current_user["user_id"], "LOGOUT", "")
            s.close()
            st.session_state["user"] = None
            st.rerun()
        st.divider()

    if current_user["role"] == "doctor":
        render_doctor_cabinet(current_user)
    elif current_user["role"] == "patient":
        render_patient_cabinet(current_user)
    else:
        render_admin_cabinet(current_user)