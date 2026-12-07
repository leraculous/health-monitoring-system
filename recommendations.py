import pandas as pd
from database import Recommendation, log_event

def generate_recommendations_for_patient(
    session,
    patient_id: int,
    df_pat: pd.DataFrame,
    forecasts: dict,
    hr_anomaly_streak: int = 0,
):
    # удаляем старые непроверенные черновики, но не трогаем уже обработанные врачом
    session.query(Recommendation).filter(
        Recommendation.patient_id == patient_id,
        Recommendation.status.in_(["pending", "doctor_alert"]),
    ).delete(synchronize_session=False)

    created = []
    if df_pat.empty or len(df_pat) < 5:
        session.commit()
        return created

    recent_7 = df_pat.sort_values("record_date").tail(7)

    # если ЧСС в покое выше +2 SD два дня подряд — советы по нагрузке не даем, только сигнал врачу
    hr_alert = hr_anomaly_streak >= 2
    if hr_alert:
        rec_hr = Recommendation(
            patient_id=patient_id,
            category="heart_rate",
            message_text=(
                "Зафиксирован устойчивый рост ЧСС в покое (более 2 стандартных отклонений "
                "от обычного уровня в течение 2 и более дней). Рекомендуется обратить внимание на приеме."
            ),
            trigger_reason=f"Повышение ЧСС в покое {hr_anomaly_streak} дн. подряд",
            status="doctor_alert",
        )
        session.add(rec_hr)
        created.append(rec_hr)

    # проверяем активность только если по ней реально есть данные
    avg_steps_7 = recent_7["steps_sum"].mean() if "steps_sum" in recent_7 else float("nan")
    base_steps = df_pat["steps_sum"].median() if "steps_sum" in df_pat else float("nan")
    weekly_mvpa = (
        recent_7["mvpa_minutes"].sum(min_count=1)
        if "mvpa_minutes" in recent_7
        else float("nan")
    )

    steps_drop = (
        pd.notna(avg_steps_7)
        and pd.notna(base_steps)
        and base_steps > 0
        and ((avg_steps_7 - base_steps) / base_steps < -0.20)
    )
    low_mvpa = pd.notna(weekly_mvpa) and (len(recent_7) >= 5) and (weekly_mvpa < 150)
    low_activity = (not hr_alert) and (steps_drop or low_mvpa)

    # проверяем сон (ориентир ВОЗ — от 7 часов / 420 минут)
    avg_sleep_7 = recent_7["total_asleep_minutes"].mean() if "total_asleep_minutes" in recent_7 else float("nan")
    pred_sleep = forecasts.get("sleep", [])
    low_sleep = (
        (pd.notna(avg_sleep_7) and avg_sleep_7 < 420)
        or (len(pred_sleep) > 0 and float(pd.Series(pred_sleep).mean()) < 420)
    )

    act_parts = []
    if pd.notna(avg_steps_7):
        act_parts.append(f"среднее {int(round(avg_steps_7))} шагов/сут")
    if pd.notna(weekly_mvpa):
        act_parts.append(f"MVPA {int(round(weekly_mvpa))} мин/нед")
    act_text = ", ".join(act_parts) if act_parts else "снижение активности"

    sleep_text = f"средний сон {int(round(avg_sleep_7))} мин" if pd.notna(avg_sleep_7) else "прогноз сна ниже 7 ч"

    if low_activity and low_sleep:
        rec = Recommendation(
            patient_id=patient_id,
            category="complex",
            message_text=(
                "За последнюю неделю снизилась повседневная активность и сократилась продолжительность сна "
                "(менее 7 часов). Постарайтесь наладить стабильное время отхода ко сну и плавно вернуться к привычным прогулкам."
            ),
            trigger_reason=f"Активность ({act_text}) и сон ({sleep_text})",
            status="pending",
        )
        session.add(rec)
        created.append(rec)
    elif low_activity:
        rec = Recommendation(
            patient_id=patient_id,
            category="activity",
            message_text=(
                "Уровень повседневной активности за последние дни ниже вашего обычного уровня "
                "или ориентира 150 минут умеренной нагрузки в неделю. Попробуйте постепенно увеличить время спокойной ходьбы."
            ),
            trigger_reason=f"Снижение активности ({act_text})",
            status="pending",
        )
        session.add(rec)
        created.append(rec)
    elif low_sleep:
        rec = Recommendation(
            patient_id=patient_id,
            category="sleep",
            message_text=(
                "Средняя продолжительность сна в последние дни ниже рекомендуемых 7 часов. "
                "Постарайтесь придерживаться более стабильного вечернего режима."
            ),
            trigger_reason=f"Недостаточная продолжительность сна ({sleep_text})",
            status="pending",
        )
        session.add(rec)
        created.append(rec)

    session.commit()
    return created


def moderate_recommendation(
    session,
    rec_id: int,
    doctor_id: int,
    new_status: str,
    new_text: str = None,
    doctor_comment: str = None,
):
    rec = session.query(Recommendation).filter_by(rec_id=rec_id).first()
    if not rec:
        return None
    rec.status = new_status
    rec.modified_by_doctor_id = doctor_id
    if new_text is not None and new_text.strip():
        rec.message_text = new_text.strip()
    if doctor_comment is not None:
        rec.doctor_comment = doctor_comment.strip()
    session.commit()
    log_event(session, doctor_id, f"RECOMMENDATION_{new_status.upper()}", f"Рекомендация №{rec_id}")
    return rec