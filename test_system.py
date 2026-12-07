import io
import os
from datetime import date, timedelta
import pandas as pd

# для автотестов используем временную БД, чтобы не трогать рабочую health_monitor.db
TEST_DB_FILE = "test_temp_vkr.db"
if os.path.exists(TEST_DB_FILE):
    os.remove(TEST_DB_FILE)
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_FILE}"

from database import (
    init_db, SessionLocal, User, PatientProfile, DataSource,
    DailyMetric, SelfReport, Recommendation, AuditLog,
    hash_password, verify_password, log_event
)
from etl import validate_row, import_zenodo_activity, import_generic_wearable_csv
from ml_engine import center_sleep_start_minute
from recommendations import generate_recommendations_for_patient, moderate_recommendation


def run_all_tests():
    results = []

    def check(test_id, req, title, condition, details=""):
        status = "Пройден" if condition else "ОШИБКА"
        results.append({"Тест": test_id, "Требование": req, "Проверка": title, "Статус": status, "Детали": details})
        assert condition, f"[{test_id}] Провал: {title} ({details})"

    # 1. Создание БД и проверка хеширования паролей
    init_db()
    h = hash_password("secret123")
    check(
        "Т-1", "ФТ-13, НФТ-1",
        "Хеширование паролей (PBKDF2) и проверка учетных записей",
        h != "secret123" and verify_password("secret123", h) and not verify_password("wrong", h),
        f"Длина хеша: {len(h)} симв.",
    )

    # 2. Проверка фильтрации неполных дней и выбросов
    c_low = validate_row(wear_min=500, steps=6000, sleep_min=420, resting_hr=65) == "low_wear"
    c_out1 = validate_row(wear_min=1400, steps=80918, sleep_min=420, resting_hr=65) == "outlier"
    c_out2 = validate_row(wear_min=1400, steps=8000, sleep_min=1375, resting_hr=65) == "outlier"
    c_out3 = validate_row(wear_min=1400, steps=8000, sleep_min=420, resting_hr=35) == "outlier"
    c_ok = validate_row(wear_min=1400, steps=8500, sleep_min=450, resting_hr=64) == "valid"
    check(
        "Т-2", "ФТ-2, НФТ-4",
        "Валидация ношения (<10 ч) и физиологических выбросов",
        all([c_low, c_out1, c_out2, c_out3, c_ok]),
        "Проверены low_wear, выбросы шагов/сна/ЧСС и valid",
    )

    # 3. Загрузка Zenodo CSV, замена пустых MVPA на 0 и защита от дублей
    sample_zenodo = io.StringIO(
        "user_id,date,active_fitbit__sum,steps__sum,steps__mvpa__sum,sleep__total_asleep_minutes,heart_rate__resting_heart_rate\n"
        "T001,2026-11-01,1400,7500,,440,66\n"
        "T001,2026-11-02,400,1200,,400,66\n"
        "T001,2026-11-03,1420,8200,30,450,65\n"
    )
    st1 = import_zenodo_activity(sample_zenodo)
    sample_zenodo.seek(0)
    import_zenodo_activity(sample_zenodo)

    sess = SessionLocal()
    cnt_metrics = sess.query(DailyMetric).count()
    m_day1 = sess.query(DailyMetric).filter_by(record_date=date(2026, 11, 1)).first()
    check(
        "Т-3", "ФТ-1, ФТ-3",
        "Импорт Zenodo CSV, замена NaN в MVPA на 0 и отсутствие дублей",
        st1["mvpa_zeros_filled"] == 1 and st1["low_wear"] == 1 and cnt_metrics == 3 and m_day1.mvpa_minutes == 0,
        f"Записей в БД: {cnt_metrics}, MVPA->0: {st1['mvpa_zeros_filled']}, low_wear: {st1['low_wear']}",
    )

    # 4. Подключение стороннего источника через универсальный адаптер
    sample_ext = io.StringIO(
        "participant_id,date,steps,sleep_minutes,resting_hr,mvpa_minutes\n"
        "G01,2026-11-01,9100,430,61,25\n"
        "G01,2026-11-02,8400,390,62,15\n"
    )
    st_ext = import_generic_wearable_csv(sample_ext, source_name="Тестовый источник (CSV)")
    check(
        "Т-4", "ФТ-1, НФТ-3",
        "Подключение стороннего CSV без изменения ядра системы",
        st_ext["loaded"] == 2 and sess.query(DataSource).filter_by(source_name="Тестовый источник (CSV)").first() is not None,
        f"Загружено строк: {st_ext['loaded']}",
    )

    # 5. Пересчет времени начала сна через полночь
    t_before_mid = center_sleep_start_minute(1410)  # 23:30 -> -30 мин
    t_after_mid = center_sleep_start_minute(20)     # 00:20 -> +20 мин
    check(
        "Т-5", "ФТ-2",
        "Пересчет времени начала сна через полночь",
        t_before_mid == -30.0 and t_after_mid == 20.0 and (t_after_mid - t_before_mid) == 50.0,
        "23:30 -> -30 мин, 00:20 -> +20 мин (разница 50 мин)",
    )

    # 6. Самооценка пациента, согласие 152-ФЗ и журнал событий
    prof = sess.query(PatientProfile).filter_by(external_code="T001").first()
    sess.add(SelfReport(patient_id=prof.patient_id, report_date=date(2026, 11, 3), day_rating="bad", fatigue_score=8, patient_comment="Усталость"))
    prof.consent_given = False
    sess.commit()
    log_event(sess, prof.user_id, "CONSENT_UPDATED", "Тестовый отзыв согласия")
    sr_ok = sess.query(SelfReport).filter_by(patient_id=prof.patient_id).count() == 1
    log_ok = sess.query(AuditLog).filter_by(action_type="CONSENT_UPDATED").count() == 1
    check(
        "Т-6", "ФТ-5, ФТ-14",
        "Сохранение самооценки, смена согласия 152-ФЗ и запись в аудит",
        sr_ok and log_ok and not prof.consent_given,
        "Записи в SELF_REPORTS и AUDIT_LOGS подтверждены",
    )

    # 7. Рекомендации, отключение врачом и защита при росте ЧСС покоя
    doc = sess.query(User).filter_by(role="doctor").first()
    dates_14 = [date(2026, 10, 15) + timedelta(days=i) for i in range(14)]
    df_sim = pd.DataFrame({
        "record_date": dates_14,
        "steps_sum": [9000] * 7 + [5000] * 7,
        "mvpa_minutes": [30] * 7 + [5] * 7,
        "total_asleep_minutes": [450] * 7 + [350] * 7,
        "resting_hr": [65] * 14,
    })
    recs = generate_recommendations_for_patient(sess, prof.patient_id, df_sim, {"sleep": [350]}, hr_anomaly_streak=0)
    rec_id = recs[0].rec_id
    moderate_recommendation(sess, rec_id, doc.user_id, "disabled", doctor_comment="Противопоказания")
    rec_after = sess.query(Recommendation).filter_by(rec_id=rec_id).first()

    recs_hr = generate_recommendations_for_patient(sess, prof.patient_id, df_sim, {"sleep": [450]}, hr_anomaly_streak=2)
    has_doctor_alert = any(r.status == "doctor_alert" for r in recs_hr)
    no_activity_push = not any(r.category in ("activity", "complex") and r.status == "pending" for r in recs_hr)

    check(
        "Т-7", "ФТ-12",
        "Генерация рекомендаций, отключение врачом и защита при скачке ЧСС",
        len(recs) >= 1 and rec_after.status == "disabled" and has_doctor_alert and no_activity_push,
        "Модерация -> disabled; при скачке ЧСС создается doctor_alert без советов по нагрузке",
    )

    sess.close()
    if os.path.exists(TEST_DB_FILE):
        os.remove(TEST_DB_FILE)

    print("\n=== РЕЗУЛЬТАТЫ АВТОМАТИЗИРОВАННОГО ТЕСТИРОВАНИЯ ===")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nИтого: {len(results)} из {len(results)} тестов пройдено успешно.")


if __name__ == "__main__":
    run_all_tests()