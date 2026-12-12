import os
import hashlib
import hmac
from datetime import datetime, date
from sqlalchemy import (
    create_engine, event, Column, Integer, String, Float, Boolean, Date,
    DateTime, Text, ForeignKey, UniqueConstraint, CheckConstraint
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# по умолчанию локальный файл SQLite, но через DATABASE_URL легко переключиться на PostgreSQL
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///health_monitor.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)

# включаем проверку внешних ключей в SQLite на уровне каждого соединения
if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def hash_password(password: str, salt: bytes = None) -> str:
    # пароли храним в виде соленого хеша PBKDF2-HMAC-SHA256
    if salt is None:
        salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, dk_hex = stored_hash.split("$")
        salt = bytes.fromhex(salt_hex)
        expected = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000).hex()
        return hmac.compare_digest(expected, dk_hex)
    except Exception:
        return False


class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    login = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(16), nullable=False)  # patient, doctor или admin
    full_name = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class PatientProfile(Base):
    __tablename__ = "patient_profiles"

    patient_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), unique=True, nullable=False)
    doctor_id = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    external_code = Column(String(32), unique=True, nullable=False, index=True)
    participant_group = Column(String(64), default="Участник")
    consent_given = Column(Boolean, default=True, nullable=False)
    consent_date = Column(Date, default=date.today)
    recommendations_enabled = Column(Boolean, default=True, nullable=False)
    custom_step_goal = Column(Integer, default=8000)
    custom_sleep_goal_min = Column(Integer, default=420)

    user = relationship("User", foreign_keys=[user_id])
    doctor = relationship("User", foreign_keys=[doctor_id])


class DataSource(Base):
    __tablename__ = "data_sources"

    source_id = Column(Integer, primary_key=True, autoincrement=True)
    source_name = Column(String(64), unique=True, nullable=False)
    device_category = Column(String(32), default="consumer", nullable=False)
    description = Column(String(256), default="")


class DailyMetric(Base):
    __tablename__ = "daily_metrics"
    __table_args__ = (
        UniqueConstraint("patient_id", "source_id", "record_date", name="uq_patient_source_date"),
        CheckConstraint("quality_flag IN ('valid', 'low_wear', 'outlier')", name="chk_quality_flag"),
    )

    metric_id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.patient_id"), nullable=False, index=True)
    source_id = Column(Integer, ForeignKey("data_sources.source_id"), nullable=False)
    record_date = Column(Date, nullable=False, index=True)

    wear_minutes = Column(Integer, nullable=True)
    hr_valid_minutes = Column(Integer, nullable=True)

    steps_sum = Column(Integer, nullable=True)
    mvpa_minutes = Column(Integer, nullable=True)
    light_activity_minutes = Column(Integer, nullable=True)
    sedentary_minutes = Column(Integer, nullable=True)

    resting_hr = Column(Float, nullable=True)
    mean_hr = Column(Float, nullable=True)
    min_hr = Column(Float, nullable=True)
    max_hr = Column(Float, nullable=True)
    asleep_mean_hr = Column(Float, nullable=True)
    awake_mean_hr = Column(Float, nullable=True)

    total_asleep_minutes = Column(Integer, nullable=True)
    main_asleep_minutes = Column(Integer, nullable=True)
    main_in_bed_minutes = Column(Integer, nullable=True)
    sleep_efficiency = Column(Float, nullable=True)
    sleep_start_minute = Column(Integer, nullable=True)

    quality_flag = Column(String(16), nullable=False, default="valid")


class SelfReport(Base):
    __tablename__ = "self_reports"
    __table_args__ = (
        UniqueConstraint("patient_id", "report_date", name="uq_self_report_date"),
    )

    report_id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.patient_id"), nullable=False, index=True)
    report_date = Column(Date, nullable=False)
    day_rating = Column(String(32), nullable=True)
    activity_difficulty = Column(String(64), nullable=True)
    fatigue_score = Column(Integer, nullable=True)
    patient_comment = Column(Text, default="")
    submitted_at = Column(DateTime, default=datetime.utcnow)


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    analysis_id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.patient_id"), nullable=False, index=True)
    target_date = Column(Date, nullable=False, index=True)
    metric_name = Column(String(32), nullable=False)
    baseline_value = Column(Float, nullable=True)
    predicted_value = Column(Float, nullable=True)
    deviation_pct = Column(Float, nullable=True)
    is_anomaly = Column(Boolean, default=False)
    activity_cluster = Column(String(64), nullable=True)
    model_name = Column(String(128), nullable=True)


class Recommendation(Base):
    __tablename__ = "recommendations"

    rec_id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.patient_id"), nullable=False, index=True)
    modified_by_doctor_id = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    category = Column(String(32), nullable=False)
    message_text = Column(Text, nullable=False)
    trigger_reason = Column(String(256), default="")
    status = Column(String(16), default="pending", nullable=False)
    doctor_comment = Column(Text, default="")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    action_type = Column(String(64), nullable=False)
    event_time = Column(DateTime, default=datetime.utcnow)
    details = Column(String(256), default="")


def log_event(session, user_id, action_type: str, details: str = ""):
    session.add(AuditLog(user_id=user_id, action_type=action_type, details=details[:250]))
    session.commit()


def init_db():
    # создаем таблицы и базовые учетные записи при первом запуске
    Base.metadata.create_all(bind=engine)
    session = SessionLocal()
    try:
        if not session.query(User).filter_by(login="admin").first():
            session.add(User(
                login="admin",
                password_hash=hash_password("admin123"),
                role="admin",
                full_name="Администратор системы",
            ))
        if not session.query(User).filter_by(login="doctor").first():
            session.add(User(
                login="doctor",
                password_hash=hash_password("doctor123"),
                role="doctor",
                full_name="Врач ООО «МДЦ»",
            ))
        if not session.query(DataSource).filter_by(source_name="Fitbit (Zenodo 8018238)").first():
            session.add(DataSource(
                source_name="Fitbit (Zenodo 8018238)",
                device_category="consumer",
                description="Основной открытый набор данных (Fitbit)",
            ))
        session.commit()
    finally:
        session.close()


if __name__ == "__main__":
    init_db()
    print("База данных успешно инициализирована:", DATABASE_URL)