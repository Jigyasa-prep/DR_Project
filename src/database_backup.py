
import sqlite3
from pathlib import Path

# Project database location
PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_DIR / "database"
DB_DIR.mkdir(exist_ok=True)

DB_PATH = DB_DIR / "retina_ai.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    # Create patients table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Safely add new columns to an existing database
    cursor.execute("PRAGMA table_info(patients)")
    existing_columns = [column[1] for column in cursor.fetchall()]

    if "contact" not in existing_columns:
        cursor.execute("""
            ALTER TABLE patients
            ADD COLUMN contact TEXT
        """)

    if "diabetes_history" not in existing_columns:
        cursor.execute("""
            ALTER TABLE patients
            ADD COLUMN diabetes_history TEXT NOT NULL
            DEFAULT 'Not specified'
        """)

    # Patient examination history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS examinations (
            examination_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            predicted_grade TEXT NOT NULL,
            probabilities TEXT NOT NULL,
            examined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id)
                REFERENCES patients(patient_id)
        )
    """)

    conn.commit()
    conn.close()


def add_patient(name, age, gender, contact, diabetes_history):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO patients
        (name, age, gender, contact, diabetes_history)
        VALUES (?, ?, ?, ?, ?)
    """, (name, age, gender, contact, diabetes_history))

    patient_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return patient_id


def get_all_patients():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            patient_id,
            name,
            age,
            gender,
            contact,
            diabetes_history,
            created_at
        FROM patients
        ORDER BY patient_id DESC
    """)

    patients = cursor.fetchall()

    conn.close()

    return patients

