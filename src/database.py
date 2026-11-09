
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

# ==================================================
# DOCTOR AUTHENTICATION FUNCTIONS
# ==================================================

import hashlib
import secrets
import hmac


def create_users_table():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT DEFAULT 'doctor',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        310000
    ).hex()

    return password_hash, salt


def register_doctor(name, email, password):

    create_users_table()

    name = name.strip()
    email = email.strip().lower()

    if not name or not email or not password:
        return False, "Please fill all required fields."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    password_hash, salt = hash_password(password)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute("""
            INSERT INTO users (
                name,
                email,
                password_hash,
                salt,
                role
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            name,
            email,
            password_hash,
            salt,
            "doctor"
        ))

        conn.commit()

        return True, "Doctor registration successful!"

    except Exception as error:

        if "UNIQUE constraint failed" in str(error):
            return False, "This email is already registered."

        return False, f"Registration failed: {error}"

    finally:
        conn.close()


def login_doctor(email, password):

    create_users_table()

    email = email.strip().lower()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            user_id,
            name,
            email,
            password_hash,
            salt,
            role
        FROM users
        WHERE email = ?
    """, (email,))

    user = cursor.fetchone()
    conn.close()

    if user is None:
        return None

    user_id, name, email, stored_hash, salt, role = user

    entered_hash, _ = hash_password(password, salt)

    if not hmac.compare_digest(
        entered_hash,
        stored_hash
    ):
        return None

    return {
        "user_id": user_id,
        "name": name,
        "email": email,
        "role": role
    }

