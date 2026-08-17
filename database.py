import sqlite3
import os
from datetime import datetime, timedelta
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "student_app.db")

def get_connection(timeout=30.0):
    """Returns a SQLite connection object with row factory set and WAL mode enabled."""
    conn = sqlite3.connect(DB_PATH, timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
    except sqlite3.OperationalError:
        pass
    return conn

def init_db():
    """Initializes SQLite database schema and inserts seed data if empty."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        
        # 1. To-Do List Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            category TEXT NOT NULL,
            hours_allocated REAL DEFAULT 1.0,
            sample_papers_target INTEGER DEFAULT 0,
            due_date TEXT NOT NULL,
            completed INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # 2. Performance Tracking Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS performance_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_date TEXT UNIQUE NOT NULL,
            hours_studied REAL NOT NULL,
            previous_scores REAL NOT NULL,
            extracurricular TEXT NOT NULL,
            sleep_hours REAL NOT NULL,
            sample_papers INTEGER NOT NULL,
            actual_score REAL,
            predicted_score REAL,
            notes TEXT
        )
        """)
        
        # 3. Reminders Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT NOT NULL,
            is_active INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        conn.commit()
        
        # Seed data if database is brand new or clean performance logs
        cursor.execute("SELECT COUNT(*) FROM todos")
        count = cursor.fetchone()[0]
        if count == 0:
            seed_sample_data(conn)
        
        # Clean up any duplicate logs or outdated seed records
        clean_duplicate_performance_logs(conn)
    finally:
        conn.close()

def clean_duplicate_performance_logs(conn):
    """Deletes duplicate performance entries and ensures clean unique daily history."""
    cursor = conn.cursor()
    today = datetime.now().date()
    
    # Check if we have duplicates or outdated mock entries
    sample_logs = [
        (str(today - timedelta(days=8)), 5.5, 72.0, "Yes", 6.5, 2, 65.0, 64.8, "Initial diagnostic test & revision"),
        (str(today - timedelta(days=7)), 6.0, 74.0, "No", 7.0, 3, 70.0, 69.5, "Formula review & problem sets"),
        (str(today - timedelta(days=6)), 6.5, 75.0, "Yes", 7.0, 2, 68.0, 67.4, "Consistent revision day"),
        (str(today - timedelta(days=5)), 8.0, 78.0, "No", 8.0, 4, 76.0, 75.8, "Practiced extra papers"),
        (str(today - timedelta(days=4)), 4.0, 76.0, "Yes", 5.5, 1, 61.0, 62.1, "Felt tired, lower study hours"),
        (str(today - timedelta(days=3)), 7.0, 80.0, "No", 7.5, 5, 78.0, 77.9, "High focus session"),
        (str(today - timedelta(days=2)), 9.0, 82.0, "Yes", 8.0, 6, 85.0, 84.6, "Great mock test score"),
        (str(today - timedelta(days=1)), 5.0, 84.0, "No", 6.5, 3, 72.0, 73.2, "Moderate practice session"),
        (str(today), 7.0, 85.0, "Yes", 7.5, 4, None, 79.5, "Logged today's planned metrics"),
    ]
    
    # Check if 2026-08-06 and 2026-08-08 have duplicate notes
    cursor.execute("SELECT COUNT(*) FROM performance_logs WHERE notes = 'Consistent revision day'")
    duplicate_count = cursor.fetchone()[0]
    if duplicate_count > 1:
        cursor.execute("DELETE FROM performance_logs")
        cursor.executemany("""
        INSERT INTO performance_logs 
        (log_date, hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_logs)
        conn.commit()

def seed_sample_data(conn):
    """Populates clean initial demonstration data for Viva & testing."""
    cursor = conn.cursor()
    today = datetime.now().date()
    
    # Seed To-Dos across history & active dates
    sample_todos = [
        ("Complete Physics Kinematics Notes", "Study Session", 3.5, 0, str(today - timedelta(days=5)), 1),
        ("Solve 4 Chemistry Mock Sample Papers", "Practice Papers", 4.0, 4, str(today - timedelta(days=4)), 1),
        ("Maintain 8 Hours Recovery Sleep Goal", "Sleep & Wellness", 8.0, 0, str(today - timedelta(days=3)), 1),
        ("Solve 5 Math Mock Question Papers", "Practice Papers", 5.0, 5, str(today - timedelta(days=2)), 1),
        ("Revise Organic Chemistry Mechanisms", "Study Session", 3.0, 0, str(today - timedelta(days=1)), 1),
        ("Solve 2 Sample Math Question Papers", "Practice Papers", 3.0, 2, str(today), 0),
        ("Revise Physics Mechanics Chapter", "Study Session", 4.0, 0, str(today), 1),
        ("Maintain 7.5 Hours Sleep Goal", "Sleep & Wellness", 7.5, 0, str(today), 1),
        ("Participate in Debate Club Practice", "Extracurricular", 2.0, 0, str(today), 0),
        ("Practice 3 Chemistry Past Papers", "Practice Papers", 2.5, 3, str(today + timedelta(days=1)), 0),
        ("Prepare Computer Science Practical Code", "Study Session", 3.0, 0, str(today + timedelta(days=2)), 0),
    ]
    cursor.executemany("""
    INSERT OR IGNORE INTO todos (task, category, hours_allocated, sample_papers_target, due_date, completed)
    VALUES (?, ?, ?, ?, ?, ?)
    """, sample_todos)
    
    # Seed Unique Historical Performance Logs (Last 9 days)
    sample_logs = [
        (str(today - timedelta(days=8)), 5.5, 72.0, "Yes", 6.5, 2, 65.0, 64.8, "Initial diagnostic test & revision"),
        (str(today - timedelta(days=7)), 6.0, 74.0, "No", 7.0, 3, 70.0, 69.5, "Formula review & problem sets"),
        (str(today - timedelta(days=6)), 6.5, 75.0, "Yes", 7.0, 2, 68.0, 67.4, "Consistent revision day"),
        (str(today - timedelta(days=5)), 8.0, 78.0, "No", 8.0, 4, 76.0, 75.8, "Practiced extra papers"),
        (str(today - timedelta(days=4)), 4.0, 76.0, "Yes", 5.5, 1, 61.0, 62.1, "Felt tired, lower study hours"),
        (str(today - timedelta(days=3)), 7.0, 80.0, "No", 7.5, 5, 78.0, 77.9, "High focus session"),
        (str(today - timedelta(days=2)), 9.0, 82.0, "Yes", 8.0, 6, 85.0, 84.6, "Great mock test score"),
        (str(today - timedelta(days=1)), 5.0, 84.0, "No", 6.5, 3, 72.0, 73.2, "Moderate practice session"),
        (str(today), 7.0, 85.0, "Yes", 7.5, 4, None, 79.5, "Logged today's planned metrics"),
    ]
    cursor.executemany("""
    INSERT OR REPLACE INTO performance_logs 
    (log_date, hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, sample_logs)
    
    # Seed Reminders
    sample_reminders = [
        ("Sleep Deficit Warning", "Health", "Log at least 7 hours of sleep to ensure optimal memory retention.", 1),
        ("Practice Target Alert", "Goal", "Target at least 4 sample papers this week to improve predicted performance index.", 1),
        ("Upcoming Exam Prep", "Info", "Regularly log actual test scores to evaluate ML Model residual accuracy.", 1),
    ]
    cursor.executemany("""
    INSERT OR IGNORE INTO reminders (title, alert_type, message, is_active)
    VALUES (?, ?, ?, ?)
    """, sample_reminders)
    
    conn.commit()

def reset_performance_logs():
    """Forces a complete clean reset of historical performance logs."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        today = datetime.now().date()
        sample_logs = [
            (str(today - timedelta(days=8)), 5.5, 72.0, "Yes", 6.5, 2, 65.0, 64.8, "Initial diagnostic test & revision"),
            (str(today - timedelta(days=7)), 6.0, 74.0, "No", 7.0, 3, 70.0, 69.5, "Formula review & problem sets"),
            (str(today - timedelta(days=6)), 6.5, 75.0, "Yes", 7.0, 2, 68.0, 67.4, "Consistent revision day"),
            (str(today - timedelta(days=5)), 8.0, 78.0, "No", 8.0, 4, 76.0, 75.8, "Practiced extra papers"),
            (str(today - timedelta(days=4)), 4.0, 76.0, "Yes", 5.5, 1, 61.0, 62.1, "Felt tired, lower study hours"),
            (str(today - timedelta(days=3)), 7.0, 80.0, "No", 7.5, 5, 78.0, 77.9, "High focus session"),
            (str(today - timedelta(days=2)), 9.0, 82.0, "Yes", 8.0, 6, 85.0, 84.6, "Great mock test score"),
            (str(today - timedelta(days=1)), 5.0, 84.0, "No", 6.5, 3, 72.0, 73.2, "Moderate practice session"),
            (str(today), 7.0, 85.0, "Yes", 7.5, 4, None, 79.5, "Logged today's planned metrics"),
        ]
        cursor.execute("DELETE FROM performance_logs")
        cursor.executemany("""
        INSERT INTO performance_logs 
        (log_date, hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_logs)
        conn.commit()
    finally:
        conn.close()

def reset_todos():
    """Forces a complete clean reset of historical and active to-do list items."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        today = datetime.now().date()
        sample_todos = [
            ("Complete Physics Kinematics Notes", "Study Session", 3.5, 0, str(today - timedelta(days=5)), 1),
            ("Solve 4 Chemistry Mock Sample Papers", "Practice Papers", 4.0, 4, str(today - timedelta(days=4)), 1),
            ("Maintain 8 Hours Recovery Sleep Goal", "Sleep & Wellness", 8.0, 0, str(today - timedelta(days=3)), 1),
            ("Solve 5 Math Mock Question Papers", "Practice Papers", 5.0, 5, str(today - timedelta(days=2)), 1),
            ("Revise Organic Chemistry Mechanisms", "Study Session", 3.0, 0, str(today - timedelta(days=1)), 1),
            ("Solve 2 Sample Math Question Papers", "Practice Papers", 3.0, 2, str(today), 0),
            ("Revise Physics Mechanics Chapter", "Study Session", 4.0, 0, str(today), 1),
            ("Maintain 7.5 Hours Sleep Goal", "Sleep & Wellness", 7.5, 0, str(today), 1),
            ("Participate in Debate Club Practice", "Extracurricular", 2.0, 0, str(today), 0),
            ("Practice 3 Chemistry Past Papers", "Practice Papers", 2.5, 3, str(today + timedelta(days=1)), 0),
            ("Prepare Computer Science Practical Code", "Study Session", 3.0, 0, str(today + timedelta(days=2)), 0),
        ]
        cursor.execute("DELETE FROM todos")
        cursor.executemany("""
        INSERT INTO todos (task, category, hours_allocated, sample_papers_target, due_date, completed)
        VALUES (?, ?, ?, ?, ?, ?)
        """, sample_todos)
        conn.commit()
    finally:
        conn.close()

# --- CRUD Operations ---

# To-Do Operations
def get_all_todos():
    conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM todos ORDER BY completed ASC, id DESC", conn)
        return df
    finally:
        conn.close()

def add_todo(task, category, hours_allocated, sample_papers_target, due_date):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO todos (task, category, hours_allocated, sample_papers_target, due_date)
        VALUES (?, ?, ?, ?, ?)
        """, (task, category, hours_allocated, sample_papers_target, str(due_date)))
        conn.commit()
    finally:
        conn.close()

def toggle_todo_status(todo_id, current_status):
    new_status = 0 if current_status == 1 else 1
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("UPDATE todos SET completed = ? WHERE id = ?", (new_status, todo_id))
        conn.commit()
    finally:
        conn.close()

def delete_todo(todo_id):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
        conn.commit()
    finally:
        conn.close()

# Performance Log Operations
def get_all_performance_logs():
    conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM performance_logs ORDER BY log_date ASC", conn)
        return df
    finally:
        conn.close()

def save_performance_log(log_date, hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes=""):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO performance_logs 
        (log_date, hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(log_date) DO UPDATE SET
            hours_studied=excluded.hours_studied,
            previous_scores=excluded.previous_scores,
            extracurricular=excluded.extracurricular,
            sleep_hours=excluded.sleep_hours,
            sample_papers=excluded.sample_papers,
            actual_score=excluded.actual_score,
            predicted_score=excluded.predicted_score,
            notes=excluded.notes
        """, (str(log_date), hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers, actual_score, predicted_score, notes))
        conn.commit()
    finally:
        conn.close()

def delete_performance_log(log_id):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM performance_logs WHERE id = ?", (log_id,))
        conn.commit()
    finally:
        conn.close()

# Reminder Operations
def get_all_reminders():
    conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM reminders WHERE is_active = 1 ORDER BY id DESC", conn)
        return df
    finally:
        conn.close()

def add_reminder(title, alert_type, message):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO reminders (title, alert_type, message)
        VALUES (?, ?, ?)
        """, (title, alert_type, message))
        conn.commit()
    finally:
        conn.close()

def dismiss_reminder(reminder_id):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("UPDATE reminders SET is_active = 0 WHERE id = ?", (reminder_id,))
        conn.commit()
    finally:
        conn.close()

