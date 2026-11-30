import streamlit as st
import sqlite3
import hashlib
import hmac
from pathlib import Path

# Library	Main purpose
# sqlite3	Store and retrieve user details
# hashlib	Convert passwords into hashes
# hmac	Safely compare password hashes

DB_PATH = Path("users.db")

st.set_page_config(page_title="Mobile Price Analysis Login", page_icon="🔐")
st.title("Mobile Price Analysis — Login and Session Demo")
st.write("A simple local demonstration of database-backed user accounts and Streamlit sessions.")

def connect_db():
    return sqlite3.connect(DB_PATH)

def hash_password(password):
    # Demo password hashing. For production, use a password-hashing library such as bcrypt/Argon2.
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def create_table():
    with connect_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL
            )
        """)

def register_user(username, password):
    try:
        with connect_db() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, hash_password(password))
            )
        return True
    except sqlite3.IntegrityError:
        return False

def verify_user(username, password):
    with connect_db() as conn:
        result = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?",
            (username,)
        ).fetchone()
    return result is not None and hmac.compare_digest(result[0], hash_password(password))

create_table()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

if st.session_state.logged_in:
    st.success(f"Logged in as {st.session_state.username}")
    st.write("This login state is stored in Streamlit's session state for this browser session.")
    st.info("You can now connect this page to your Mobile Price prediction app.")
    if st.button("Log out"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()
else:
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login"):
            if verify_user(username.strip(), password):
                st.session_state.logged_in = True
                st.session_state.username = username.strip()
                st.rerun()
            else:
                st.error("Incorrect username or password.")

    with tab_register:
        new_username = st.text_input("Choose username", key="new_username")
        new_password = st.text_input("Choose password", type="password", key="new_password")
        if st.button("Create account"):
            if not new_username.strip() or len(new_password) < 6:
                st.warning("Enter a username and a password with at least 6 characters.")
            elif register_user(new_username.strip(), new_password):
                st.success("Account created. You can now log in.")
            else:
                st.error("That username already exists.")

st.caption("Learning demo only: this uses SQLite and SHA-256 for simplicity, not OAuth/JWT. Do not use this password scheme for a production service.")
