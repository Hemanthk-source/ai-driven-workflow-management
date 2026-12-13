"""AI-Driven Workflow Management: a simple Streamlit project.
Run with:  streamlit run app.py
"""
import sqlite3
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DB = "workflow.db"
TEAM = {"Development": "Asha", "Testing": "Ravi", "Design": "Meena", "Support": "Imran"}
STATUSES = ["To Do", "In Progress", "Done"]

# Small sample training data. Add more lines to improve predictions.
TRAINING = {
    "Development": ["build login api", "add new feature", "write database code",
                    "implement payment module", "develop backend service", "create rest endpoint"],
    "Testing": ["test the login page", "write unit tests", "verify bug fix",
                "run regression testing", "check quality of release", "prepare test cases"],
    "Design": ["design home page", "create logo", "make ui mockup",
               "improve layout and colors", "draw wireframe", "design dashboard screen"],
    "Support": ["customer cannot log in", "reply to client email", "reset user password",
                "resolve user complaint", "help customer with invoice", "server is down for user"],
}


@st.cache_resource
def train_model():
    texts = [t for items in TRAINING.values() for t in items]
    labels = [label for label, items in TRAINING.items() for _ in items]
    model = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.3))
    return model.fit(texts, labels)


def predict_priority(title, due):
    """Rule-based priority from deadline and urgent words."""
    days = (due - date.today()).days
    urgent = any(w in title.lower() for w in ("urgent", "asap", "down", "crash", "critical"))
    if urgent or days <= 1:
        return "High"
    return "Medium" if days <= 5 else "Low"


def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS tasks(
        id INTEGER PRIMARY KEY, title TEXT, category TEXT, assignee TEXT,
        priority TEXT, due TEXT, status TEXT)""")
    return con


def run(sql, args=()):
    con = db()
    with con:
        con.execute(sql, args)
    con.close()


def load():
    con = db()
    df = pd.read_sql("SELECT * FROM tasks", con)
    con.close()
    return df


st.set_page_config(page_title="AI Workflow Manager", layout="wide")
st.title("AI-Driven Workflow Management")
model = train_model()

with st.form("new_task", clear_on_submit=True):
    title = st.text_input("Task description")
    due = st.date_input("Due date", date.today() + timedelta(days=7), min_value=date.today())
    if st.form_submit_button("Add task"):
        if title.strip():
            category = model.predict([title])[0]
            priority = predict_priority(title, due)
            run("INSERT INTO tasks(title,category,assignee,priority,due,status) VALUES(?,?,?,?,?,?)",
                (title.strip(), category, TEAM[category], priority, due.isoformat(), "To Do"))
            st.success(f"Added: {category}, {priority} priority, assigned to {TEAM[category]}")
        else:
            st.error("Enter a task description.")

tasks = load()
if tasks.empty:
    st.info("No tasks yet. Add your first task above.")
    st.stop()

a, b, c = st.columns(3)
open_tasks = tasks[tasks.status != "Done"]
a.metric("Total tasks", len(tasks))
b.metric("Open tasks", len(open_tasks))
c.metric("Overdue", int((open_tasks.due < date.today().isoformat()).sum()))

for column, status in zip(st.columns(3), STATUSES):
    column.subheader(status)
    group = tasks[tasks.status == status].copy()
    group["rank"] = group.priority.map({"High": 0, "Medium": 1, "Low": 2})
    for t in group.sort_values(["rank", "due"]).itertuples():
        with column.container(border=True):
            st.write(t.title)
            st.caption(f"{t.category} | {t.assignee} | {t.priority} | due {t.due}")
            new = st.selectbox("Status", STATUSES, STATUSES.index(status), key=f"s{t.id}")
            if new != status:
                run("UPDATE tasks SET status=? WHERE id=?", (new, t.id))
                st.rerun()
            if st.button("Delete", key=f"d{t.id}"):
                run("DELETE FROM tasks WHERE id=?", (t.id,))
                st.rerun()

st.subheader("Open tasks per team member")
if not open_tasks.empty:
    st.bar_chart(open_tasks.assignee.value_counts())
