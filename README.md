# AI-Driven Workflow Management

## Run
    pip install -r requirements.txt
    streamlit run app.py

## How it works
1. You enter a task and due date.
2. A Naive Bayes model (TF-IDF text features) predicts the category.
3. Rules on the deadline and urgent words set the priority.
4. The task is assigned to that category's team member and saved in SQLite.
5. You track it through To Do, In Progress and Done.

## Limitations
The training data is a small sample, so predictions can be wrong for unfamiliar wording.

## Future work
Login, larger training data, workload-based assignment, email reminders.
