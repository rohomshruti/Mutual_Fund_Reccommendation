import os
from flask import Flask, render_template, request
import joblib
import pandas as pd
import sqlite3
from datetime import datetime

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "mutual_fund_recommender.pkl")
model = joblib.load(MODEL_PATH)
funds_df = pd.read_csv("funds.csv")

DB = "data.db"

def init_db():
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS recommendations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        income INTEGER,
        risk TEXT,
        horizon INTEGER,
        recommended TEXT,
        created_at TEXT
    )
    ''')
    conn.commit()
    conn.close()

init_db()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    name = request.form.get("name", "User")
    age = int(request.form.get("age"))
    income = int(request.form.get("income"))
    risk = request.form.get("risk")
    horizon = int(request.form.get("horizon"))

    X = pd.DataFrame([{"age": age, "income": income, "risk": risk, "horizon": horizon}])
    proba = model.predict_proba(X)[0]
    classes = model.classes_

    cat_probs = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
    top3 = cat_probs[:3]

    results = []
    for cat, p in top3:
        row = funds_df[funds_df["category"] == cat].sample(1).iloc[0].to_dict()
        results.append({
            "category": cat,
            "prob": round(float(p), 4),
            "fund_name": row["fund_name"],
            "description": row["description"]
        })

    conn = sqlite3.connect(DB)
    c = conn.cursor()
    rec_text = "; ".join([f"{r['fund_name']}({r['category']}):{r['prob']}" for r in results])
    c.execute('''
        INSERT INTO recommendations (name, age, income, risk, horizon, recommended, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (name, age, income, risk, horizon, rec_text, datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()

    labels = [r["fund_name"] for r in results]
    probs = [r["prob"] for r in results]

    return render_template("result.html", name=name, results=results, labels=labels, probs=probs)

@app.route("/history")
def history():
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query("SELECT * FROM recommendations ORDER BY id DESC LIMIT 50", conn)
    conn.close()
    return render_template("history.html", rows=df.to_dict(orient="records"))

if __name__ == "__main__":
    app.run(debug=True)
