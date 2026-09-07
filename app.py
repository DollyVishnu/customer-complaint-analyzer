from flask import Flask, render_template, request, Response, redirect
import joblib
import re
import sqlite3
import csv
import io
from datetime import datetime

app = Flask(__name__)


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_db():

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint TEXT NOT NULL,
            category TEXT,
            sentiment TEXT,
            urgency TEXT,
            summary TEXT,
            response TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


# ============================================================
# LOAD ML MODEL
# ============================================================

MODEL_PATH = "model/complaint_model.pkl"

model = joblib.load(MODEL_PATH)


# ============================================================
# SENTIMENT ANALYSIS
# ============================================================

def analyze_sentiment(text):

    text = text.lower()

    negative_phrases = [
        "money was deducted",
        "money deducted",
        "payment was deducted",
        "not received",
        "not placed",
        "not working",
        "did not work",
        "failed",
        "failure",
        "problem",
        "issue",
        "worst",
        "terrible",
        "bad",
        "poor",
        "angry",
        "disappointed",
        "unhappy",
        "frustrated",
        "refund",
        "complaint",
        "wrong",
        "unable",
        "error",
        "delay",
        "damaged",
        "missing",
        "stolen",
        "hacked"
    ]

    positive_phrases = [
        "thank you",
        "thanks",
        "great",
        "excellent",
        "good service",
        "happy",
        "satisfied",
        "helpful",
        "quick response",
        "resolved"
    ]

    negative_score = sum(
        1 for phrase in negative_phrases
        if phrase in text
    )

    positive_score = sum(
        1 for phrase in positive_phrases
        if phrase in text
    )

    if negative_score > positive_score:
        return "Negative"

    elif positive_score > negative_score:
        return "Positive"

    return "Neutral"


# ============================================================
# URGENCY ANALYSIS
# ============================================================

def analyze_urgency(text):

    text = text.lower()

    high_words = [
        "urgent",
        "immediately",
        "emergency",
        "critical",
        "fraud",
        "hacked",
        "stolen",
        "money deducted",
        "account blocked",
        "payment failed",
        "security issue"
    ]

    medium_words = [
        "problem",
        "issue",
        "failed",
        "failure",
        "delay",
        "unable",
        "error",
        "refund",
        "damaged",
        "not received"
    ]

    high_score = sum(
        1 for word in high_words
        if word in text
    )

    medium_score = sum(
        1 for word in medium_words
        if word in text
    )

    if high_score > 0:
        return "High"

    elif medium_score > 0:
        return "Medium"

    return "Low"


# ============================================================
# SUMMARY GENERATION
# ============================================================

def generate_summary(text):

    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    if len(text) <= 150:
        return text

    return text[:147] + "..."


# ============================================================
# SUGGESTED RESPONSE
# ============================================================

def generate_response(category):

    category = str(category).lower()

    if "refund" in category:

        return (
            "We apologize for the inconvenience. "
            "Your refund request has been noted. "
            "Please provide your transaction or order details "
            "so we can verify the payment and assist you with the refund."
        )

    elif "payment" in category:

        return (
            "We apologize for the payment-related issue. "
            "Please provide your transaction details so our team "
            "can verify the payment and assist you."
        )

    elif "delivery" in category:

        return (
            "We apologize for the delivery inconvenience. "
            "Please provide your order details so we can check "
            "the delivery status and assist you."
        )

    elif "product" in category:

        return (
            "We are sorry that you experienced an issue with the product. "
            "Please provide your order details so we can investigate "
            "the issue and assist you further."
        )

    elif "account" in category:

        return (
            "We are sorry for the account-related issue. "
            "Please provide the necessary account details so "
            "our support team can assist you securely."
        )

    elif "technical" in category:

        return (
            "We apologize for the technical issue. "
            "Please provide more details about the problem so "
            "our technical team can investigate and assist you."
        )

    elif "security" in category:

        return (
            "We take security concerns seriously. "
            "Please contact our support team immediately so "
            "we can help secure your account."
        )

    elif "service" in category or "support" in category:

        return (
            "We apologize for the inconvenience. "
            "Our support team will review your concern and "
            "assist you as soon as possible."
        )

    else:

        return (
            "We apologize for the inconvenience. "
            "Thank you for contacting us. Our support team "
            "will review your concern and assist you further."
        )


# ============================================================
# COMPLETE COMPLAINT ANALYSIS
# ============================================================

def analyze_complaint(complaint):

    category = model.predict([complaint])[0]

    sentiment = analyze_sentiment(complaint)

    urgency = analyze_urgency(complaint)

    summary = generate_summary(complaint)

    response = generate_response(category)

    return (
        category,
        sentiment,
        urgency,
        summary,
        response
    )


# ============================================================
# HOME / ANALYZER
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    complaint = ""

    category = ""
    sentiment = ""
    urgency = ""
    summary = ""
    response = ""

    if request.method == "POST":

        complaint = request.form.get(
            "complaint",
            ""
        ).strip()

        if complaint:

            (
                category,
                sentiment,
                urgency,
                summary,
                response
            ) = analyze_complaint(complaint)

            # Save complaint

            conn = sqlite3.connect("complaints.db")
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO complaints
                (
                    complaint,
                    category,
                    sentiment,
                    urgency,
                    summary,
                    response,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (

                complaint,
                category,
                sentiment,
                urgency,
                summary,
                response,
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

            ))

            conn.commit()
            conn.close()

    return render_template(
        "index.html",
        complaint=complaint,
        category=category,
        sentiment=sentiment,
        urgency=urgency,
        summary=summary,
        response=response
    )


# ============================================================
# COMPLAINT HISTORY
# ============================================================

@app.route("/history")
def history():

    search = request.args.get(
        "search",
        ""
    ).strip()

    category = request.args.get(
        "category",
        ""
    ).strip()

    sentiment = request.args.get(
        "sentiment",
        ""
    ).strip()

    urgency = request.args.get(
        "urgency",
        ""
    ).strip()

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM complaints
        WHERE 1=1
    """

    params = []

    # Search

    if search:

        query += """
            AND (
                complaint LIKE ?
                OR category LIKE ?
                OR summary LIKE ?
            )
        """

        search_value = f"%{search}%"

        params.extend([
            search_value,
            search_value,
            search_value
        ])

    # Category filter

    if category:

        query += """
            AND category = ?
        """

        params.append(category)

    # Sentiment filter

    if sentiment:

        query += """
            AND sentiment = ?
        """

        params.append(sentiment)

    # Urgency filter

    if urgency:

        query += """
            AND urgency = ?
        """

        params.append(urgency)

    query += """
        ORDER BY id DESC
    """

    cursor.execute(
        query,
        params
    )

    complaints = cursor.fetchall()

    # Categories

    cursor.execute("""
        SELECT DISTINCT category
        FROM complaints
        WHERE category IS NOT NULL
        ORDER BY category
    """)

    categories = [
        row[0]
        for row in cursor.fetchall()
    ]

    conn.close()

    return render_template(
        "history.html",

        complaints=complaints,

        categories=categories,

        search=search,

        selected_category=category,

        selected_sentiment=sentiment,

        selected_urgency=urgency
    )


# ============================================================
# DELETE SINGLE COMPLAINT
# ============================================================

@app.route(
    "/delete/<int:complaint_id>",
    methods=["POST"]
)
def delete_complaint(complaint_id):

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM complaints WHERE id = ?",
        (complaint_id,)
    )

    conn.commit()
    conn.close()

    return redirect("/history")


# ============================================================
# CLEAR ALL HISTORY
# ============================================================

@app.route(
    "/clear-history",
    methods=["POST"]
)
def clear_history():

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM complaints"
    )

    conn.commit()
    conn.close()

    return redirect("/history")


# ============================================================
# DOWNLOAD CSV
# ============================================================

@app.route("/download")
def download_history():

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            complaint,
            category,
            sentiment,
            urgency,
            summary,
            response,
            created_at
        FROM complaints
        ORDER BY id DESC
    """)

    complaints = cursor.fetchall()

    conn.close()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Complaint",
        "Category",
        "Sentiment",
        "Urgency",
        "Summary",
        "Suggested Response",
        "Created At"
    ])

    writer.writerows(complaints)

    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=complaint_history.csv"
        }
    )


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/dashboard")
def dashboard():

    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()

    # Total

    cursor.execute("""
        SELECT COUNT(*)
        FROM complaints
    """)

    total = cursor.fetchone()[0]

    # Sentiment

    cursor.execute("""
        SELECT sentiment, COUNT(*)
        FROM complaints
        GROUP BY sentiment
    """)

    sentiment_data = cursor.fetchall()

    sentiment_counts = {
        "Negative": 0,
        "Positive": 0,
        "Neutral": 0
    }

    for sentiment, count in sentiment_data:

        if sentiment in sentiment_counts:

            sentiment_counts[sentiment] = count

    # Urgency

    cursor.execute("""
        SELECT urgency, COUNT(*)
        FROM complaints
        GROUP BY urgency
    """)

    urgency_data = cursor.fetchall()

    urgency_counts = {
        "High": 0,
        "Medium": 0,
        "Low": 0
    }

    for urgency, count in urgency_data:

        if urgency in urgency_counts:

            urgency_counts[urgency] = count

    # Categories

    cursor.execute("""
        SELECT category, COUNT(*)
        FROM complaints
        GROUP BY category
        ORDER BY COUNT(*) DESC
    """)

    category_data = cursor.fetchall()

    conn.close()

    # Chart data

    category_labels = [
        category
        for category, count in category_data
    ]

    category_values = [
        count
        for category, count in category_data
    ]

    sentiment_labels = [
        "Negative",
        "Positive",
        "Neutral"
    ]

    sentiment_values = [
        sentiment_counts["Negative"],
        sentiment_counts["Positive"],
        sentiment_counts["Neutral"]
    ]

    urgency_labels = [
        "High",
        "Medium",
        "Low"
    ]

    urgency_values = [
        urgency_counts["High"],
        urgency_counts["Medium"],
        urgency_counts["Low"]
    ]

    return render_template(
        "dashboard.html",

        total=total,

        sentiment_counts=sentiment_counts,

        urgency_counts=urgency_counts,

        category_data=category_data,

        category_labels=category_labels,
        category_values=category_values,

        sentiment_labels=sentiment_labels,
        sentiment_values=sentiment_values,

        urgency_labels=urgency_labels,
        urgency_values=urgency_values
    )


# ============================================================
# INITIALIZE DATABASE
# ============================================================

init_db()


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )