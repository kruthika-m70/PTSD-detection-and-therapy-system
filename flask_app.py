from flask import Flask, render_template, request, jsonify, session, send_file, redirect, url_for, flash
import json
import os
from datetime import datetime
import tempfile
from functools import wraps
import hashlib
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from ptsd_sentiment_pipeline import PTSDSentimentPipeline

app = Flask(__name__)
app.secret_key = 'ptsd_analysis_secret_key_2025'  # Change in production
pipeline = PTSDSentimentPipeline(n_sentiment_bins=23, use_flair=False)

# User database file
USERS_FILE = os.path.join(os.path.dirname(__file__), 'users.json')
# Analysis history file (stores per-user analysis data)
ANALYSIS_HISTORY_FILE = os.path.join(os.path.dirname(__file__), 'analysis_history.json')

# Default users (created on first run)
DEFAULT_USERS = {
    "admin": {
        "password": hashlib.sha256("admin123".encode()).hexdigest(),
        "role": "admin",
        "name": "Administrator",
        "email": "admin@ptsd-system.com",
        "created_at": "2025-01-01T00:00:00"
    },
    "user": {
        "password": hashlib.sha256("user123".encode()).hexdigest(),
        "role": "user",
        "name": "Demo User",
        "email": "user@ptsd-system.com",
        "created_at": "2025-01-01T00:00:00"
    }
}

def load_users():
    """Load users from JSON file"""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    else:
        save_users(DEFAULT_USERS)
        return DEFAULT_USERS

def save_users(users):
    """Save users to JSON file"""
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def load_analysis_history():
    """Load analysis history from JSON file"""
    if os.path.exists(ANALYSIS_HISTORY_FILE):
        with open(ANALYSIS_HISTORY_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_analysis_history(history):
    """Save analysis history to JSON file"""
    with open(ANALYSIS_HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

def add_user_analysis(username, analysis_data):
    """Add analysis result to user's history"""
    history = load_analysis_history()
    if username not in history:
        history[username] = []
    
    # Add timestamp and ID
    analysis_data['id'] = len(history[username]) + 1
    analysis_data['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    history[username].append(analysis_data)
    save_analysis_history(history)
    return analysis_data

def get_user_analysis_history(username):
    """Get analysis history for a specific user"""
    history = load_analysis_history()
    return history.get(username, [])

def get_all_analysis_history():
    """Get all analysis history (admin only)"""
    return load_analysis_history()

def hash_password(password):
    """Hash password using SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

def login_required(f):
    """Decorator to require login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    """Decorator to require admin role"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

# PTSD Suggestions and Recommendations
PTSD_SUGGESTIONS = {
    "ptsd_detected": {
        "title": "PTSD Indicators Detected - Recommendations",
        "severity": "high",
        "icon": "exclamation-triangle",
        "immediate_actions": [
            "Seek professional help from a licensed mental health provider immediately",
            "Contact a crisis helpline if you're having thoughts of self-harm (988 Suicide & Crisis Lifeline)",
            "Inform a trusted friend or family member about your situation",
            "Avoid isolation - try to maintain social connections"
        ],
        "treatment_options": [
            "Cognitive Processing Therapy (CPT) - helps you learn to modify unhelpful beliefs related to trauma",
            "Prolonged Exposure (PE) - gradually approaching trauma-related memories and situations",
            "Eye Movement Desensitization and Reprocessing (EMDR) - processing traumatic memories",
            "Medication options - SSRIs like sertraline or paroxetine may help"
        ],
        "self_care": [
            "Practice grounding techniques when experiencing flashbacks",
            "Maintain a regular sleep schedule and practice sleep hygiene",
            "Limit caffeine and alcohol consumption",
            "Exercise regularly - even a 30-minute walk can help",
            "Practice deep breathing or meditation daily"
        ],
        "resources": [
            {"name": "National PTSD Helpline", "contact": "1-800-273-8255"},
            {"name": "PTSD Foundation of America", "contact": "www.ptsdusa.org"},
            {"name": "Veterans Crisis Line", "contact": "1-800-273-8255, Press 1"},
            {"name": "SAMHSA Helpline", "contact": "1-800-662-4357"}
        ]
    },
    "no_ptsd": {
        "title": "No PTSD Indicators - Prevention & Wellness Tips",
        "severity": "low",
        "icon": "check-circle",
        "prevention_tips": [
            "Build and maintain strong social support networks",
            "Develop healthy coping mechanisms for stress",
            "Practice mindfulness and relaxation techniques regularly",
            "Maintain a healthy lifestyle with regular exercise and proper nutrition"
        ],
        "mental_wellness": [
            "Regular check-ins with yourself about your emotional state",
            "Keep a journal to process daily experiences and emotions",
            "Set healthy boundaries in relationships and work",
            "Prioritize quality sleep (7-9 hours per night)",
            "Engage in activities that bring you joy and fulfillment"
        ],
        "when_to_seek_help": [
            "If you experience a traumatic event, don't hesitate to talk to someone",
            "If stress or anxiety interferes with daily functioning",
            "If you notice changes in sleep patterns or appetite lasting more than 2 weeks",
            "If you feel persistently sad, hopeless, or disconnected"
        ],
        "resources": [
            {"name": "Mental Health America", "contact": "www.mhanational.org"},
            {"name": "Psychology Today Therapist Finder", "contact": "www.psychologytoday.com/us/therapists"},
            {"name": "NAMI Helpline", "contact": "1-800-950-6264"}
        ]
    }
}

# Sample texts for different scenarios
SAMPLE_TEXTS = {
    "positive_recovery": "Hi there. How are you today? Let's begin our conversation. I feel hopeful today and things are getting better. I've been sleeping well and enjoying time with my friends. The therapy sessions have been really helpful. I'm learning to cope with my feelings in a healthy way. I feel more in control of my life now. I'm looking forward to the future and making positive changes.",
    
    "mild_symptoms": "Hello. Good morning. How's the weather? Can you hear me okay? Sometimes I have trouble sleeping and I worry about things. I get a bit anxious in crowded places but I manage okay. I've been having some stressful dreams lately. Work has been challenging but I'm trying to stay positive. I think talking about things helps me feel better.",
    
    "severe_symptoms": "Hi. Yes, I can hear you. Let's start. I have nightmares almost every night and can't stop thinking about what happened. I feel constantly on edge and jumpy. I avoid places that remind me of the incident. I feel numb and detached from everyone around me. Sleep is impossible and I wake up in cold sweats. The memories keep flooding back and I can't make them stop.",
    
    "mixed_emotions": "Good afternoon. Thank you for meeting with me. Some days are better than others. I have moments where I feel hopeful and then suddenly I'm overwhelmed with sadness. The flashbacks come and go unpredictably. I'm trying to rebuild my life but it's challenging. Support from family helps but I still struggle with trust. I'm working on healing but it's a slow process.",
    
    "neutral_baseline": "Hello, how are you? I went to the store yesterday and bought some groceries. The weather has been nice lately. I've been reading a good book and watching some movies. Work is going fine and I had lunch with a colleague. I'm planning to visit my family this weekend. Life is pretty routine and predictable right now."
}

def save_analysis_to_history(analysis_data):
    """Save analysis to user's persistent history"""
    username = session.get('username')
    if not username:
        return
    
    # Add to user's persistent history
    add_user_analysis(username, analysis_data.copy())
    
    # Also keep in session for quick access
    if 'analysis_history' not in session:
        session['analysis_history'] = []
    
    # Add timestamp and ID
    analysis_data['timestamp'] = datetime.now().isoformat()
    analysis_data['id'] = len(session['analysis_history']) + 1
    
    session['analysis_history'].append(analysis_data)
    if len(session['analysis_history']) > 10:
        session['analysis_history'] = session['analysis_history'][-10:]
    
    session.modified = True

def create_pdf_report(analysis_data):
    """Create PDF report of analysis"""
    buffer = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
    doc = SimpleDocTemplate(buffer.name, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=30,
        textColor=colors.darkblue
    )
    story.append(Paragraph("PTSD Detection Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Timestamp
    story.append(Paragraph(f"<b>Analysis Date:</b> {analysis_data.get('timestamp', 'N/A')}", styles['Normal']))
    story.append(Spacer(1, 12))
    
    # Input text preview
    text_preview = analysis_data.get('input_text', '')[:200] + ('...' if len(analysis_data.get('input_text', '')) > 200 else '')
    story.append(Paragraph("<b>Input Text Preview:</b>", styles['Heading2']))
    story.append(Paragraph(text_preview, styles['Normal']))
    story.append(Spacer(1, 12))
    
    # Results
    story.append(Paragraph("<b>Analysis Results:</b>", styles['Heading2']))
    
    # PTSD Prediction
    ptsd_data = [
        ['Metric', 'Value'],
        ['PTSD Prediction', analysis_data.get('prediction', 'N/A')],
        ['Confidence', analysis_data.get('probability', 'N/A')],
        ['Model Used', analysis_data.get('model_name', 'N/A')]
    ]
    
    ptsd_table = Table(ptsd_data)
    ptsd_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(ptsd_table)
    story.append(Spacer(1, 12))
    
    # Sentiment Analysis
    sentiment = analysis_data.get('overall_sentiment', {})
    sentiment_data = [
        ['Sentiment Metric', 'Value'],
        ['Overall Label', sentiment.get('label', 'N/A')],
        ['Positive Proportion', f"{sentiment.get('pos', 0):.3f}"],
        ['Neutral Proportion', f"{sentiment.get('neu', 0):.3f}"],
        ['Negative Proportion', f"{sentiment.get('neg', 0):.3f}"]
    ]
    
    sentiment_table = Table(sentiment_data)
    sentiment_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(sentiment_table)
    story.append(Spacer(1, 12))
    
    # Key Features
    features = analysis_data.get('features', {})
    if features:
        story.append(Paragraph("<b>Key Features:</b>", styles['Heading2']))
        for key, value in features.items():
            story.append(Paragraph(f"• {key.replace('_', ' ').title()}: {value:.3f}", styles['Normal']))
    
    doc.build(story)
    return buffer.name


# ==================== Authentication Routes ====================

@app.route("/login", methods=["GET", "POST"])
def login():
    """Login page and authentication"""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        
        users = load_users()
        
        if username in users and users[username]["password"] == hash_password(password):
            session["logged_in"] = True
            session["username"] = username
            session["role"] = users[username]["role"]
            flash(f"Welcome back, {username}!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid username or password", "danger")
    
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    """User registration page"""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        
        # Validation
        if not username or not password:
            flash("Username and password are required", "danger")
        elif len(username) < 3:
            flash("Username must be at least 3 characters", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters", "danger")
        elif password != confirm_password:
            flash("Passwords do not match", "danger")
        else:
            users = load_users()
            if username in users:
                flash("Username already exists", "danger")
            else:
                users[username] = {
                    "password": hash_password(password),
                    "role": "user"
                }
                save_users(users)
                flash("Registration successful! Please log in.", "success")
                return redirect(url_for("login"))
    
    return render_template("register.html")


@app.route("/logout")
def logout():
    """Logout and clear session"""
    username = session.get("username", "User")
    session.clear()
    flash(f"Goodbye, {username}! You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/admin")
@admin_required
def admin_dashboard():
    """Admin dashboard - only accessible to admins"""
    users = load_users()
    user_list = [{"username": u, "role": users[u]["role"]} for u in users]
    
    # Get all analysis history for admin view
    all_history = get_all_analysis_history()
    
    # Calculate stats
    total_analyses = sum(len(analyses) for analyses in all_history.values())
    ptsd_detected = sum(
        1 for analyses in all_history.values() 
        for a in analyses if a.get('prediction') == 'PTSD'
    )
    
    return render_template(
        "admin.html", 
        users=user_list, 
        all_history=all_history,
        total_analyses=total_analyses,
        ptsd_detected=ptsd_detected
    )


@app.route("/admin/delete_user/<username>", methods=["POST"])
@admin_required
def delete_user(username):
    """Delete a user (admin only)"""
    if username == session.get("username"):
        flash("You cannot delete your own account!", "danger")
    else:
        users = load_users()
        if username in users:
            del users[username]
            save_users(users)
            flash(f"User '{username}' has been deleted.", "success")
        else:
            flash("User not found.", "danger")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/toggle_role/<username>", methods=["POST"])
@admin_required
def toggle_role(username):
    """Toggle user role between admin and user"""
    if username == session.get("username"):
        flash("You cannot change your own role!", "danger")
    else:
        users = load_users()
        if username in users:
            current_role = users[username]["role"]
            users[username]["role"] = "admin" if current_role == "user" else "user"
            save_users(users)
            flash(f"User '{username}' is now a {users[username]['role']}.", "success")
        else:
            flash("User not found.", "danger")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/user_history/<username>")
@admin_required
def view_user_history(username):
    """View a specific user's analysis history (admin only)"""
    users = load_users()
    if username not in users:
        flash("User not found.", "danger")
        return redirect(url_for("admin_dashboard"))
    
    user_history = get_user_analysis_history(username)
    return render_template(
        "user_history.html",
        target_username=username,
        history=user_history
    )


@app.route("/admin/clear_history/<username>", methods=["POST"])
@admin_required
def clear_user_history(username):
    """Clear a user's analysis history (admin only)"""
    history = load_analysis_history()
    if username in history:
        del history[username]
        save_analysis_history(history)
        flash(f"Analysis history for '{username}' has been cleared.", "success")
    else:
        flash("No history found for this user.", "warning")
    return redirect(url_for("admin_dashboard"))


# ==================== User Dashboard Route ====================

@app.route("/dashboard")
@login_required
def user_dashboard():
    """User dashboard - shows user's own analysis history"""
    username = session.get('username')
    user_history = get_user_analysis_history(username)
    
    # Calculate user stats
    total_analyses = len(user_history)
    ptsd_detected = sum(1 for a in user_history if a.get('prediction') == 'PTSD')
    
    return render_template(
        "user_dashboard.html",
        history=user_history,
        total_analyses=total_analyses,
        ptsd_detected=ptsd_detected
    )


# ==================== Main Application Routes ====================

@app.route("/")
def root():
    """Root route - redirect to login if not logged in, otherwise to home"""
    if session.get("logged_in"):
        return redirect(url_for("index"))
    return redirect(url_for("login"))


@app.route("/home")
@login_required
def index():
    return render_template("index.html")


@app.route("/about")
@login_required
def about():
    return render_template("about.html")


@app.route("/therapy")
@login_required
def therapy():
    """AR/VR Therapy page"""
    return render_template("therapy.html")


@app.route("/launch-therapy")
@login_required
def launch_therapy():
    """Redirect to the AR-VR Therapy application"""
    mode = request.args.get('mode', 'ar')
    # The AR-VR therapy app runs on port 5173 (Vite default)
    return redirect(f"http://127.0.0.1:5173?mode={mode}")


@app.route("/samples")
@login_required
def get_samples():
    """API endpoint to get sample texts"""
    return jsonify(SAMPLE_TEXTS)


@app.route("/history")
@login_required
def get_history():
    """API endpoint to get analysis history for current user"""
    username = session.get('username')
    return jsonify(get_user_analysis_history(username))


@app.route("/demo", methods=["GET", "POST"])
@login_required
def demo():
    if request.method == "POST":
        # Handle file upload
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '' and file.filename.endswith('.txt'):
                text = file.read().decode('utf-8')
            else:
                text = request.form.get("input_text", "")
        else:
            text = request.form.get("input_text", "")
        
        model_name = request.form.get("model_name", "Super Learner")
        res = pipeline.predict_ptsd(text, model_name=model_name)
        chart = pipeline.sentiment_distribution_plot_png(text)
        overall = pipeline.overall_sentiment(text)
        
        # Save to history
        analysis_data = {
            'input_text': text,
            'prediction': res.prediction,
            'probability': f"{res.ptsd_probability:.3f}",
            'model_name': res.model_name,
            'features': res.features,
            'overall_sentiment': overall,
        }
        save_analysis_to_history(analysis_data)
        
        # Get appropriate suggestions based on prediction
        suggestions = PTSD_SUGGESTIONS['ptsd_detected'] if res.prediction == 'PTSD' else PTSD_SUGGESTIONS['no_ptsd']
        
        return render_template(
            "demo.html",
            input_text=text,
            prediction=res.prediction,
            probability=f"{res.ptsd_probability:.3f}",
            model_name=res.model_name,
            features=res.features,
            chart_data=chart,
            overall_sentiment=overall,
            sample_texts=SAMPLE_TEXTS,
            suggestions=suggestions,
        )
    else:
        default_text = SAMPLE_TEXTS['mild_symptoms']
        chart = pipeline.sentiment_distribution_plot_png(default_text)
        res = pipeline.predict_ptsd(default_text)
        overall = pipeline.overall_sentiment(default_text)
        
        # Get appropriate suggestions based on prediction
        suggestions = PTSD_SUGGESTIONS['ptsd_detected'] if res.prediction == 'PTSD' else PTSD_SUGGESTIONS['no_ptsd']
        
        return render_template(
            "demo.html",
            input_text=default_text,
            prediction=res.prediction,
            probability=f"{res.ptsd_probability:.3f}",
            model_name=res.model_name,
            features=res.features,
            chart_data=chart,
            overall_sentiment=overall,
            sample_texts=SAMPLE_TEXTS,
            suggestions=suggestions,
        )


@app.route("/export/<format>", methods=["POST"])
def export_results(format):
    """Export analysis results in JSON or PDF format"""
    data = request.get_json()
    
    if format == 'json':
        # Create JSON file
        buffer = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json')
        json.dump(data, buffer, indent=2)
        buffer.close()
        return send_file(buffer.name, as_attachment=True, download_name='ptsd_analysis.json')
    
    elif format == 'pdf':
        # Create PDF file
        pdf_path = create_pdf_report(data)
        return send_file(pdf_path, as_attachment=True, download_name='ptsd_analysis.pdf')
    
    return jsonify({'error': 'Invalid format'}), 400


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True) or {}
    text = data.get("text", "")
    model_name = data.get("model", "Super Learner")
    res = pipeline.predict_ptsd(text, model_name=model_name)
    overall = pipeline.overall_sentiment(text)
    return jsonify(
        prediction=res.prediction,
        ptsd_probability=res.ptsd_probability,
        model_name=res.model_name,
        features=res.features,
        overall_sentiment=overall,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
