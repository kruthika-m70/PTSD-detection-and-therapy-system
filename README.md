# PTSD Detection & AR/VR Therapy System

A comprehensive mental health support system combining AI-powered PTSD detection with immersive AR/VR therapeutic environments.

## Features

### 🧠 PTSD Detection
- **Text Analysis**: Analyze interviews, conversations, or personal narratives
- **Multi-model Ensemble**: RandomForest, GradientBoosting, LinearSVC, LDA
- **Super Learner**: Stacking meta-learner for improved accuracy
- **Sentiment Analysis**: VADER and TextBlob sentiment extraction
- **Personalized Suggestions**: Get recommendations based on analysis results

### 🌍 AR/VR Therapy
- **VR Environments**: 6 immersive therapeutic environments
  - 🌲 Forest Meditation
  - 🌧️ Rainy Atmosphere
  - 🐕 Animal Companions
  - 🏫 School Environment
  - ⚽ Sports Playground
  - 🚗 City Experience
- **AR Filters**: Face-tracking therapeutic filters
  - 🫁 Guided Breathing Exercises
  - 📊 SUDS Tracking
  - 🧘 Mindfulness Prompts
  - 📝 Session Logging

## Quick Start

### Option 1: Using Batch Files (Windows)
```
1. Double-click setup_ptsd_app.bat (first time only)
2. Double-click start_ptsd_app.bat to launch
```

### Option 2: Manual Setup
```powershell
# Navigate to the PTSD folder
cd "C:\Users\Admin\Desktop\PTSD X DS\PTSD"

# Create virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install Python dependencies
pip install -r requirements.txt

# Start the Flask app
python flask_app.py
```

### Starting AR/VR Therapy App
```powershell
# In a new terminal, navigate to AR-VR THERAPY folder
cd "C:\Users\Admin\Desktop\PTSD X DS\PTSD\AR-VR THERAPY"

# Install Node.js dependencies (first time only)
npm install

# Start the Vite dev server
npm run dev
```

## Access the Application

- **Main Dashboard**: http://127.0.0.1:5000
- **Demo Page**: http://127.0.0.1:5000/demo
- **AR/VR Therapy**: http://127.0.0.1:5000/therapy
- **VR Therapy Direct**: http://127.0.0.1:5173?mode=vr
- **AR Filters Direct**: http://127.0.0.1:5173?mode=ar

## Project Structure

```
PTSD/
├── flask_app.py              # Main Flask application
├── ptsd_sentiment_pipeline.py # ML pipeline for PTSD detection
├── requirements.txt          # Python dependencies
├── templates/                # HTML templates
│   ├── index.html           # Home page
│   ├── demo.html            # Analysis demo page
│   ├── therapy.html         # AR/VR Therapy page
│   └── about.html           # About page
├── datasets/                 # Training datasets
├── AR-VR THERAPY/           # AR/VR Therapy React app
│   ├── src/
│   │   ├── App.jsx
│   │   └── components/
│   │       ├── VREnvironment.jsx
│   │       ├── VRTherapySelector.jsx
│   │       ├── ARScene.jsx
│   │       └── ...
│   └── package.json
├── setup_ptsd_app.bat       # Setup script
├── start_ptsd_app.bat       # Start script
└── quick_start.bat          # Quick launch script
```

## System Requirements

- Python 3.8+
- Node.js 16+ (for AR/VR Therapy)
- Modern browser (Chrome/Edge recommended)
- Webcam (for AR features)

## Technologies Used

- **Backend**: Flask, scikit-learn, NLTK, VADER, TextBlob
- **Frontend**: Bootstrap 5, Font Awesome
- **AR/VR**: React, Vite, Three.js, MediaPipe FaceMesh

## Disclaimer

This application is for research and educational purposes only. It is not a medical diagnostic tool. If you or someone you know is experiencing mental health issues, please consult a qualified healthcare professional.

## Support Resources

- National PTSD Helpline: 1-800-273-8255
- Veterans Crisis Line: 1-800-273-8255 (Press 1)
- SAMHSA Helpline: 1-800-662-4357