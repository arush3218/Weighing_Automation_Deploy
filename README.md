**Deployment Link : https://weighing-automation.onrender.com**
 
 
 # Zone-Wise Survey Weighting Automation (Flask)

A Flask web application for RIM (Random Iterative Method) survey weighting with:

- Zone-wise or single weighting strategy
- Multiple independent weight columns
- Preset/config save and load
- CSV/XLSX export for weighted output
- Deploy-ready setup for Render free tier

---

## Quick Start (Local)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
flask --app flask_app run --debug
```

Open: http://127.0.0.1:5000

Alternative run command:

```bash
python flask_app.py
```

---

## Flask App Flow

### Step 1: Upload Data
- Upload CSV, XLSX, or XLS
- App stores dataset in a session-scoped server state

### Step 2: Configure Zones (Optional)
- Choose single weighting or zone-wise weighting
- Select a zone column when using zone-wise mode

### Step 3: Add Weight Columns
- Name each weight column
- Select variables for that step
- Provide target JSON (percentages)
- Use "Load Current Distribution Template" to auto-fill current distributions
- Optionally load a larger target library JSON and auto-fill only selected variables

### Step 4: Apply Weighting
- Generates each configured weight column independently
- Uses the original data for every step

### Step 5: Validate and Export
- Inspect weighted vs target percentages
- Download CSV or XLSX

---

## Target JSON Examples (Percentages)

Single weighting:

```json
{
  "Gender": {"Male": 50, "Female": 50},
  "AgeGroup": {"18-25": 30, "26-40": 40, "41+": 30}
}
```

Zone-wise weighting:

```json
{
  "North": {
    "Gender": {"Male": 48, "Female": 52}
  },
  "South": {
    "Gender": {"Male": 55, "Female": 45}
  }
}
```

---

## Weighting Logic

The weighting engine remains `weightipy` and follows the same core approach:

```python
scheme = wp.scheme_from_dict(targets_dict)
weighted_df = wp.weight_dataframe(df=df_part, scheme=scheme, weight_column="Weight_Name")
```

For zone-wise mode, each zone is weighted independently and concatenated back.

---

## Deployment (Render Free Tier)

This repo includes `render.yaml` and `wsgi.py`.

### Render setup
1. Push this project to GitHub.
2. In Render, create a new Web Service from that repo.
3. Use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn wsgi:app`
4. Add environment variable:
   - `FLASK_SECRET_KEY` = a long random string

Render will then build and deploy the app.

---

## Netlify Note

Netlify is ideal for static frontends and serverless functions, but not a straightforward host for a persistent Flask web app. For this Python backend, Render (or Railway/Fly.io) is the practical free-tier path.

---

## Project Structure

```text
Weighing_Automation-main/
├── flask_app.py                  # Main Flask application
├── wsgi.py                       # Gunicorn entrypoint
├── render.yaml                   # Render deployment config
├── templates/
│   ├── base.html
│   ├── upload.html
│   ├── zones.html
│   ├── configure.html
│   ├── apply.html
│   └── results.html
├── static/
│   └── styles.css                # UI styles
├── requirements.txt
└── README.md
```
