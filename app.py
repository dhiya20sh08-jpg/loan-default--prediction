import base64, json
from datetime import datetime
import joblib, pandas as pd
from flask import Flask, request, render_template_string

B = joblib.load("models/best_model.pkl")
M = json.load(open("outputs/metrics.json"))
LOW, HIGH = 0.30, 0.60
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Loan Default Prediction</title>
<link rel=stylesheet href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css">
<nav class="navbar navbar-dark bg-primary px-3"><b class=navbar-brand>Intelligent Loan Default Prediction System</b>
<span><a class="text-white me-3" href=/>Predict</a><a class="text-white me-3" href=/batch>Batch</a>
<a class=text-white href=/performance>Performance</a></span></nav>
<main class="container py-4">{{ body|safe }}
<p class="text-muted small mt-4">Educational prototype. Estimates must not be the sole basis for any lending decision.
Risk tiers are illustrative.</p></main>"""

def page(body, **kw):
    return render_template_string(PAGE, body=render_template_string(body, **kw))

def tier(p):
    return "Low" if p < LOW else "Medium" if p < HIGH else "High"

def prob(df):
    return B["pipeline"].predict_proba(df[B["columns"]])[:, 1]

def factors(row):
    """Change in probability when each value is replaced by the training median."""
    base = prob(row)[0]
    out = [(c, base - prob(row.assign(**{c: v}))[0]) for c, v in B["medians"].items()]
    return sorted([x for x in out if x[1] > 0.001], key=lambda x: -x[1])[:5]

@app.route("/", methods=["GET", "POST"])
def predict():
    result, error = None, None
    if request.method == "POST":
        try:
            row = pd.DataFrame([{c: float(request.form[c]) for c in B["columns"]}])
            if not row.apply(lambda s: s.between(0, 1e12)).all().all():
                raise ValueError
            for c in ["has_smartphone", "has_wallet"]:
                if c in row:
                    row[c] = row[c].astype(int)
            p = float(prob(row)[0])
            result = dict(p=p, tier=tier(p), factors=factors(row), time=f"{datetime.now():%d-%m-%Y %H:%M}")
        except (ValueError, KeyError):
            error = "Fill every field with a valid non-negative number."
    return page("""<h3>Single prediction</h3>{% if error %}<div class="alert alert-danger">{{error}}</div>{% endif %}
{% if r %}<div class="alert alert-info"><h4>{{'Likely to Default' if r.p>=0.5 else 'Not Likely to Default'}}</h4>
Default {{'%.1f'|format(r.p*100)}}% | No default {{'%.1f'|format(100-r.p*100)}}% | {{r.tier}} risk | {{r.time}}
<ul>{% for n,d in r.factors %}<li>{{n}} raises the estimate by {{'%.1f'|format(d*100)}} points</li>{% endfor %}</ul></div>{% endif %}
<form method=post class="row g-3">{% for c in cols %}<div class=col-md-4><label class=form-label>{{c}}</label>
<input class=form-control name="{{c}}" type=number step=any min=0 required></div>{% endfor %}
<div class=col-12><button class="btn btn-primary">Predict</button></div></form>""",
        cols=B["columns"], r=result, error=error)

@app.route("/batch", methods=["GET", "POST"])
def batch():
    table = link = error = counts = None
    if request.method == "POST":
        try:
            f = request.files["file"]
            if not f.filename.lower().endswith(".csv"):
                raise ValueError("Upload a .csv file.")
            df = pd.read_csv(f)
            missing = set(B["columns"]) - set(df.columns)
            if missing or df.empty:
                raise ValueError(f"File is empty or missing columns: {sorted(missing)}")
            out = df[B["columns"]].apply(pd.to_numeric, errors="raise")
            p = prob(out)
            out = out.assign(default_probability=p.round(4), risk=[tier(v) for v in p],
                             prediction=["Default" if v >= 0.5 else "No Default" for v in p])
            table = out.head(200).to_html(classes="table table-sm table-striped", index=False)
            link = base64.b64encode(out.to_csv(index=False).encode()).decode()
            counts = dict(total=len(out), **out["prediction"].value_counts(), **out["risk"].value_counts())
        except Exception as e:
            error = str(e)
    return page("""<h3>Batch prediction</h3>{% if error %}<div class="alert alert-danger">{{error}}</div>{% endif %}
<form method=post enctype=multipart/form-data><input type=file name=file accept=.csv required class="form-control mb-2">
<button class="btn btn-primary">Predict all</button></form>
{% if counts %}<p class=mt-3>{% for k,v in counts.items() %}<span class="badge bg-primary me-1">{{k}}: {{v}}</span>{% endfor %}</p>
<a download=predictions.csv href="data:text/csv;base64,{{link}}">Download CSV</a>
<div class=table-responsive>{{table|safe}}</div>{% endif %}""", table=table, link=link, error=error, counts=counts)

@app.route("/performance")
def performance():
    t = pd.DataFrame(M["models"]).T.round(4).to_html(classes="table table-striped")
    return page("<h3>Model performance</h3><p>Best model: <b>{{b}}</b></p><div class=table-responsive>{{t|safe}}</div>",
                b=M["best"], t=t)

if __name__ == "__main__":
    app.run()
