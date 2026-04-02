import io
import json
import os
import shutil
import uuid
from pathlib import Path

import pandas as pd
import weightipy as wp
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, session, url_for

TARGET_TOLERANCE = 0.01
VALIDATION_TOLERANCE_PERCENT = 2.0

BASE_DIR = Path(__file__).resolve().parent
STATE_DIR = BASE_DIR / ".flask_state"
SESSIONS_DIR = STATE_DIR / "sessions"
PRESET_FILE = STATE_DIR / "saved_weighting_presets.json"

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "change-this-in-production")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

PAGE_ENDPOINTS = {
    "upload_page",
    "zones_page",
    "configure_page",
    "apply_page",
    "results_page",
}


def deep_copy(value):
    return json.loads(json.dumps(value))


def read_json_file(path, default):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def write_json_file(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def get_session_id():
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def get_session_dir():
    session_dir = SESSIONS_DIR / get_session_id()
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def state_path():
    return get_session_dir() / "state.json"


def raw_df_path():
    return get_session_dir() / "raw.pkl"


def weighted_df_path():
    return get_session_dir() / "weighted.pkl"


def default_state():
    return {
        "zone_column": None,
        "weighting_strategy": "single",
        "weighting_steps": [],
        "history": [[]],
        "history_idx": 0,
    }


def load_state():
    state = read_json_file(state_path(), default_state())
    defaults = default_state()
    for key, value in defaults.items():
        if key not in state:
            state[key] = deep_copy(value)

    if not isinstance(state.get("history"), list) or not state["history"]:
        state["history"] = [deep_copy(state.get("weighting_steps", []))]
        state["history_idx"] = 0

    if state.get("history_idx", 0) >= len(state["history"]):
        state["history_idx"] = len(state["history"]) - 1

    return state


def save_state(state):
    write_json_file(state_path(), state)


def load_dataframe(kind):
    path = raw_df_path() if kind == "raw" else weighted_df_path()
    if not path.exists():
        return None
    return pd.read_pickle(path)


def save_dataframe(kind, df):
    path = raw_df_path() if kind == "raw" else weighted_df_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def clear_weighted_dataframe():
    path = weighted_df_path()
    if path.exists():
        path.unlink()


def save_history_snapshot(state):
    history = state.get("history", [])
    idx = state.get("history_idx", -1)

    history = history[: idx + 1]
    history.append(deep_copy(state.get("weighting_steps", [])))

    state["history"] = history
    state["history_idx"] = len(history) - 1


def undo_state(state):
    if state.get("history_idx", 0) > 0:
        state["history_idx"] -= 1
        state["weighting_steps"] = deep_copy(state["history"][state["history_idx"]])


def redo_state(state):
    if state.get("history_idx", 0) < len(state.get("history", [])) - 1:
        state["history_idx"] += 1
        state["weighting_steps"] = deep_copy(state["history"][state["history_idx"]])


def load_presets():
    raw_presets = read_json_file(PRESET_FILE, {})
    if not isinstance(raw_presets, dict):
        return {}

    normalized = {}
    for name, payload in raw_presets.items():
        if isinstance(payload, list):
            normalized[name] = {
                "version": 1,
                "zone_column": None,
                "weighting_steps": payload,
            }
        elif isinstance(payload, dict) and isinstance(payload.get("weighting_steps"), list):
            normalized[name] = {
                "version": payload.get("version", 1),
                "zone_column": payload.get("zone_column"),
                "weighting_steps": payload.get("weighting_steps", []),
            }

    return normalized


def persist_presets(presets):
    write_json_file(PRESET_FILE, presets)


def build_config_payload(state):
    return {
        "version": 1,
        "zone_column": state.get("zone_column"),
        "weighting_steps": deep_copy(state.get("weighting_steps", [])),
    }


def parse_config_payload(payload):
    if isinstance(payload, list):
        return payload, None, False

    if isinstance(payload, dict):
        weighting_steps = payload.get("weighting_steps")
        if isinstance(weighting_steps, list):
            return weighting_steps, payload.get("zone_column"), True

    raise ValueError("Invalid configuration structure")


def convert_percentage_targets_to_proportions(obj):
    if isinstance(obj, dict):
        return {str(k): convert_percentage_targets_to_proportions(v) for k, v in obj.items()}

    if isinstance(obj, bool):
        raise ValueError("Boolean values are not valid target percentages")

    if isinstance(obj, (int, float, str)):
        return float(obj) / 100.0

    raise ValueError("Unsupported target value type")


def validate_weighting_steps(weighting_steps, zone_column=None):
    errors = []

    if not isinstance(weighting_steps, list):
        return ["Configuration must be a list of weighting steps."]

    seen_names = set()
    for idx, step in enumerate(weighting_steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"Step {idx}: Invalid step structure.")
            continue

        step_name = str(step.get("name", "")).strip()
        if not step_name:
            errors.append(f"Step {idx}: Missing weight column name.")
        elif step_name in seen_names:
            errors.append(f"Step {idx}: Duplicate weight column name '{step_name}'.")
        else:
            seen_names.add(step_name)

        variables = step.get("variables", [])
        if not isinstance(variables, list) or not variables:
            errors.append(f"Step {idx}: Select at least one variable.")
            continue

        zone_specific = bool(step.get("zone_specific", False))
        targets = step.get("targets", {})

        if zone_specific and not zone_column:
            errors.append(f"Step {idx} ('{step_name}'): Zone-specific targets require a selected zone column.")

        if zone_specific:
            if not isinstance(targets, dict) or not targets:
                errors.append(f"Step {idx} ('{step_name}'): Missing zone target configuration.")
                continue

            for zone_name, zone_targets in targets.items():
                if not isinstance(zone_targets, dict):
                    errors.append(f"Step {idx} ('{step_name}'): Invalid targets for zone '{zone_name}'.")
                    continue

                for var in variables:
                    var_targets = zone_targets.get(var, {})
                    if not isinstance(var_targets, dict) or not var_targets:
                        errors.append(f"Step {idx} ('{step_name}'): Missing targets for zone '{zone_name}', variable '{var}'.")
                        continue

                    total = sum(var_targets.values())
                    if abs(total - 1.0) > TARGET_TOLERANCE:
                        errors.append(
                            f"Step {idx} ('{step_name}'): Zone '{zone_name}', variable '{var}' sums to {total:.4f} (expected 1.0)."
                        )
        else:
            if not isinstance(targets, dict) or not targets:
                errors.append(f"Step {idx} ('{step_name}'): Missing target configuration.")
                continue

            for var in variables:
                var_targets = targets.get(var, {})
                if not isinstance(var_targets, dict) or not var_targets:
                    errors.append(f"Step {idx} ('{step_name}'): Missing targets for variable '{var}'.")
                    continue

                total = sum(var_targets.values())
                if abs(total - 1.0) > TARGET_TOLERANCE:
                    errors.append(
                        f"Step {idx} ('{step_name}'): Variable '{var}' sums to {total:.4f} (expected 1.0)."
                    )

    return errors


def generate_unique_name(base_name, existing_names):
    if base_name not in existing_names:
        return base_name

    suffix = 2
    while f"{base_name}_{suffix}" in existing_names:
        suffix += 1
    return f"{base_name}_{suffix}"


def parse_uploaded_data(uploaded_file):
    filename = (uploaded_file.filename or "").lower()
    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Only CSV, XLSX, and XLS files are supported")


def build_target_template_from_dataframe(raw_df, selected_vars, zone_column=None):
    if raw_df is None:
        raise ValueError("Upload data first.")

    normalized_vars = []
    for var in selected_vars:
        var_name = str(var).strip()
        if var_name and var_name not in normalized_vars:
            normalized_vars.append(var_name)

    if not normalized_vars:
        raise ValueError("Select at least one variable.")

    missing_vars = [var for var in normalized_vars if var not in raw_df.columns]
    if missing_vars:
        raise ValueError(f"Variable(s) not found in dataset: {', '.join(missing_vars)}")

    if zone_column:
        if zone_column not in raw_df.columns:
            raise ValueError("Zone column is not present in the dataset.")

        zones = raw_df[zone_column].dropna().unique().tolist()
        template = {}
        for zone in zones:
            zone_df = raw_df[raw_df[zone_column] == zone]
            zone_key = str(zone)
            template[zone_key] = {}

            for var in normalized_vars:
                current_dist = zone_df[var].value_counts(normalize=True)
                template[zone_key][var] = {str(k): round(float(v * 100), 2) for k, v in current_dist.items()}
        return template

    template = {}
    for var in normalized_vars:
        current_dist = raw_df[var].value_counts(normalize=True)
        template[var] = {str(k): round(float(v * 100), 2) for k, v in current_dist.items()}
    return template


def html_table(df, index=False):
    return df.to_html(index=index, classes="table table-sm table-striped table-hover align-middle", border=0)


def get_next_endpoint(default_endpoint):
    endpoint = request.form.get("next_endpoint", "").strip()
    if endpoint in PAGE_ENDPOINTS:
        return endpoint
    return default_endpoint


def build_validation_context(weighted_df, state):
    steps = state.get("weighting_steps", [])
    if weighted_df is None or not steps:
        return None

    available_weights = [step["name"] for step in steps if step.get("name") in weighted_df.columns]
    if not available_weights:
        return None

    selected_weight = request.args.get("selected_weight")
    if selected_weight not in available_weights:
        selected_weight = available_weights[0]

    step = next((item for item in steps if item.get("name") == selected_weight), None)
    if not step:
        return None

    validation_df = weighted_df
    target_scope = step.get("targets", {})
    selected_zone = None
    zone_options = []

    if step.get("zone_specific", False) and state.get("zone_column") and state["zone_column"] in weighted_df.columns:
        zone_options = weighted_df[state["zone_column"]].dropna().unique().tolist()
        if zone_options:
            selected_zone = request.args.get("selected_zone")
            if selected_zone not in [str(zone) for zone in zone_options]:
                selected_zone = str(zone_options[0])

            zone_match = next((zone for zone in zone_options if str(zone) == selected_zone), zone_options[0])
            validation_df = weighted_df[weighted_df[state["zone_column"]] == zone_match]
            zone_key = str(zone_match)
            target_scope = step["targets"].get(zone_key, {})
            selected_zone = str(zone_match)

    blocks = []
    for var in step.get("variables", []):
        if var not in validation_df.columns:
            blocks.append(
                {
                    "variable": var,
                    "warning": f"Variable '{var}' is not present in the selected data scope.",
                    "rows": [],
                    "max_diff": None,
                    "within_tolerance": False,
                }
            )
            continue

        weighted_sum = validation_df.groupby(var)[selected_weight].sum()
        weighted_dist = weighted_sum / weighted_sum.sum()

        target_dict = target_scope.get(var, {}) if isinstance(target_scope, dict) else {}
        if not target_dict:
            blocks.append(
                {
                    "variable": var,
                    "warning": f"No targets found for variable '{var}' in selected scope.",
                    "rows": [],
                    "max_diff": None,
                    "within_tolerance": False,
                }
            )
            continue

        rows = []
        max_diff = 0.0
        for cat, target in target_dict.items():
            target_percent = float(target) * 100
            weighted_percent = float(weighted_dist.get(cat, 0) * 100)
            diff = abs(weighted_percent - target_percent)
            max_diff = max(max_diff, diff)
            rows.append(
                {
                    "category": cat,
                    "target_percent": round(target_percent, 2),
                    "weighted_percent": round(weighted_percent, 2),
                    "difference": round(diff, 2),
                    "status": "OK" if diff < VALIDATION_TOLERANCE_PERCENT else "Check",
                }
            )

        blocks.append(
            {
                "variable": var,
                "warning": None,
                "rows": rows,
                "max_diff": round(max_diff, 2),
                "within_tolerance": max_diff < VALIDATION_TOLERANCE_PERCENT,
            }
        )

    return {
        "available_weights": available_weights,
        "selected_weight": selected_weight,
        "zone_options": [str(zone) for zone in zone_options],
        "selected_zone": selected_zone,
        "blocks": blocks,
    }


def build_page_context():
    state = load_state()
    raw_df = load_dataframe("raw")
    weighted_df = load_dataframe("weighted")

    columns = raw_df.columns.tolist() if raw_df is not None else []

    if state.get("zone_column") and state["zone_column"] not in columns:
        state["zone_column"] = None
        state["weighting_strategy"] = "single"
        save_state(state)

    raw_preview_html = None
    col_info_html = None
    zones = []

    if raw_df is not None:
        raw_preview_html = html_table(raw_df.head(20), index=False)

        col_info = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Type": raw_df.dtypes.astype(str),
                "Non-Null Count": raw_df.count(),
                "Unique Values": raw_df.nunique().values,
            }
        )
        col_info_html = html_table(col_info, index=False)

        if state.get("zone_column") and state["zone_column"] in raw_df.columns:
            zones = [str(zone) for zone in raw_df[state["zone_column"]].dropna().unique().tolist()]

    config_errors = validate_weighting_steps(state.get("weighting_steps", []), zone_column=state.get("zone_column"))

    summary_rows = [
        {
            "name": step.get("name", ""),
            "variables": ", ".join(step.get("variables", [])),
            "zone_specific": bool(step.get("zone_specific", False)),
        }
        for step in state.get("weighting_steps", [])
    ]

    weighted_preview_html = None
    weight_stats = []
    weight_columns_created = []

    if weighted_df is not None:
        weighted_preview_html = html_table(weighted_df.head(50), index=False)

        weight_columns_created = [
            col
            for col in weighted_df.columns
            if str(col).lower().startswith("weight")
            or any(step.get("name") == col for step in state.get("weighting_steps", []))
        ]

        for step in state.get("weighting_steps", []):
            weight_col = step.get("name")
            if weight_col in weighted_df.columns:
                stats = weighted_df[weight_col].describe()
                weight_stats.append(
                    {
                        "name": weight_col,
                        "mean": round(float(stats.get("mean", 0)), 4),
                        "median": round(float(stats.get("50%", 0)), 4),
                        "std": round(float(stats.get("std", 0)), 4),
                        "min": round(float(stats.get("min", 0)), 4),
                        "max": round(float(stats.get("max", 0)), 4),
                    }
                )

    validation = build_validation_context(weighted_df, state)

    presets = load_presets()

    single_placeholder = '{\n  "Gender": {"Male": 50, "Female": 50},\n  "AgeGroup": {"18-25": 30, "26-40": 40, "41+": 30}\n}'
    zone_placeholder = '{\n  "North": {"Gender": {"Male": 48, "Female": 52}},\n  "South": {"Gender": {"Male": 55, "Female": 45}}\n}'

    return {
        "state": state,
        "has_data": raw_df is not None,
        "data_rows": (len(raw_df) if raw_df is not None else 0),
        "columns": columns,
        "zones": zones,
        "raw_preview_html": raw_preview_html,
        "col_info_html": col_info_html,
        "summary_rows": summary_rows,
        "config_errors": config_errors,
        "can_undo": state.get("history_idx", 0) > 0,
        "can_redo": state.get("history_idx", 0) < len(state.get("history", [])) - 1,
        "presets": sorted(presets.keys()),
        "weighted_exists": weighted_df is not None,
        "weighted_rows": (len(weighted_df) if weighted_df is not None else 0),
        "weighted_cols": (len(weighted_df.columns) if weighted_df is not None else 0),
        "weighted_preview_html": weighted_preview_html,
        "weight_columns_created": weight_columns_created,
        "weight_stats": weight_stats,
        "validation": validation,
        "single_placeholder": single_placeholder,
        "zone_placeholder": zone_placeholder,
    }


@app.get("/")
def index():
    return redirect(url_for("upload_page"))


@app.get("/step-1-upload")
def upload_page():
    return render_template("upload.html", active_page="upload", **build_page_context())


@app.get("/step-2-zones")
def zones_page():
    return render_template("zones.html", active_page="zones", **build_page_context())


@app.get("/step-3-configure")
def configure_page():
    return render_template("configure.html", active_page="configure", **build_page_context())


@app.get("/step-4-apply")
def apply_page():
    return render_template("apply.html", active_page="apply", **build_page_context())


@app.get("/step-5-results")
def results_page():
    return render_template("results.html", active_page="results", **build_page_context())


@app.post("/upload")
def upload_data():
    next_endpoint = get_next_endpoint("upload_page")
    success = False
    uploaded_file = request.files.get("data_file")
    if not uploaded_file or not uploaded_file.filename:
        flash("Please select a CSV or Excel file.", "error")
        return redirect(url_for(next_endpoint))

    try:
        df = parse_uploaded_data(uploaded_file)
        save_dataframe("raw", df)
        clear_weighted_dataframe()

        state = load_state()
        if state.get("zone_column") and state["zone_column"] not in df.columns:
            state["zone_column"] = None
            state["weighting_strategy"] = "single"
        save_state(state)

        flash(f"Data loaded successfully. Shape: {df.shape}", "success")
        success = True
    except Exception as exc:
        flash(f"Error loading file: {exc}", "error")

    if success:
        return redirect(url_for("zones_page"))
    return redirect(url_for(next_endpoint))


@app.post("/set-zone")
def set_zone_config():
    next_endpoint = get_next_endpoint("zones_page")
    success = False
    state = load_state()
    raw_df = load_dataframe("raw")

    if raw_df is None:
        flash("Upload data before configuring zones.", "error")
        return redirect(url_for(next_endpoint))

    strategy = request.form.get("weighting_strategy", "single")
    if strategy == "zone":
        zone_col = request.form.get("zone_column")
        if zone_col in raw_df.columns:
            state["zone_column"] = zone_col
            state["weighting_strategy"] = "zone"
            flash(f"Zone-wise weighting enabled using '{zone_col}'.", "success")
            success = True
        else:
            flash("Selected zone column is invalid.", "error")
    else:
        state["zone_column"] = None
        state["weighting_strategy"] = "single"
        flash("Single weighting mode enabled.", "success")
        success = True

    save_state(state)
    if success:
        return redirect(url_for("configure_page"))
    return redirect(url_for(next_endpoint))


@app.post("/add-step")
def add_step():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    raw_df = load_dataframe("raw")

    if raw_df is None:
        flash("Upload data before adding weighting steps.", "error")
        return redirect(url_for(next_endpoint))

    step_name = request.form.get("step_name", "").strip()
    target_input_mode = request.form.get("target_input_mode", "json").strip().lower()

    selected_vars = []
    for var in request.form.getlist("selected_vars"):
        var_name = str(var).strip()
        if var_name and var_name not in selected_vars:
            selected_vars.append(var_name)

    targets_json = request.form.get("targets_json", "").strip()

    if not step_name:
        flash("Weight column name is required.", "error")
        return redirect(url_for(next_endpoint))

    if any(step.get("name") == step_name for step in state.get("weighting_steps", [])):
        flash(f"Weight column '{step_name}' already exists.", "error")
        return redirect(url_for(next_endpoint))

    if not selected_vars:
        flash("Select at least one variable.", "error")
        return redirect(url_for(next_endpoint))

    missing_vars = [var for var in selected_vars if var not in raw_df.columns]
    if missing_vars:
        flash(f"Selected variable(s) not found in data: {', '.join(missing_vars)}", "error")
        return redirect(url_for(next_endpoint))

    if not targets_json:
        if target_input_mode == "manual":
            try:
                fallback_template = build_target_template_from_dataframe(
                    raw_df,
                    selected_vars,
                    zone_column=state.get("zone_column"),
                )
                targets_json = json.dumps(fallback_template)
                flash("Manual targets were not received. Applied current distribution template.", "warning")
            except Exception as exc:
                flash(f"Target JSON is required and fallback template failed: {exc}", "error")
                return redirect(url_for(next_endpoint))
        else:
            flash("Target JSON is required.", "error")
            return redirect(url_for(next_endpoint))

    try:
        parsed_targets = json.loads(targets_json)
        proportion_targets = convert_percentage_targets_to_proportions(parsed_targets)
    except Exception as exc:
        flash(f"Invalid target JSON: {exc}", "error")
        return redirect(url_for(next_endpoint))

    new_step = {
        "name": step_name,
        "variables": selected_vars,
        "targets": proportion_targets,
        "zone_specific": state.get("zone_column") is not None,
    }

    errors = validate_weighting_steps([new_step], zone_column=state.get("zone_column"))
    if errors:
        for err in errors[:8]:
            flash(err, "error")
        return redirect(url_for(next_endpoint))

    state["weighting_steps"].append(new_step)
    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash(f"Added weight column '{step_name}'.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/step/<int:idx>/remove")
def remove_step(idx):
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    steps = state.get("weighting_steps", [])

    if idx < 0 or idx >= len(steps):
        flash("Invalid step index.", "error")
        return redirect(url_for(next_endpoint))

    removed = steps.pop(idx)
    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash(f"Removed weight column '{removed.get('name', '')}'.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/step/<int:idx>/duplicate")
def duplicate_step(idx):
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    steps = state.get("weighting_steps", [])

    if idx < 0 or idx >= len(steps):
        flash("Invalid step index.", "error")
        return redirect(url_for(next_endpoint))

    copied = deep_copy(steps[idx])
    existing_names = {step.get("name") for step in steps}
    copied["name"] = generate_unique_name(f"{steps[idx].get('name')}_copy", existing_names)
    steps.insert(idx + 1, copied)

    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash(f"Duplicated step as '{copied['name']}'.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/step/<int:idx>/move")
def move_step(idx):
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    steps = state.get("weighting_steps", [])
    direction = request.form.get("direction", "")

    if idx < 0 or idx >= len(steps):
        flash("Invalid step index.", "error")
        return redirect(url_for(next_endpoint))

    if direction == "up" and idx > 0:
        steps[idx - 1], steps[idx] = steps[idx], steps[idx - 1]
    elif direction == "down" and idx < len(steps) - 1:
        steps[idx + 1], steps[idx] = steps[idx], steps[idx + 1]
    else:
        flash("Move action is not valid for this step.", "warning")
        return redirect(url_for(next_endpoint))

    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash("Reordered weighting steps.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/step/<int:idx>/rename")
def rename_step(idx):
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    steps = state.get("weighting_steps", [])

    if idx < 0 or idx >= len(steps):
        flash("Invalid step index.", "error")
        return redirect(url_for(next_endpoint))

    new_name = request.form.get("new_name", "").strip()
    if not new_name:
        flash("Step name cannot be empty.", "error")
        return redirect(url_for(next_endpoint))

    for i, step in enumerate(steps):
        if i != idx and step.get("name") == new_name:
            flash(f"A step named '{new_name}' already exists.", "error")
            return redirect(url_for(next_endpoint))

    steps[idx]["name"] = new_name
    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash("Step renamed successfully.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/undo")
def undo_action():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    undo_state(state)
    save_state(state)
    clear_weighted_dataframe()
    flash("Undo applied.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/redo")
def redo_action():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    redo_state(state)
    save_state(state)
    clear_weighted_dataframe()
    flash("Redo applied.", "success")
    return redirect(url_for(next_endpoint))


@app.get("/config/export")
def export_config():
    state = load_state()
    payload = build_config_payload(state)
    content = json.dumps(payload, indent=2).encode("utf-8")

    return send_file(
        io.BytesIO(content),
        mimetype="application/json",
        as_attachment=True,
        download_name="weight_config.json",
    )


@app.post("/config/import")
def import_config():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    raw_df = load_dataframe("raw")

    config_file = request.files.get("config_file")
    if not config_file or not config_file.filename:
        flash("Select a JSON configuration file to import.", "error")
        return redirect(url_for(next_endpoint))

    try:
        payload = json.load(config_file)
        imported_steps, imported_zone, zone_override = parse_config_payload(payload)
    except Exception:
        flash("Invalid configuration JSON file.", "error")
        return redirect(url_for(next_endpoint))

    zone_for_validation = imported_zone if zone_override else state.get("zone_column")
    errors = validate_weighting_steps(imported_steps, zone_column=zone_for_validation)
    if errors:
        for err in errors[:8]:
            flash(err, "error")
        return redirect(url_for(next_endpoint))

    if zone_override:
        if imported_zone and raw_df is not None and imported_zone not in raw_df.columns:
            flash(f"Zone column '{imported_zone}' is not present in uploaded data.", "error")
            return redirect(url_for(next_endpoint))

        state["zone_column"] = imported_zone
        state["weighting_strategy"] = "zone" if imported_zone else "single"

    state["weighting_steps"] = deep_copy(imported_steps)
    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash("Configuration imported successfully.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/presets/save")
def save_preset():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    preset_name = request.form.get("preset_name", "").strip()

    if not preset_name:
        flash("Preset name is required.", "error")
        return redirect(url_for(next_endpoint))

    if not state.get("weighting_steps"):
        flash("No configuration available to save as a preset.", "error")
        return redirect(url_for(next_endpoint))

    presets = load_presets()
    presets[preset_name] = build_config_payload(state)
    persist_presets(presets)

    flash(f"Preset '{preset_name}' saved.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/presets/load")
def load_preset():
    next_endpoint = get_next_endpoint("configure_page")
    state = load_state()
    raw_df = load_dataframe("raw")
    preset_name = request.form.get("preset_name", "")

    presets = load_presets()
    payload = presets.get(preset_name)
    if not payload:
        flash("Selected preset was not found.", "error")
        return redirect(url_for(next_endpoint))

    imported_steps, imported_zone, zone_override = parse_config_payload(payload)

    zone_for_validation = imported_zone if zone_override else state.get("zone_column")
    errors = validate_weighting_steps(imported_steps, zone_column=zone_for_validation)
    if errors:
        for err in errors[:8]:
            flash(err, "error")
        return redirect(url_for(next_endpoint))

    if zone_override:
        if imported_zone and raw_df is not None and imported_zone not in raw_df.columns:
            flash(f"Zone column '{imported_zone}' is not present in uploaded data.", "error")
            return redirect(url_for(next_endpoint))

        state["zone_column"] = imported_zone
        state["weighting_strategy"] = "zone" if imported_zone else "single"

    state["weighting_steps"] = deep_copy(imported_steps)
    save_history_snapshot(state)
    save_state(state)
    clear_weighted_dataframe()

    flash(f"Loaded preset '{preset_name}'.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/presets/delete")
def delete_preset():
    next_endpoint = get_next_endpoint("configure_page")
    preset_name = request.form.get("preset_name", "")
    presets = load_presets()

    if preset_name not in presets:
        flash("Selected preset was not found.", "error")
        return redirect(url_for(next_endpoint))

    presets.pop(preset_name, None)
    persist_presets(presets)

    flash(f"Deleted preset '{preset_name}'.", "success")
    return redirect(url_for(next_endpoint))


@app.post("/generate")
def generate_weights():
    next_endpoint = get_next_endpoint("apply_page")
    success = False
    state = load_state()
    raw_df = load_dataframe("raw")

    if raw_df is None:
        flash("Upload data before generating weights.", "error")
        return redirect(url_for(next_endpoint))

    if not state.get("weighting_steps"):
        flash("Add at least one weighting step before generating.", "error")
        return redirect(url_for(next_endpoint))

    errors = validate_weighting_steps(state.get("weighting_steps", []), zone_column=state.get("zone_column"))
    if errors:
        for err in errors[:10]:
            flash(err, "error")
        return redirect(url_for(next_endpoint))

    try:
        if state.get("zone_column"):
            zones = raw_df[state["zone_column"]].unique()
            weighted_dfs = []

            for zone in zones:
                original_zone_data = raw_df[raw_df[state["zone_column"]] == zone].copy()

                for step in state["weighting_steps"]:
                    zone_key = str(zone)

                    if step.get("zone_specific", False) and zone_key in step["targets"]:
                        zone_targets = step["targets"][zone_key]
                    else:
                        zone_targets = step["targets"]

                    df_temp = original_zone_data[list(set(original_zone_data.columns) | set(step["variables"]))].copy()

                    scheme = wp.scheme_from_dict(zone_targets)
                    df_temp = wp.weight_dataframe(
                        df=df_temp,
                        scheme=scheme,
                        weight_column=step["name"],
                    )

                    original_zone_data[step["name"]] = df_temp[step["name"]]

                weighted_dfs.append(original_zone_data)

            weighted_df = pd.concat(weighted_dfs, ignore_index=True)
        else:
            original_data = raw_df.copy()

            for step in state["weighting_steps"]:
                df_temp = original_data[list(set(original_data.columns) | set(step["variables"]))].copy()

                scheme = wp.scheme_from_dict(step["targets"])
                df_temp = wp.weight_dataframe(
                    df=df_temp,
                    scheme=scheme,
                    weight_column=step["name"],
                )

                original_data[step["name"]] = df_temp[step["name"]]

            weighted_df = original_data

        save_dataframe("weighted", weighted_df)
        flash(f"Successfully created {len(state['weighting_steps'])} independent weight columns.", "success")
        success = True
    except Exception as exc:
        flash(f"Error during weighting: {exc}", "error")

    if success:
        return redirect(url_for("results_page"))
    return redirect(url_for(next_endpoint))


@app.get("/download/csv")
def download_csv():
    weighted_df = load_dataframe("weighted")
    if weighted_df is None:
        flash("Generate weighted data before downloading.", "error")
        return redirect(url_for("results_page"))

    csv_data = weighted_df.to_csv(index=False).encode("utf-8")
    return send_file(
        io.BytesIO(csv_data),
        mimetype="text/csv",
        as_attachment=True,
        download_name="weighted_data.csv",
    )


@app.get("/download/xlsx")
def download_xlsx():
    weighted_df = load_dataframe("weighted")
    if weighted_df is None:
        flash("Generate weighted data before downloading.", "error")
        return redirect(url_for("results_page"))

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        weighted_df.to_excel(writer, index=False, sheet_name="Weighted Data")

    output.seek(0)
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="weighted_data.xlsx",
    )


@app.post("/target-template")
def target_template():
    state = load_state()
    raw_df = load_dataframe("raw")
    if raw_df is None:
        return jsonify({"error": "Upload data first."}), 400

    payload = request.get_json(silent=True) or {}
    selected_vars = payload.get("selected_vars", [])

    if not isinstance(selected_vars, list) or not selected_vars:
        return jsonify({"error": "Select at least one variable."}), 400

    try:
        template = build_target_template_from_dataframe(
            raw_df,
            selected_vars,
            zone_column=state.get("zone_column"),
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"template": template})


@app.post("/reset")
def reset_all():
    next_endpoint = get_next_endpoint("upload_page")
    sid = session.get("sid")
    if sid:
        session_dir = SESSIONS_DIR / sid
        if session_dir.exists():
            shutil.rmtree(session_dir)
        session.pop("sid", None)

    flash("Session reset complete.", "success")
    return redirect(url_for(next_endpoint))


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=True)
