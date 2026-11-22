import io
import json
import shutil
import tempfile
import hashlib
import time
import re
from pathlib import Path
from html import escape

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DRIVER MIND",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent

UPLOAD_DIR = ROOT / "upload_files"
OUTPUT_DIR = ROOT / "outputs"

FINAL_RESULTS_DIR = OUTPUT_DIR / "final_results_v1"
GRADCAM_DIR = OUTPUT_DIR / "gradcam_7driver"

METRICS_FILE = FINAL_RESULTS_DIR / "consolidated_test_metrics.csv"
COMPARISON_GRAPH = FINAL_RESULTS_DIR / "01_mtl_vs_stl_performance.png"
CONFUSION_MATRIX_GRAPH = FINAL_RESULTS_DIR / "02_confusion_matrices.png"
BEHAVIOR_F1_GRAPH = FINAL_RESULTS_DIR / "03_behavior_class_f1.png"

UPLOAD_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_MB = 500

TASKS = ["drowsiness", "distraction", "gaze"]

TASK_NAMES = {
    "drowsiness": "Drowsiness",
    "distraction": "Distraction",
    "gaze": "Gaze and Attention"
}

PAGES = [
    "Home",
    "Analyse",
    "Evaluation",
    "Research"
]


# ============================================================
# CUSTOM DESIGN — ORIGINAL DESIGN PRESERVED
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #10243b;
    --text: #425b75;
    --muted: #69809a;
    --blue: #2563eb;
    --yellow: #ffc21a;
    --line: #d6e3f1;
    --green: #16a34a;
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background: linear-gradient(
        180deg,
        #e9f3ff 0%,
        #f7fbff 100%
    );
    color: var(--ink);
}

header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
footer {
    display: none !important;
}

[data-testid="stSidebar"] {
    display: none !important;
}

.block-container {
    max-width: 1300px;
    padding: 1.2rem 2rem 4rem;
}

h1, h2, h3, h4 {
    color: var(--ink);
    font-weight: 800;
}

p, li {
    color: var(--text);
}

.muted {
    color: var(--muted);
    font-size: .9rem;
}

.topbar {
    background: #293344;
    color: #e5edf7;
    padding: .65rem 1.2rem;
    border-radius: 12px 12px 0 0;
    border-bottom: 5px dashed var(--yellow);
    text-align: right;
    font-size: .8rem;
}

.logo {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--ink);
}

.logo b {
    color: var(--blue);
}

.logo small {
    display: block;
    font-size: .58rem;
    letter-spacing: .2em;
    color: var(--muted);
}

.traffic {
    background: #293344;
    padding: 5px;
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.traffic i {
    width: 10px;
    height: 10px;
    border-radius: 50%;
}

.traffic i:nth-child(1) { background: #ef4444; }
.traffic i:nth-child(2) { background: #ffc21a; }
.traffic i:nth-child(3) { background: #22c55e; }

div[role="radiogroup"] {
    justify-content: flex-end;
    gap: 1.2rem;
}

div[role="radiogroup"] label {
    border-bottom: 3px solid transparent;
    padding-bottom: .4rem;
}

div[role="radiogroup"] label:has(input:checked) {
    border-bottom-color: var(--yellow);
}

div[role="radiogroup"] label p {
    font-weight: 700;
    color: var(--text);
}

.stButton > button {
    background: var(--yellow);
    color: #172438;
    border: 2px solid #172438;
    border-radius: 999px;
    font-weight: 800;
    padding: .55rem 1.4rem;
}

.stButton > button:hover {
    background: #ffda55;
    color: #172438;
    border-color: #172438;
}

[data-testid="stFileUploaderDropzone"] {
    background: white;
    border: 2px dashed #eeb900;
    border-radius: 15px;
}

.hero {
    padding: 3rem 0 1rem;
}

.hero-title {
    font-size: clamp(2.8rem, 6vw, 5rem);
    line-height: 1.08;
    font-weight: 800;
    color: var(--ink);
}

.hero-title span {
    color: var(--blue);
}

.lane {
    height: 7px;
    width: 230px;
    margin: 1.5rem 0;
    background: repeating-linear-gradient(
        90deg,
        var(--yellow) 0 35px,
        transparent 35px 55px
    );
}

.panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.2rem;
    box-shadow: 0 5px 18px rgba(20,40,70,.06);
}

.panel-yellow {
    border-top: 5px solid var(--yellow);
}

.panel-blue {
    border-top: 5px solid var(--blue);
}

.stat {
    background: white;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1rem;
}

.stat span {
    display: block;
    color: var(--muted);
    font-size: .8rem;
}

.stat b {
    display: block;
    font-size: 1.25rem;
    color: var(--ink);
}

.architecture {
    display: flex;
    flex-wrap: wrap;
    gap: .5rem;
    align-items: center;
    margin: 1rem 0;
}

.architecture span {
    background: white;
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: .6rem;
    font-size: .85rem;
    font-weight: 700;
}

.architecture em {
    color: #e8a900;
    font-weight: 800;
    font-style: normal;
}

table {
    width: 100%;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: .8rem;
}

/* Prediction cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 16px;
    border-color: #d6e3f1;
    box-shadow: 0 5px 18px rgba(20,40,70,.06);
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "video" not in st.session_state:
    st.session_state.video = None

if "results" not in st.session_state:
    st.session_state.results = None

if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0


# ============================================================
# COMMON FUNCTIONS
# ============================================================

def navigate(page):
    st.session_state.page = page


def save_upload(uploaded):
    suffix = Path(uploaded.name).suffix.lower()

    video_bytes = uploaded.getvalue()
    file_hash = hashlib.sha256(video_bytes).hexdigest()

    filename = f"driver_video_{file_hash[:16]}{suffix}"
    destination = UPLOAD_DIR / filename

    destination.write_bytes(video_bytes)

    return str(destination), file_hash


def get_video_info(path):
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise ValueError("Unable to open this video.")

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if frames <= 0:
        raise ValueError("No readable frames found.")

    duration = frames / fps if fps > 0 else 0

    return {
        "frames": frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration
    }


def get_preview_frames(path, count=8):
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise ValueError("Unable to open video preview.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = sorted(set(
        np.linspace(
            0,
            max(total - 1, 0),
            count
        ).astype(int)
    ))

    images = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()

        if ok:
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb = cv2.resize(rgb, (224, 224))

            images.append(
                (idx, Image.fromarray(rgb))
            )

    cap.release()

    return images


def remove_video():
    data = st.session_state.video

    if data:
        Path(data["path"]).unlink(missing_ok=True)

    st.session_state.video = None
    st.session_state.results = None

    st.session_state.uploader_version += 1


def load_inference():
    try:
        from driver_mind_inference import run_inference
        return run_inference

    except Exception as err:
        st.error(f"Could not load inference module: {err}")
        return None


def run_comparison(runner, video_path):
    output = {}

    for tag, approach in [
        ("stl", "STL V5"),
        ("mtl", "MTL V2")
    ]:
        try:
            result = runner(video_path, approach)

            output[tag] = {
                "data": result,
                "error": None
            }

        except Exception as err:
            output[tag] = {
                "data": None,
                "error": str(err)
            }

    return output


def percent(value):
    if value is None:
        return "—"

    try:
        value = float(value)

        if abs(value) <= 1:
            value *= 100

        return f"{value:.2f}%"

    except (ValueError, TypeError):
        return str(value)


def show_project_image(path, caption):
    if path.exists():
        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )
    else:
        try:
            relative_path = path.relative_to(ROOT)
        except ValueError:
            relative_path = path

        st.warning(f"Image not found: {relative_path}")


def display_prediction(result, task):
    if not isinstance(result, dict):
        return "Unavailable"

    task_result = result.get(task, {})

    if not isinstance(task_result, dict):
        return "Unavailable"

    label = task_result.get("label")

    if label is None or str(label).strip() == "":
        return "No prediction returned"

    if task == "drowsiness":
        label_mapping = {
            "alert": "Alert",
            "drowsy": "Drowsy"
        }

        return label_mapping.get(
            str(label).lower(),
            str(label).replace("_", " ").title()
        )

    if task == "gaze":
        label_mapping = {
            "looking_road": "Looking at Road",
            "not_looking_road": "Not Looking at Road"
        }

        return label_mapping.get(
            str(label).lower(),
            str(label).replace("_", " ").title()
        )

    if task == "distraction":
        if "no behaviour crossed" in str(label).lower():
            return "No behaviour detected above the threshold"

        readable_labels = [
            item.strip().replace("_", " ").title()
            for item in str(label).split(",")
        ]

        return ", ".join(readable_labels)

    return str(label)


# ============================================================
# ANALYSE PAGE — TIMELINE PERCENTAGES
# ============================================================

def readable_behavior(label):
    label = str(label).strip().lower()

    replacements = {
        "phonecall_left": "Phone Call Left",
        "phonecall_right": "Phone Call Right",
        "hair_and_makeup": "Hair and Makeup",
        "reach_backseat": "Reach Backseat",
        "reach_side": "Reach Side",
        "standstill_or_waiting": "Standstill or Waiting",
        "talking_to_passenger": "Talking to Passenger",
        "texting_left": "Texting Left",
        "texting_right": "Texting Right",
        "change_gear": "Change Gear"
    }

    return replacements.get(
        label,
        label.replace("_", " ").title()
    )


def get_timeline_percentages(task, timeline):

    if not isinstance(timeline, list) or not timeline:
        return None

    labels = [
        str(item.get("label", "")).strip()
        for item in timeline
        if isinstance(item, dict)
    ]

    labels = [label for label in labels if label]

    if not labels:
        return None

    if task == "drowsiness":

        counts = {
            "Alert": 0,
            "Drowsy": 0
        }

        for label in labels:
            normalised = label.lower().replace(" ", "_")

            if normalised == "alert":
                counts["Alert"] += 1
            elif normalised == "drowsy":
                counts["Drowsy"] += 1

        total = sum(counts.values())

        if total == 0:
            return None

        return {
            name: count / total * 100
            for name, count in counts.items()
        }

    if task == "gaze":

        counts = {
            "Looking at Road": 0,
            "Not Looking at Road": 0
        }

        for label in labels:
            normalised = label.lower().replace(" ", "_")

            if normalised == "looking_road":
                counts["Looking at Road"] += 1
            elif normalised == "not_looking_road":
                counts["Not Looking at Road"] += 1

        total = sum(counts.values())

        if total == 0:
            return None

        return {
            name: count / total * 100
            for name, count in counts.items()
        }

    if task == "distraction":

        counts = {}
        no_behaviour_count = 0

        for label in labels:

            normalised = label.lower().strip()

            if (
                "no behaviour crossed" in normalised
                or "no behavior crossed" in normalised
                or "no behaviour detected" in normalised
                or "no behavior detected" in normalised
            ):
                no_behaviour_count += 1
                continue

            behaviours = [
                item.strip()
                for item in label.split(",")
                if item.strip()
            ]

            if not behaviours:
                no_behaviour_count += 1
                continue

            for behaviour in behaviours:

                if "no behaviour crossed" in behaviour.lower():
                    continue

                if "no behavior crossed" in behaviour.lower():
                    continue

                name = readable_behavior(behaviour)
                counts[name] = counts.get(name, 0) + 1

        total = len(labels)

        percentages = {
            name: count / total * 100
            for name, count in counts.items()
        }

        percentages["No Behaviour Detected"] = (
            no_behaviour_count / total * 100
        )

        return dict(
            sorted(
                percentages.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

    return None


def display_timeline_percentages(task, timeline):

    percentages = get_timeline_percentages(task, timeline)

    if not percentages:
        st.caption("No valid prediction labels available for percentages.")
        return

    st.markdown("**Percentage of analysed prediction windows**")

    if task == "distraction":
        st.caption(
            "Distraction behaviours can occur in the same prediction "
            "window. Their percentages may overlap and therefore "
            "may add up to more than 100%."
        )

    for label, value in percentages.items():

        if value <= 0:
            continue

        left, right = st.columns([4, 1])

        with left:
            st.write(f"**{label}**")
            st.progress(
                min(max(value / 100, 0.0), 1.0)
            )

        with right:
            st.markdown(f"**{value:.2f}%**")


# ============================================================
# METRICS CSV PARSING
# ============================================================

def normalise_column(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower()
    ).strip("_")


def find_column(columns, candidates):

    normalised = {
        normalise_column(column): column
        for column in columns
    }

    for candidate in candidates:
        if candidate in normalised:
            return normalised[candidate]

    return None


def canonical_model(value):

    text = normalise_column(value)

    if "stl" in text or "single_task" in text or "singletask" in text:
        return "STL V5"

    if "mtl" in text or "multi_task" in text or "multitask" in text:
        return "MTL V2"

    return None


def canonical_task(value):

    text = normalise_column(value)

    if "drows" in text:
        return "drowsiness"

    if (
        "distract" in text
        or "behavior" in text
        or "behaviour" in text
    ):
        return "distraction"

    if "gaze" in text or "attention" in text:
        return "gaze"

    return None


def parse_metric_value(value):

    if pd.isna(value):
        return np.nan

    try:
        text = str(value).strip().replace(",", "")

        if text.endswith("%"):
            return float(text[:-1])

        return float(text)

    except (ValueError, TypeError):
        return np.nan


def metric_direction(metric):

    name = normalise_column(metric)

    lower_keywords = [
        "loss",
        "error",
        "latency",
        "inference_time",
        "time_ms",
        "mae",
        "mse",
        "rmse",
        "eer",
        "false_positive_rate",
        "false_negative_rate"
    ]

    if any(keyword in name for keyword in lower_keywords):
        return "lower"

    return "higher"


def metric_display_name(metric):

    name = str(metric).replace("_", " ").replace("-", " ")
    return name.strip().title()


def metric_display_value(value, metric):

    if pd.isna(value):
        return "—"

    try:
        value = float(value)
    except (ValueError, TypeError):
        return str(value)

    name = normalise_column(metric)

    percentage_metrics = [
        "accuracy",
        "acc",
        "precision",
        "recall",
        "specificity",
        "sensitivity",
        "f1",
        "auc",
        "auroc",
        "balanced_accuracy"
    ]

    if any(item in name for item in percentage_metrics):

        if abs(value) <= 1:
            return f"{value * 100:.2f}%"

        return f"{value:.2f}%"

    return f"{value:.4f}"


def build_comparison_table(metrics_df):

    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame()

    columns = list(metrics_df.columns)

    model_col = find_column(
        columns,
        ["model", "approach", "method", "architecture", "model_name"]
    )

    task_col = find_column(
        columns,
        ["task", "target", "task_name"]
    )

    metric_col = find_column(
        columns,
        ["metric", "metric_name", "measure"]
    )

    value_col = find_column(
        columns,
        ["value", "score", "metric_value", "result"]
    )

    records = []

    # FORMAT 1: Long format.
    if (
        model_col is not None
        and task_col is not None
        and metric_col is not None
        and value_col is not None
    ):

        long_records = []

        for _, row in metrics_df.iterrows():

            model = canonical_model(row[model_col])
            task = canonical_task(row[task_col])
            value = parse_metric_value(row[value_col])

            if model is None or task is None or pd.isna(value):
                continue

            long_records.append({
                "Task": task,
                "Metric": str(row[metric_col]).strip(),
                "Model": model,
                "Value": value
            })

        if long_records:

            long_df = pd.DataFrame(long_records)

            comparison = long_df.pivot_table(
                index=["Task", "Metric"],
                columns="Model",
                values="Value",
                aggfunc="mean"
            ).reset_index()

            comparison.columns.name = None

            for model in ["STL V5", "MTL V2"]:
                if model not in comparison.columns:
                    comparison[model] = np.nan

            comparison = comparison[
                ["Task", "Metric", "STL V5", "MTL V2"]
            ]

            return add_best_model_column(comparison)

    # FORMAT 2: Wide format.
    model_columns = {}

    for column in columns:
        model = canonical_model(column)

        if model:
            model_columns[model] = column

    if (
        task_col is not None
        and metric_col is not None
        and "STL V5" in model_columns
        and "MTL V2" in model_columns
    ):

        for _, row in metrics_df.iterrows():

            task = canonical_task(row[task_col])

            if task is None:
                continue

            stl_value = parse_metric_value(
                row[model_columns["STL V5"]]
            )

            mtl_value = parse_metric_value(
                row[model_columns["MTL V2"]]
            )

            if pd.isna(stl_value) and pd.isna(mtl_value):
                continue

            records.append({
                "Task": task,
                "Metric": str(row[metric_col]).strip(),
                "STL V5": stl_value,
                "MTL V2": mtl_value
            })

        if records:
            return add_best_model_column(pd.DataFrame(records))

    # FORMAT 3: One row per model/task with metric columns.
    if model_col is not None and task_col is not None:

        excluded = {
            model_col,
            task_col,
            metric_col,
            value_col
        }

        metric_columns = []

        for column in columns:

            if column in excluded:
                continue

            numeric_values = metrics_df[column].map(
                parse_metric_value
            )

            if numeric_values.notna().any():
                metric_columns.append(column)

        for metric in metric_columns:

            grouped = {}

            for _, row in metrics_df.iterrows():

                model = canonical_model(row[model_col])
                task = canonical_task(row[task_col])

                if model is None or task is None:
                    continue

                value = parse_metric_value(row[metric])

                if pd.isna(value):
                    continue

                grouped.setdefault(task, {})[model] = value

            for task, values in grouped.items():

                records.append({
                    "Task": task,
                    "Metric": str(metric),
                    "STL V5": values.get("STL V5", np.nan),
                    "MTL V2": values.get("MTL V2", np.nan)
                })

        if records:
            return add_best_model_column(pd.DataFrame(records))

    # FORMAT 4: Model/task embedded in column names.
    embedded_records = []

    for column in columns:

        column_name = normalise_column(column)
        model = canonical_model(column_name)

        if model is None:
            continue

        task = canonical_task(column_name)

        if task is None:
            continue

        numeric_values = metrics_df[column].map(
            parse_metric_value
        ).dropna()

        if numeric_values.empty:
            continue

        metric_name = column_name

        for token in [
            "stl_v5", "stl", "mtl_v2", "mtl",
            "drowsiness", "distraction", "gaze",
            "attention"
        ]:
            metric_name = metric_name.replace(token, "")

        metric_name = metric_name.strip("_") or "score"

        embedded_records.append({
            "Task": task,
            "Metric": metric_name,
            "Model": model,
            "Value": float(numeric_values.iloc[0])
        })

    if embedded_records:

        embedded_df = pd.DataFrame(embedded_records)

        comparison = embedded_df.pivot_table(
            index=["Task", "Metric"],
            columns="Model",
            values="Value",
            aggfunc="mean"
        ).reset_index()

        comparison.columns.name = None

        for model in ["STL V5", "MTL V2"]:
            if model not in comparison.columns:
                comparison[model] = np.nan

        comparison = comparison[
            ["Task", "Metric", "STL V5", "MTL V2"]
        ]

        return add_best_model_column(comparison)

    return pd.DataFrame()


def add_best_model_column(comparison_df):

    if comparison_df.empty:
        return comparison_df

    output = comparison_df.copy()

    best_models = []

    for _, row in output.iterrows():

        stl_value = row.get("STL V5")
        mtl_value = row.get("MTL V2")

        if pd.isna(stl_value) or pd.isna(mtl_value):
            best_models.append("Insufficient data")
            continue

        direction = metric_direction(row["Metric"])

        if np.isclose(stl_value, mtl_value):
            best_models.append("Tie")

        elif direction == "lower":
            best_models.append(
                "STL V5" if stl_value < mtl_value else "MTL V2"
            )

        else:
            best_models.append(
                "STL V5" if stl_value > mtl_value else "MTL V2"
            )

    output["Best-performing model"] = best_models

    task_order = {
        "drowsiness": 0,
        "distraction": 1,
        "gaze": 2
    }

    output["_task_order"] = output["Task"].map(task_order)

    output = (
        output.sort_values(
            ["_task_order", "Metric"],
            na_position="last"
        )
        .drop(columns=["_task_order"])
        .reset_index(drop=True)
    )

    return output


# ============================================================
# COMPARISON TABLE — GREEN HIGHLIGHTING FIX
# ============================================================

def display_comparison_table(comparison_df):

    if comparison_df.empty:

        st.warning(
            "The metrics CSV was found, but its columns could not "
            "be interpreted as comparable STL V5 and MTL V2 metrics."
        )

        return

    display_df = comparison_df.copy().reset_index(drop=True)

    display_df["Task"] = display_df["Task"].map(
        lambda task: TASK_NAMES.get(task, str(task).title())
    )

    display_df["Metric"] = display_df["Metric"].map(
        metric_display_name
    )

    # Format the displayed values separately.
    display_df["STL V5"] = [
        metric_display_value(value, metric)
        for value, metric in zip(
            comparison_df["STL V5"],
            comparison_df["Metric"]
        )
    ]

    display_df["MTL V2"] = [
        metric_display_value(value, metric)
        for value, metric in zip(
            comparison_df["MTL V2"],
            comparison_df["Metric"]
        )
    ]

    def highlight_best(row):

        styles = [""] * len(row)

        original = comparison_df.iloc[row.name]

        stl_value = original["STL V5"]
        mtl_value = original["MTL V2"]

        if pd.isna(stl_value) or pd.isna(mtl_value):
            return styles

        direction = metric_direction(original["Metric"])

        stl_is_better = (
            stl_value < mtl_value
            if direction == "lower"
            else stl_value > mtl_value
        )

        is_tie = np.isclose(stl_value, mtl_value)

        green_style = (
            "background-color: #dcfce7; "
            "color: #166534; "
            "font-weight: bold;"
        )

        stl_index = row.index.get_loc("STL V5")
        mtl_index = row.index.get_loc("MTL V2")

        if is_tie:
            styles[stl_index] = green_style
            styles[mtl_index] = green_style

        elif stl_is_better:
            styles[stl_index] = green_style

        else:
            styles[mtl_index] = green_style

        return styles

    styled_df = display_df.style.apply(
        highlight_best,
        axis=1
    )

    st.dataframe(
        styled_df,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Green indicates the better result for each metric. "
        "Higher is better for accuracy, F1, precision, recall and AUC; "
        "lower is better for loss, error and latency."
    )


# ============================================================
# COMPARISON GRAPH — ACCURACY AND MACRO F1 ONLY
# ============================================================

def find_graph_metric(comparison_df, metric_type):

    if comparison_df.empty:
        return pd.DataFrame()

    metric_names = comparison_df["Metric"].map(normalise_column)

    if metric_type == "accuracy":

        mask = metric_names.apply(
            lambda name: (
                name in ["acc", "accuracy", "accuracy_score", "acc_score"]
                or name.endswith("_accuracy")
                or name.endswith("_accuracy_score")
                or name.endswith("_acc")
                or name.endswith("_acc_score")
            )
        )

    elif metric_type == "macro_f1":

        mask = metric_names.apply(
            lambda name: (
                "macro_f1" in name
                or "f1_macro" in name
                or "f1score_macro" in name
            )
        )

    elif metric_type == "micro_f1":

        mask = metric_names.apply(
            lambda name: (
                "micro_f1" in name
                or "f1_micro" in name
                or "f1score_micro" in name
            )
        )

    else:
        return pd.DataFrame()

    return comparison_df[mask].copy()


def plot_comparison_metrics(comparison_df):

    if comparison_df.empty:
        st.warning("No comparison metrics available.")
        return

    accuracy_df = find_graph_metric(comparison_df, "accuracy")
    macro_f1_df = find_graph_metric(comparison_df, "macro_f1")
    micro_f1_df = find_graph_metric(comparison_df, "micro_f1")

    # Existing Accuracy graph logic preserved.
    if not micro_f1_df.empty:

        distraction_micro = micro_f1_df[
            micro_f1_df["Task"] == "distraction"
        ]

        if not distraction_micro.empty:

            distraction_row = distraction_micro.iloc[0].copy()
            distraction_row["Metric"] = "accuracy"

            accuracy_df = pd.concat(
                [
                    accuracy_df,
                    pd.DataFrame([distraction_row])
                ],
                ignore_index=True
            )

    tasks = ["drowsiness", "distraction", "gaze"]

    task_labels = [
        TASK_NAMES[task]
        for task in tasks
    ]

    # Only two graphs are displayed: Accuracy and Macro F1.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    x = np.arange(len(tasks))
    width = 0.34

    graph_configs = [
        (axes[0], accuracy_df, "Accuracy", "Accuracy (%)"),
        (axes[1], macro_f1_df, "Macro F1", "Macro F1 (%)")
    ]

    for ax, metric_df, title, ylabel in graph_configs:

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            color="#10243b"
        )

        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(
            task_labels,
            rotation=12,
            ha="right"
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25
        )

        ax.set_axisbelow(True)

        if metric_df.empty:

            ax.text(
                0.5,
                0.5,
                f"No {title} data available",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

            ax.set_ylim(0, 105)
            continue

        grouped = (
            metric_df.groupby("Task")[["STL V5", "MTL V2"]]
            .mean()
        )

        stl_values = []
        mtl_values = []

        for task in tasks:

            if task in grouped.index:
                stl_values.append(grouped.loc[task, "STL V5"])
                mtl_values.append(grouped.loc[task, "MTL V2"])
            else:
                stl_values.append(np.nan)
                mtl_values.append(np.nan)

        stl_values = np.array(stl_values, dtype=float)
        mtl_values = np.array(mtl_values, dtype=float)

        combined = np.concatenate([
            stl_values[~np.isnan(stl_values)],
            mtl_values[~np.isnan(mtl_values)]
        ])

        if len(combined) > 0 and np.nanmax(np.abs(combined)) <= 1:
            stl_values *= 100
            mtl_values *= 100

        bars1 = ax.bar(
            x - width / 2,
            np.nan_to_num(stl_values, nan=0),
            width,
            label="STL V5",
            color="#2563eb"
        )

        bars2 = ax.bar(
            x + width / 2,
            np.nan_to_num(mtl_values, nan=0),
            width,
            label="MTL V2",
            color="#ffc21a"
        )

        for index, value in enumerate(stl_values):

            if np.isnan(value):
                bars1[index].set_visible(False)

                ax.annotate(
                    "N/A",
                    (x[index] - width / 2, 2),
                    ha="center",
                    fontsize=8,
                    color="#69809a"
                )

            else:
                ax.annotate(
                    f"{value:.1f}",
                    (
                        bars1[index].get_x()
                        + bars1[index].get_width() / 2,
                        value
                    ),
                    ha="center",
                    va="bottom",
                    fontsize=8
                )

        for index, value in enumerate(mtl_values):

            if np.isnan(value):
                bars2[index].set_visible(False)

                ax.annotate(
                    "N/A",
                    (x[index] + width / 2, 2),
                    ha="center",
                    fontsize=8,
                    color="#69809a"
                )

            else:
                ax.annotate(
                    f"{value:.1f}",
                    (
                        bars2[index].get_x()
                        + bars2[index].get_width() / 2,
                        value
                    ),
                    ha="center",
                    va="bottom",
                    fontsize=8
                )

        ax.set_ylim(0, 105)
        ax.legend(frameon=False)

    fig.tight_layout()

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


# ============================================================
# RESEARCH PAGE — OVERALL OBSERVATIONS
# ============================================================

def get_preferred_metric(task, comparison_df):

    task_rows = comparison_df[
        comparison_df["Task"] == task
    ].copy()

    if task_rows.empty:
        return None

    metric_names = task_rows["Metric"].map(normalise_column)

    preferred_patterns = [
        ["macro_f1", "f1_macro"],
        ["f1_score", "f1"],
        ["accuracy", "acc"]
    ]

    for patterns in preferred_patterns:

        for pattern in patterns:

            matching = task_rows[
                metric_names.str.contains(
                    pattern,
                    regex=False
                )
            ]

            if not matching.empty:
                return matching.iloc[0]

    return task_rows.iloc[0]


def create_overall_observations(comparison_df):

    if comparison_df.empty:

        st.warning(
            "Overall observations cannot be generated because "
            "the evaluation metrics could not be interpreted."
        )

        return

    st.markdown("### Overall observations")

    st.write(
        "The following observations are generated from the "
        "held-out test-set metrics in the project's CSV file. "
        "Each task is considered separately rather than declaring "
        "one model the overall winner."
    )

    task_observations = []

    for task in TASKS:

        row = get_preferred_metric(task, comparison_df)

        if row is None:
            continue

        metric = str(row["Metric"])
        stl_value = row["STL V5"]
        mtl_value = row["MTL V2"]
        best = row["Best-performing model"]

        if pd.isna(stl_value) or pd.isna(mtl_value):
            continue

        metric_name = metric_display_name(metric)

        st.markdown(f"**{TASK_NAMES[task]}**")

        st.write(
            f"Using **{metric_name}** as the comparison metric, "
            f"STL V5 scored **{metric_display_value(stl_value, metric)}** "
            f"and MTL V2 scored "
            f"**{metric_display_value(mtl_value, metric)}**."
        )

        if best == "Tie":

            st.write(
                "Both models achieved the same value for this metric."
            )

        elif best == "STL V5":

            st.write(
                "STL V5 performed better on this task for the selected "
                "metric. This result is consistent with the possibility "
                "that a task-specific model benefits from specialising "
                "its learning for an individual task. The metric alone "
                "does not prove that specialisation caused the difference."
            )

        elif best == "MTL V2":

            st.write(
                "MTL V2 performed better on this task for the selected "
                "metric. This result is consistent with the possibility "
                "that shared representations benefit this task. "
                "However, the metric alone does not prove positive "
                "transfer between tasks."
            )

        task_observations.append({
            "task": task,
            "best": best
        })

    efficiency_rows = comparison_df[
        comparison_df["Metric"].map(
            lambda metric: any(
                keyword in normalise_column(metric)
                for keyword in [
                    "latency",
                    "inference_time",
                    "time_ms",
                    "fps",
                    "throughput"
                ]
            )
        )
    ]

    if not efficiency_rows.empty:

        st.markdown("**Computational efficiency**")

        for _, row in efficiency_rows.iterrows():

            metric = str(row["Metric"])
            stl_value = row["STL V5"]
            mtl_value = row["MTL V2"]

            if pd.isna(stl_value) or pd.isna(mtl_value):
                continue

            best = row["Best-performing model"]

            st.write(
                f"For {metric_display_name(metric)}, "
                f"STL V5 recorded {metric_display_value(stl_value, metric)} "
                f"and MTL V2 recorded "
                f"{metric_display_value(mtl_value, metric)}. "
                f"{best} performed better for this measured efficiency metric."
            )

    else:

        st.caption(
            "No latency, inference-time, FPS or throughput metric was "
            "recognised in the CSV. Therefore, no measured efficiency "
            "winner is reported here."
        )

    if task_observations:

        st.markdown("**Overall interpretation**")

        winners = {
            "STL V5": sum(
                item["best"] == "STL V5"
                for item in task_observations
            ),
            "MTL V2": sum(
                item["best"] == "MTL V2"
                for item in task_observations
            ),
            "Tie": sum(
                item["best"] == "Tie"
                for item in task_observations
            )
        }

        st.write(
            f"Across the tasks with usable comparison metrics, "
            f"STL V5 performed better in {winners['STL V5']} task(s), "
            f"MTL V2 performed better in {winners['MTL V2']} task(s), "
            f"and {winners['Tie']} task(s) had equal values for the "
            f"selected metric."
        )

        st.write(
            "These results should be interpreted task by task. "
            "A model performing better on one task does not mean "
            "it is universally better across all three tasks."
        )

    st.caption(
        "These observations describe measured associations in the "
        "reported test results. They do not establish the cause of "
        "performance differences."
    )


# ============================================================
# NAVIGATION HEADER — ORIGINAL LAYOUT
# ============================================================

st.markdown("""
<div class="topbar">
Research prototype · DMD dataset · RGB video
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.2, 3])

with left:
    st.markdown("""
    <div class="logo">
        <div class="traffic">
            <i></i><i></i><i></i>
        </div>
        <div>
            DRIVER <b>MIND</b>
            <small>DRIVER STATE MONITORING</small>
        </div>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.radio(
        "Navigation",
        PAGES,
        key="page",
        horizontal=True,
        label_visibility="collapsed"
    )

page = st.session_state.page

st.write("")


# ============================================================
# HOME / LANDING PAGE — ORIGINAL LAYOUT
# ============================================================

if page == "Home":

    left, right = st.columns([1.1, 1])

    with left:

        st.markdown("""
        <div class="hero">
            <div class="hero-title">
                Intelligent driver monitoring.<br>
                <span>Made lightweight.</span>
            </div>
            <div class="lane"></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        Monitor three important driver states using one
        RGB video input.

        - Drowsiness detection
        - Distraction and behaviour recognition
        - Gaze and attention monitoring
        """)

        st.write("")

        st.button(
            "Analyse a video →",
            on_click=navigate,
            args=("Analyse",),
            type="primary"
        )

    with right:

        st.markdown("""
        <div class="panel panel-blue">
            <h3>DRIVER MIND</h3>
            <p>Lightweight Temporal Multi-Task Framework
            for Driver State Monitoring</p>
            <div style="background:#293344;padding:18px;
            border-radius:12px;color:white;">
                <div style="color:#ffc21a;font-weight:800;">
                    LIVE SYSTEM OVERVIEW
                </div>
                <br>
                <div style="background:#f5f8fc;color:#10243b;
                padding:16px;border-radius:8px;">
                    <b>RGB Video Input</b>
                    <hr>
                    <b>MobileNetV3-Small</b>
                    <br><br>
                    <b>Temporal Transformer</b>
                    <hr>
                    <div style="display:flex;gap:8px;flex-wrap:wrap;">
                        <span style="background:#dbeafe;padding:8px;
                        border-radius:6px;">Drowsiness</span>
                        <span style="background:#fef3c7;padding:8px;
                        border-radius:6px;">Distraction</span>
                        <span style="background:#dcfce7;padding:8px;
                        border-radius:6px;">Gaze</span>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Three monitoring tasks")

    c1, c2, c3 = st.columns(3)

    for col, title, description in [
        (c1, "Drowsiness", "Recognises alert and drowsy states."),
        (c2, "Distraction", "Identifies driver behaviours."),
        (c3, "Gaze", "Estimates road-looking attention.")
    ]:
        with col:
            st.markdown(
                f"""
                <div class="panel">
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# ANALYSE PAGE — ORIGINAL LAYOUT
# ============================================================

elif page == "Analyse":

    st.title("Analyse a video")

    st.markdown(
        '<p class="muted">Upload an RGB driver video and compare '
        'the predictions from STL V5 and MTL V2.</p>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Upload driver video",
        type=["mp4", "avi", "mov", "mkv"],
        key=f"video_upload_{st.session_state.uploader_version}"
    )

    if uploaded is not None:

        if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error("Video exceeds the 500 MB upload limit.")

        else:
            try:
                path, file_hash = save_upload(uploaded)

                existing = st.session_state.video

                if existing is None or existing["hash"] != file_hash:

                    info = get_video_info(path)

                    if existing:
                        Path(existing["path"]).unlink(missing_ok=True)

                    st.session_state.video = {
                        "hash": file_hash,
                        "signature": (uploaded.name, file_hash),
                        "name": uploaded.name,
                        "path": path,
                        "info": info
                    }

                    st.session_state.results = None

            except Exception as err:
                st.error(str(err))

    video = st.session_state.video

    if video and Path(video["path"]).exists():

        info = video["info"]

        st.markdown("### Video information")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Duration", f"{info['duration']:.1f} s")
        c2.metric(
            "Resolution",
            f"{info['width']} × {info['height']}"
        )
        c3.metric("FPS", f"{info['fps']:.2f}")
        c4.metric("Frames", f"{info['frames']:,}")

        st.write("")

        st.video(video["path"])

        a, b = st.columns([1, 4])

        with a:
            st.button(
                "Remove video",
                on_click=remove_video
            )

        with st.expander("RGB frame preview"):

            try:
                images = get_preview_frames(video["path"])

                cols = st.columns(4)

                for i, (idx, image) in enumerate(images):
                    cols[i % 4].image(
                        image,
                        caption=f"Frame {idx}",
                        width="stretch"
                    )

            except Exception as err:
                st.warning(str(err))

        st.divider()

        st.markdown("### Results")

        if st.button(
            "Calculate Results",
            type="primary",
            width="stretch"
        ):

            runner = load_inference()

            if runner:
                with st.spinner(
                    "Running STL V5 and MTL V2. Please wait..."
                ):
                    result = run_comparison(
                        runner,
                        video["path"]
                    )

                    st.session_state.results = {
                        "signature": video["signature"],
                        **result
                    }

        result = st.session_state.results

        if (
            result is not None
            and result.get("signature") == video["signature"]
        ):

            for tag, title in [
                ("stl", "STL V5"),
                ("mtl", "MTL V2")
            ]:
                if result[tag]["error"]:
                    st.error(
                        f"{title}: {result[tag]['error']}"
                    )

            st.markdown("#### Prediction comparison")

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    st.markdown("### STL V5")

                    st.markdown(
                        '<div style="height:4px;background:#2563eb;'
                        'border-radius:4px;margin-bottom:16px;"></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown("**Drowsiness**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['stl']['data'], 'drowsiness')))}"
                    )

                    st.divider()

                    st.markdown("**Distraction and Behaviour**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['stl']['data'], 'distraction')))}"
                    )

                    st.divider()

                    st.markdown("**Gaze and Attention**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['stl']['data'], 'gaze')))}"
                    )

            with right:

                with st.container(border=True):

                    st.markdown("### MTL V2")

                    st.markdown(
                        '<div style="height:4px;background:#ffc21a;'
                        'border-radius:4px;margin-bottom:16px;"></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown("**Drowsiness**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['mtl']['data'], 'drowsiness')))}"
                    )

                    st.divider()

                    st.markdown("**Distraction and Behaviour**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['mtl']['data'], 'distraction')))}"
                    )

                    st.divider()

                    st.markdown("**Gaze and Attention**")

                    st.markdown(
                        f"### {escape(str(display_prediction(result['mtl']['data'], 'gaze')))}"
                    )

            st.markdown("#### Prediction timelines")

            for task in TASKS:

                with st.expander(TASK_NAMES[task]):

                    ca, cb = st.columns(2)

                    for col, tag, name in [
                        (ca, "stl", "STL V5"),
                        (cb, "mtl", "MTL V2")
                    ]:

                        with col:

                            st.markdown(f"**{name}**")

                            model_data = result[tag]["data"] or {}
                            task_data = model_data.get(task, {})
                            timeline = task_data.get("timeline")

                            if timeline:

                                display_timeline_percentages(
                                    task,
                                    timeline
                                )

                                st.divider()

                                st.markdown("**Prediction timeline**")

                                clean_timeline = []

                                for item in timeline:

                                    if isinstance(item, dict):

                                        clean_timeline.append({
                                            key: value
                                            for key, value in item.items()
                                            if "confidence" not in key.lower()
                                            and "probability" not in key.lower()
                                        })

                                    else:
                                        clean_timeline.append(item)

                                st.dataframe(
                                    pd.DataFrame(clean_timeline),
                                    hide_index=True,
                                    width="stretch"
                                )

                            else:
                                st.caption("No timeline returned.")

        else:

            st.info(
                "Your video is ready. Click Calculate Results "
                "to run the trained models."
            )

    else:

        st.info("Upload a driver video to begin analysis.")


# ============================================================
# EVALUATION PAGE — ORIGINAL LAYOUT PRESERVED
# ============================================================

elif page == "Evaluation":

    st.title("Model Evaluation")

    st.markdown(
        '<p class="muted">Compare STL V5 and MTL V2 using '
        'the measured held-out test-set results.</p>',
        unsafe_allow_html=True
    )

    metrics_df = None
    comparison_df = pd.DataFrame()

    st.markdown("### Held-out test-set metrics")

    if METRICS_FILE.exists():

        try:
            metrics_df = pd.read_csv(METRICS_FILE)

            st.dataframe(
                metrics_df,
                hide_index=True,
                width="stretch"
            )

            comparison_df = build_comparison_table(metrics_df)

        except Exception as err:
            st.error(f"Could not read metrics CSV: {err}")

    else:

        st.warning(
            "Metrics file not found: "
            "outputs/final_results_v1/consolidated_test_metrics.csv"
        )

    st.markdown("### Best-performing model by task and metric")

    if metrics_df is not None:
        display_comparison_table(comparison_df)

    else:
        st.info(
            "The comparison table will appear when the held-out "
            "metrics CSV is available."
        )

    st.divider()

    st.markdown("### STL V5 vs MTL V2 performance")

    # Generate the graph from the same parsed CSV values
    # used by the comparison table.
    if not comparison_df.empty:
        plot_comparison_metrics(comparison_df)
    else:
        show_project_image(
            COMPARISON_GRAPH,
            "STL V5 vs MTL V2 performance comparison"
        )

    st.divider()

    st.markdown("### Confusion matrices")

    show_project_image(
        CONFUSION_MATRIX_GRAPH,
        "Held-out test-set confusion matrices"
    )

    st.markdown("### Grad-CAM visualisations")

    st.markdown(
        '<p class="muted">Visual explanation of spatial CNN '
        'activations for each driver-monitoring task.</p>',
        unsafe_allow_html=True
    )

    gradcam_models = {
        "STL V5": {
            "Drowsiness": GRADCAM_DIR / "stl" / "drowsiness.png",
            "Distraction": GRADCAM_DIR / "stl" / "distraction.png",
            "Gaze and Attention": GRADCAM_DIR / "stl" / "gaze.png"
        },

        "MTL V2": {
            "Drowsiness": GRADCAM_DIR / "mtl_v2" / "drowsiness.png",
            "Distraction": GRADCAM_DIR / "mtl_v2" / "distraction.png",
            "Gaze and Attention": GRADCAM_DIR / "mtl_v2" / "gaze.png"
        }
    }

    for model_name, task_images in gradcam_models.items():

        st.markdown(f"#### {model_name}")

        col1, col2, col3 = st.columns(3)

        for col, (task_name, image_path) in zip(
            [col1, col2, col3],
            task_images.items()
        ):

            with col:

                st.markdown(f"**{task_name}**")

                show_project_image(
                    image_path,
                    f"{model_name} — {task_name}"
                )

        st.divider()

    st.caption(
        "Grad-CAM visualises spatial CNN activations. "
        "It does not independently explain the complete "
        "temporal Transformer decision."
    )


# ============================================================
# RESEARCH PAGE — ORIGINAL LAYOUT PRESERVED
# ============================================================

elif page == "Research":

    st.title("Research overview")

    st.markdown(
        "### A Lightweight Temporal Multi-Task Framework "
        "for Driver State Monitoring"
    )

    st.markdown("""
    DRIVER MIND investigates whether multiple driver-monitoring
    tasks can share one lightweight temporal model while
    maintaining predictive performance and reducing
    computational requirements.
    """)

    st.markdown("### Proposed architecture")

    st.markdown("""
    <div class="architecture">
        <span>RGB Video</span><em>→</em>
        <span>MobileNetV3-Small</span><em>→</em>
        <span>Temporal Transformer</span><em>→</em>
        <span>Shared Representation</span><em>→</em>
        <span>Three Task Heads</span>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### STL V5")

        st.write("""
        Three independent single-task models:

        - Drowsiness model
        - Distraction model
        - Gaze model

        Each task uses its own trained model.
        """)

    with c2:

        st.markdown("### MTL V2")

        st.write("""
        One shared multi-task model:

        - Shared lightweight CNN
        - Temporal Transformer
        - Drowsiness head
        - Distraction head
        - Gaze head
        """)

    st.markdown("### Dataset")

    st.write(
        "Driver Monitoring Dataset (DMD), using RGB driver-facing "
        "video for the three monitoring tasks."
    )

    st.markdown("### Research focus")

    st.write("""
    - Predictive performance
    - Computational efficiency
    - Positive transfer between tasks
    - Task interference
    - Accuracy–efficiency trade-off
    """)

    st.divider()

    if METRICS_FILE.exists():

        try:
            research_metrics_df = pd.read_csv(METRICS_FILE)

            research_comparison_df = build_comparison_table(
                research_metrics_df
            )

            create_overall_observations(
                research_comparison_df
            )

        except Exception as err:

            st.warning(
                f"Could not generate research observations: {err}"
            )

    else:

        st.warning(
            "Overall observations are unavailable because the "
            "held-out test metrics CSV was not found."
        )

    st.info(
        "DRIVER MIND is a research prototype, "
        "not a certified automotive safety system."
    )