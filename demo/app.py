
import os
import sys
import time
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify

PROJECT_DIR = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_DIR)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.inference import ModelPredictor
from src.xml_catalog import XMLCatalog

FEATURES = [
    "start_slot", "duration", "class_limit", "room_capacity",
    "time_penalty", "room_penalty",
    "day_0", "day_1", "day_2", "day_3",
    "day_4", "day_5", "day_6"
]

app = Flask(__name__, template_folder="templates")

print("Loading trained model...", flush=True)
predictor = ModelPredictor(
    project_dir=PROJECT_DIR,
    use_shap=False
)
print("Trained model loaded successfully.", flush=True)

print("Loading XML timetable catalog...", flush=True)
catalog = XMLCatalog(PROJECT_DIR)
print("XML catalog loaded successfully.", flush=True)


def error_response(message, status=400):
    return jsonify({
        "success": False,
        "error": message
    }), status


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "model_loaded": True,
        "catalog_loaded": True,
        "features": FEATURES
    })


@app.route("/api/instances", methods=["GET"])
def get_instances():
    return jsonify({
        "success": True,
        "instances": catalog.get_instances()
    })


@app.route("/api/catalog/courses", methods=["GET"])
def get_courses():
    instance_id = request.args.get("instance")

    if not instance_id:
        return error_response("Instance is required.")

    try:
        return jsonify({
            "success": True,
            "courses": catalog.get_courses(instance_id)
        })
    except KeyError as exc:
        return error_response(str(exc).strip("'"))


@app.route("/api/catalog/classes", methods=["GET"])
def get_classes():
    instance_id = request.args.get("instance")
    course_id = request.args.get("course")

    if not instance_id or not course_id:
        return error_response("Instance and course are required.")

    try:
        return jsonify({
            "success": True,
            "classes": catalog.get_classes(instance_id, course_id)
        })
    except KeyError as exc:
        return error_response(str(exc).strip("'"))


@app.route("/api/catalog/options", methods=["GET"])
def get_class_options():
    instance_id = request.args.get("instance")
    course_id = request.args.get("course")
    class_id = request.args.get("class")

    if not all([instance_id, course_id, class_id]):
        return error_response(
            "Instance, course and class are required."
        )

    try:
        selected_class = catalog.get_class(
            instance_id, course_id, class_id
        )

        return jsonify({
            "success": True,
            "class": {
                "class_id": selected_class["class_id"],
                "class_limit": selected_class["class_limit"],
                "config_id": selected_class["config_id"],
                "subpart_id": selected_class["subpart_id"]
            },
            "rooms": selected_class["rooms"],
            "times": selected_class["times"]
        })

    except KeyError as exc:
        return error_response(str(exc).strip("'"))


def run_prediction(values):
    if len(values) != len(FEATURES):
        raise ValueError("Incorrect number of model features.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Feature values must be finite.")

    days = values[6:13]

    if any(day not in (0, 1) for day in days) or sum(days) < 1:
        raise ValueError("At least one valid weekday must be selected.")

    started = time.perf_counter()
    result = predictor.predict(values)
    latency_ms = (time.perf_counter() - started) * 1000

    probability = float(result["suitable_probability"])
    prediction = int(result["prediction"])

    return {
        "success": True,
        "prediction": prediction,
        "prediction_label": result["prediction_label"],
        "suitable_probability": probability,
        "unsuitable_probability": 1.0 - probability,
        "latency_ms": round(latency_ms, 3)
    }


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return error_response("Invalid JSON input.")

        missing = [feature for feature in FEATURES if feature not in data]

        if missing:
            return jsonify({
                "success": False,
                "error": "Missing features.",
                "missing_features": missing
            }), 400

        try:
            values = [float(data[feature]) for feature in FEATURES]
        except (ValueError, TypeError):
            return error_response("Feature values must be numeric.")

        return jsonify(run_prediction(values))

    except ValueError as exc:
        return error_response(str(exc))
    except Exception as exc:
        app.logger.exception("Prediction error")
        return error_response(str(exc), 500)


@app.route("/api/predict-selected", methods=["POST"])
def predict_selected():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return error_response("Invalid JSON input.")

        required = [
            "instance_id", "course_id", "class_id",
            "room_id", "time_option_id"
        ]

        missing = [key for key in required if key not in data]

        if missing:
            return jsonify({
                "success": False,
                "error": "Missing selection fields.",
                "missing_fields": missing
            }), 400

        instance_id = str(data["instance_id"])
        course_id = str(data["course_id"])
        class_id = str(data["class_id"])
        room_id = str(data["room_id"])

        try:
            time_option_id = int(data["time_option_id"])
        except (ValueError, TypeError):
            return error_response("Invalid time option ID.")

        selected_class = catalog.get_class(
            instance_id, course_id, class_id
        )

        selected_room = next(
            (
                room for room in selected_class["rooms"]
                if room["room_id"] == room_id
            ),
            None
        )

        if selected_room is None:
            return error_response(
                "The selected room is not allowed for this class."
            )

        selected_time = next(
            (
                option for option in selected_class["times"]
                if option["time_option_id"] == time_option_id
            ),
            None
        )

        if selected_time is None:
            return error_response(
                "The selected time option is not allowed for this class."
            )

        days_pattern = selected_time["days_pattern"]

        values = [
            selected_time["start_slot"],
            selected_time["duration"],
            selected_class["class_limit"],
            selected_room["room_capacity"],
            selected_time["time_penalty"],
            selected_room["room_penalty"],
            *[int(day) for day in days_pattern]
        ]

        result = run_prediction(values)

        result["selection"] = {
            "instance_id": instance_id,
            "course_id": course_id,
            "class_id": class_id,
            "class_limit": selected_class["class_limit"],
            "room_id": room_id,
            "room_capacity": selected_room["room_capacity"],
            "room_penalty": selected_room["room_penalty"],
            "time_option_id": time_option_id,
            "days_pattern": days_pattern,
            "start_slot": selected_time["start_slot"],
            "duration": selected_time["duration"],
            "time_penalty": selected_time["time_penalty"],
            "weeks_pattern": selected_time["weeks_pattern"]
        }

        return jsonify(result)

    except KeyError as exc:
        return error_response(str(exc).strip("'"))
    except ValueError as exc:
        return error_response(str(exc))
    except Exception as exc:
        app.logger.exception("Selected prediction error")
        return error_response(str(exc), 500)


@app.after_request
def disable_browser_cache(response):
    response.headers["Cache-Control"] = (
        "no-store, no-cache, must-revalidate, max-age=0"
    )
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


if __name__ == "__main__":
    print("Starting Flask server on port 7862...", flush=True)
    app.run(
        host="0.0.0.0",
        port=7862,
        debug=False,
        use_reloader=False
    )
