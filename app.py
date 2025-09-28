import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO
import logging
import json
from datetime import datetime
import geocoder
import os
import base64

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration from environment variables
MODEL_PATH = os.environ.get('MODEL_PATH', 'best.pt')
MAX_DETECTIONS = int(os.environ.get('MAX_DETECTIONS', '50'))
DETECTION_CONFIDENCE = float(os.environ.get('DETECTION_CONFIDENCE', '0.3'))
DETECTION_COOLDOWN = int(os.environ.get('DETECTION_COOLDOWN', '10'))

# Load YOLO model
try:
    model = YOLO(MODEL_PATH)
    logger.info(f"YOLO model loaded successfully from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Error loading YOLO model from {MODEL_PATH}: {e}")
    model = None

# Global variables
detection_results = {
    "potholes": 0,
    "status": "ready",
    "message": "Ready for browser webcam detection",
    "current_location": None
}

# Store detected potholes
detected_potholes = []
DATA_FILE = "pothole_data.json"


def load_pothole_data():
    """Load pothole data from JSON file"""
    global detected_potholes
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'r') as f:
                loaded_data = json.load(f)
                detected_potholes = loaded_data[:MAX_DETECTIONS]
            logger.info(f"Loaded {len(detected_potholes)} pothole records")
    except Exception as e:
        logger.error(f"Error loading pothole data: {e}")
        detected_potholes = []


def save_pothole_data():
    """Save pothole data to JSON file"""
    try:
        with open(DATA_FILE, 'w') as f:
            json.dump(detected_potholes, f, indent=2)
    except Exception as e:
        logger.error(f"Error saving pothole data: {e}")


def get_current_location():
    """Get current geolocation using geocoder"""
    try:
        g = geocoder.ip('me')
        if g.ok:
            return {
                "latitude": g.latlng[0],
                "longitude": g.latlng[1],
                "address": g.address,
                "city": g.city,
                "country": g.country,
                "timestamp": datetime.now().isoformat()
            }
    except Exception as e:
        logger.error(f"Error getting location: {e}")

    return {
        "latitude": 0,
        "longitude": 0,
        "address": "Location unavailable",
        "city": "Unknown",
        "country": "Unknown",
        "timestamp": datetime.now().isoformat()
    }


def process_frame(frame_data, confidence_threshold=0.3):
    """Process frame with YOLO model and return results"""
    pothole_count = 0
    max_confidence = 0.0
    annotated_frame = frame_data

    if model is not None:
        try:
            # Run YOLO detection
            results = model(frame_data, imgsz=640, conf=confidence_threshold, verbose=False)

            for result in results:
                # Get annotated frame with bounding boxes
                annotated_frame = result.plot()
                pothole_count = len(result.boxes)

                # Get max confidence
                if result.boxes and len(result.boxes) > 0:
                    max_confidence = float(result.boxes.conf.max())

        except Exception as e:
            logger.error(f"Error in detection: {e}")
            pothole_count = 0

    return annotated_frame, pothole_count, max_confidence


def add_pothole_detection(location, confidence=0.0, pothole_count=0):
    """Add a new pothole detection to the list"""
    global detected_potholes

    detection = {
        "id": len(detected_potholes) + 1,
        "timestamp": datetime.now().isoformat(),
        "location": location,
        "confidence": round(confidence, 3),
        "pothole_count": pothole_count,
        "latitude": location.get("latitude", 0),
        "longitude": location.get("longitude", 0),
        "address": location.get("address", "Unknown"),
        "city": location.get("city", "Unknown")
    }

    # Check if this is a new detection
    is_new = True
    if detected_potholes:
        latest = detected_potholes[0]
        time_diff = (datetime.now() - datetime.fromisoformat(latest["timestamp"])).total_seconds()
        if time_diff < DETECTION_COOLDOWN and location.get("latitude") == latest["latitude"]:
            is_new = False

    if is_new and pothole_count > 0:
        detected_potholes.insert(0, detection)
        if len(detected_potholes) > MAX_DETECTIONS:
            detected_potholes = detected_potholes[:MAX_DETECTIONS]

        save_pothole_data()
        logger.info(f"New pothole detected: {pothole_count} potholes at {location.get('address', 'Unknown location')}")

    return is_new


@app.route('/')
def index():
    return render_template('home.html')


@app.route('/detection_data')
def detection_data():
    return jsonify(detection_results)


@app.route('/potholes_list')
def potholes_list():
    return jsonify({
        "potholes": detected_potholes[:20],
        "total_count": len(detected_potholes),
        "max_detections": MAX_DETECTIONS
    })


@app.route('/current_location')
def current_location():
    location = get_current_location()
    return jsonify({"location": location})


@app.route('/process_frame', methods=['POST'])
def process_frame_route():
    """Process frame from browser webcam"""
    try:
        # Get base64 image data from request
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400

        # Extract base64 image (remove data:image/jpeg;base64, prefix)
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)

        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        # Process frame with YOLO
        processed_frame, pothole_count, max_confidence = process_frame(frame, DETECTION_CONFIDENCE)

        # Update detection results
        detection_results["potholes"] = pothole_count

        if pothole_count > 0:
            location = get_current_location()
            detection_results["current_location"] = location
            add_pothole_detection(location, max_confidence, pothole_count)
            detection_results["message"] = f"Detected {pothole_count} potholes!"
            detection_results["status"] = "detected"
        else:
            detection_results["message"] = "No potholes detected"
            detection_results["status"] = "monitoring"

        # Convert processed frame back to base64
        _, buffer = cv2.imencode('.jpg', processed_frame)
        processed_image = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            "pothole_count": pothole_count,
            "processed_image": f"data:image/jpeg;base64,{processed_image}",
            "message": detection_results["message"]
        })

    except Exception as e:
        logger.error(f"Error processing frame: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/start_detection')
def start_detection():
    detection_results["status"] = "ready"
    detection_results["message"] = "Ready for webcam detection"
    return jsonify({
        "status": "ready",
        "message": "Webcam detection ready - allow camera access in browser"
    })


@app.route('/stop_detection')
def stop_detection():
    detection_results["potholes"] = 0
    detection_results["status"] = "stopped"
    detection_results["message"] = "Detection stopped"
    return jsonify({
        "status": "stopped",
        "message": "Detection stopped"
    })


@app.route('/clear_potholes')
def clear_potholes():
    global detected_potholes
    detected_potholes = []
    save_pothole_data()
    return jsonify({"message": "Pothole records cleared", "count": 0})


@app.route('/config')
def get_config():
    """Endpoint to show current configuration"""
    return jsonify({
        "model_path": MODEL_PATH,
        "max_detections": MAX_DETECTIONS,
        "detection_confidence": DETECTION_CONFIDENCE,
        "detection_cooldown": DETECTION_COOLDOWN
    })


if __name__ == '__main__':
    # Load existing pothole data
    load_pothole_data()

    logger.info("Starting Browser-Based Pothole Detection System")
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Loaded {len(detected_potholes)} previous detections")

    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)