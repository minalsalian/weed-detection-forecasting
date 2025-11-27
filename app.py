from flask import Flask, render_template, request
import os
from ultralytics import YOLO
import shutil
import cv2
import numpy as np
import math

app = Flask(__name__)
model = YOLO("best_psa_yolo_v8s.pt")

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/output"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    result_img = None
    detections = {}
    forecast_data = {}
    no_detections = True

    if request.method == "POST":
        file = request.files["file"]
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        # reset output folder
        if os.path.exists(OUTPUT_FOLDER):
            shutil.rmtree(OUTPUT_FOLDER)
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        # run YOLO prediction (do not rely on model.save locations)
        results = model.predict(
            source=filepath,
            save=False,
            save_txt=False,
            save_conf=True,
            project=OUTPUT_FOLDER,
            name="result",
            exist_ok=True
        )

        # ensure result folder exists
        result_dir = os.path.join(OUTPUT_FOLDER, "result")
        os.makedirs(result_dir, exist_ok=True)

        # create annotated image(s) from results and save to result_dir
        print(f"Generating annotated image(s) into: {result_dir}")
        
        # Growth rates (% per day) for each weed species
        growth_rates = {
            "chenopodium album": 0.08,
            "amaranthus tuberculatus": 0.10,
            "taraxacum officinale": 0.04,
            "xanthium strumarium": 0.06,
            "amaranthus palmeri": 0.12,
            "default": 0.05
        }
        
        no_detections = True
        for i, r in enumerate(results):
            # debug: print brief result info
            try:
                # attempt to get number of boxes
                n_boxes = len(r.boxes)
            except Exception:
                try:
                    n_boxes = int(getattr(r.boxes, 'data').shape[0])
                except Exception:
                    n_boxes = 0
            print(f"Result {i}: detected boxes = {n_boxes}")
            # also print raw boxes object for deeper debugging
            try:
                print(repr(r.boxes))
            except Exception:
                pass

            if n_boxes > 0:
                no_detections = False
            try:
                annotated = r.plot()
            except Exception as e:
                print(f"Could not plot result {i}: {e}")
                annotated = None

            if annotated is None:
                continue
            
            # Extract detected classes and counts
            try:
                if hasattr(r, 'boxes') and r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0]) if hasattr(box.cls, '__getitem__') else int(box.cls)
                        cls_name = r.names.get(cls_id, f"class_{cls_id}").lower()
                        detections[cls_name] = detections.get(cls_name, 0) + 1
                        print(f"Detected: {cls_name}")
            except Exception as e:
                print(f"Could not extract class info: {e}")
            
            # Compute 5-day growth forecast
            days = 5
            for cls_name, count in detections.items():
                rate = growth_rates.get(cls_name, growth_rates["default"])
                future_count_float = count * ((1 + rate) ** days)
                # Use ceiling to round up, ensuring minimum growth of 1 plant
                future_count = max(count + 1, math.ceil(future_count_float))
                growth_pct = int((future_count - count) / count * 100) if count > 0 else 0
                forecast_data[cls_name] = {
                    "today": count,
                    "future": future_count,
                    "growth_pct": growth_pct
                }
                print(f"Forecast for {cls_name}: {count} → {future_count} in {days} days ({growth_pct}%)")


            # construct output filename
            base_name = os.path.splitext(file.filename)[0]
            out_name = f"annotated_{base_name}_{i}.jpg"
            out_path = os.path.join(result_dir, out_name)

            # save numpy array (RGB) using cv2 (convert to BGR) or PIL if needed
            try:
                if isinstance(annotated, np.ndarray):
                    # annotated returned by ultralytics is usually RGB
                    cv2.imwrite(out_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                else:
                    # fallback: try PIL-style save
                    annotated.save(out_path)
                print(f"Saved annotated image: {out_path}")
                # build relative path for url_for
                rel_path = os.path.relpath(out_path, start="static").replace("\\", "/")
                result_img = rel_path
                break
            except Exception as e:
                print(f"Failed to save annotated image {out_path}: {e}")
                continue

    return render_template("index.html", result_img=result_img, detections=detections, forecast_data=forecast_data, no_detections=no_detections)

if __name__ == "__main__":
    app.run(debug=True)
