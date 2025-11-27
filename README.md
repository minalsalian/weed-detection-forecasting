🌱 AI-Based Multi-Class Weed Detection & 5-Day Forecasting System
This project implements an end-to-end AI-powered weed monitoring system using YOLOv8 for multi-class weed detection and a simple exponential forecasting model for predicting weed growth over the next 5 days.
A user-friendly Flask web application allows image upload, displays detection results, and shows a growth forecast table.

🚀 Features
Detects 7 weed species using YOLOv8s
Supports images from greenhouse environments

Generates:
Annotated detection image
Weed count table
5-day forecast table (10% daily growth)
Simple and clean Flask UI
Fast inference, works on CPU/GPU
Easy to extend and deploy

🧠 Model Used
YOLOv8s
Anchor-free object detection
Lightweight & fast
Trained for 60 epochs
Image size: 640 × 640
Batch size: 16

📦 Tech Stack
Category	Tools
ML / AI	YOLOv8s (Ultralytics)
Backend	Flask
Frontend	HTML, CSS
Deployment	Localhost / VS Code
Dataset	PSA Weed-AI Dataset (COCO Format)
Forecasting	Exponential Growth Model
🖼 System Architecture
User Upload (Flask UI)
        ↓
Backend Controller (Flask)
        ↓
YOLOv8 Detection Engine
        ↓
Weed Count Extraction
        ↓
Forecast Engine (5-day exponential growth)
        ↓
Final Output (Annotated Image + Tables)

📊 Forecasting Formula

Weed count predicted using exponential growth:
C^d​=C0​×(1+0.10)d
Where:
C₀ = current weed count
d = day number (1–5)

10% = chosen as standard short-term greenhouse weed growth rate

🗂 Project Structure
weed_detection_app/
│── app.py
│── requirements.txt
│── static/
│     ├── uploads/
│     └── output/
│── templates/
│     └── index.html
│── .gitignore
└── README.md

⚙️ Installation
1. Clone the Repository
git clone https://github.com/YOUR-USERNAME/weed-detection-forecasting.git
cd weed-detection-forecasting

2. Create Virtual Environment
python -m venv venv
source venv/bin/activate     (Linux/Mac)
venv\Scripts\activate        (Windows)

3. Install Dependencies
pip install -r requirements.txt

4. Download YOLO Model
Place best.pt inside project folder.

▶️ Run the Web Application
python app.py


Then open in browser:
👉 http://127.0.0.1:5000/

📈 Training Performance
Metric	Value
Precision	0.90+
Recall	0.93+
mAP50	0.95
mAP50–95	0.69

📚 Dataset
Precision Sustainable Agriculture (PSA) Weed-AI Dataset

License: CC-BY 4.0
Attribution is required when using images.

🔮 Future Enhancements
Drone-based real-time detection
Semantic segmentation (YOLOv8-Seg)
Cloud-based deployment
Field-level geospatial mapping
Mobile app version

📝 License

This project is for educational use.
Dataset follows CC-BY 4.0 license from Weed-AI.