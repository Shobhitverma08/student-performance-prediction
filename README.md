# 🎓 STUDYPREP - Student Performance & Productivity Suite

A connected, state-of-the-art educational application built with **Python**, **Streamlit**, **SQLite**, and **Scikit-Learn** trained on `Student_Performance.csv`.

---

## 📌 STUDYPREP Architecture & Connected Flow

```
┌─────────────────────────┐
│   📋 To-Do & Study      │  ---> Plan daily study hours, PYQs & recovery sleep
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 🎯 Target Prediction    │  ---> STUDYPREP AI Engine predicts Passing Probability %
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  📊 Analyze & History   │  ---> Track priority feature weights & daily history
└─────────────────────────┘
```

---

## 🔥 STUDYPREP High-Priority Model Matrix

| Feature Name | Priority Weight | Focus Area |
| :--- | :--- | :--- |
| **`Hours Studied`** | **38.0%** (Top Priority) | Daily revision time & study effort |
| **`Sample Question Papers Practiced` (PYQs)** | **25.0%** (High Priority) | Mock paper practice & exam technique |
| **`Sleep Hours`** | **20.0%** (High Priority) | Memory consolidation & recovery |
| **`Previous Scores`** | **12.0%** | Historical test background |
| **`Extracurricular Activities`** | **5.0%** | Balanced lifestyle |

---

## 🛠️ Installation & Execution

### 1. Standard Local Launch
```bash
# Install Dependencies
pip install -r requirements.txt

# Train STUDYPREP Model
python train_model.py

# Launch STUDYPREP App
streamlit run app.py
```

### 📱 2. Run / Access on Another Device (Phone, Tablet, Laptop)
To access the app on another device connected to the same Wi-Fi network:

```bash
# Run the automated network launcher
python run_network.py
```
*(Or double-click `run_network.bat` on Windows)*

Open any browser on your phone/tablet/laptop and enter:
👉 **`http://192.168.0.118:8501`** *(or the local IP printed by the script)*

