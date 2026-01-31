# Cellular Network Simulation on Grid Roads (Manhattan Mobility)

## 📌 Overview
This project simulates a **cellular mobile network** in an urban environment where:

- **User Equipments (UEs)** move according to a **Manhattan (grid-road) mobility model**
- **Ground Base Stations (BSs)** are always **Non-Line-of-Sight (NLOS)**
- **UAV Base Stations (UAV-BSs)** (optional) are always **Line-of-Sight (LOS)**
- The system models **handover**, **SINR**, **packet loss**, and **correlated shadow fading**

The simulator is designed for **urban cellular network analysis**, especially for studying the impact of **UAV-assisted coverage**.

---

## 🗺️ Key Features

### 🚶 UE Mobility Model
- Movement restricted to **grid roads**
- UEs **only turn at intersections**
- Allowed directions: **East / West / North / South**
- **Stop-and-go behavior**:
  - After a fixed number of turns (default: 3), the UE stops
  - Stops for a predefined duration
  - Gradually ramps up speed back to normal

---

### 📡 Network Model

#### Ground Base Stations
- Fixed locations (hexagonal layout)
- Always **NLOS**
- Path loss exponent: **4.1**

#### UAV Base Stations (Optional)
- Deployed to cover the rectangular area
- Always **LOS**
- Configurable altitude, transmit power, and coverage radius
- Path loss exponent: **2.8**

#### Cell Association & Handover
- Serving BS selected based on **maximum received power (PRx)**
- **Hysteresis Margin (HOM)** used to prevent ping-pong handovers
- Candidate BS filtering with fallback to avoid connection drops

---

### 🌫️ Shadow Fading Model
- **Spatially correlated shadow fading**
- Correlation depends on **Manhattan distance (|dx| + |dy|)** instead of Euclidean distance
- Additional decorrelation penalty when the UE turns at intersections
- Shadow fading is cached per **(UE, BS)** pair

---

### 📊 Performance Metrics
For each UE at every simulation step, the following metrics are logged:
- UE position (x, y)
- Direction of movement
- Serving BS index
- Instantaneous received power (PRx)
- SINR (dB)
- Packet loss probability
- UE speed
- Handover events
- Connection status
- Outage streak length

---

## ▶️ How to Run

### 1️⃣ Requirements
```bash
Python >= 3.9
