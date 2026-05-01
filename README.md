# Smart Delivery Analytics & Prediction System

This project predicts food delivery time using distance, traffic, weather, time of day, and courier experience. It cleans a delivery dataset, trains a Linear Regression model, evaluates prediction error, and adds readable delivery insights such as delay risk, delivery difficulty, delay reasons, what-if analysis, and a visualization.

## Project Highlights

- Cleans and standardizes raw food delivery data.
- Encodes categorical values for machine learning.
- Trains a Linear Regression model with scikit-learn.
- Evaluates the model using Mean Absolute Error.
- Predicts delivery time for a sample order.
- Explains possible delay reasons in simple language.
- Generates a distance vs delivery time graph.

## Project Structure

| File | Purpose |
| --- | --- |
| `Smart Delivery Analytics Prediction System.ipynb` | Main notebook to present and run step by step |
| `kaggle_delivery_pipeline.py` | Python script that prepares the dataset, trains the model, predicts, and creates the graph |
| `Food_Delivery_Times.csv` | Original raw dataset |
| `cleaned_delivery_data.csv` | Cleaned dataset used by the notebook |
| `kaggle_distance_vs_delivery_time.png` | Saved visualization output |
| `CODE_EXPLANATION.md` | Block-by-block explanation for viva preparation |
| `requirements.txt` | Python libraries needed to run the project |

Local environment files such as `.venv/`, `.DS_Store`, `__pycache__/`, `.ipynb_checkpoints/`, and generated notebook logs are ignored with `.gitignore`.

## Tech Stack

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Dataset Columns

The raw Kaggle-style file contains:

| Raw column | Used as | Meaning |
| --- | --- | --- |
| `Distance_km` | `distance_km` | Distance between restaurant and customer |
| `Traffic_Level` | `traffic_level` | Low, Medium, or High traffic |
| `Weather` | `weather` | Clear or bad weather category |
| `Time_of_Day` | `time_of_day` | Morning, Afternoon, or Evening |
| `Courier_Experience_yrs` | `driver_rating` | Converted into a 1 to 5 driver rating |
| `Delivery_Time_min` | `actual_delivery_time` | Target value to predict |

## Machine Learning Approach

The project uses `LinearRegression` from scikit-learn because the output is a continuous number: delivery time in minutes.

Input features:

```text
distance_km
traffic_level
weather
time_of_day
driver_rating
```

Target:

```text
actual_delivery_time
```

Text values are encoded into numbers before training:

| Feature | Encoding |
| --- | --- |
| `traffic_level` | Low = 1, Medium = 2, High = 3 |
| `weather` | Clear = 0, Rain/bad weather = 1 |
| `time_of_day` | Morning = 1, Afternoon = 2, Evening = 3 |

## How To Run

Clone the repository and enter the project folder:

```bash
git clone https://github.com/SIDDARDHA2006/Smart-Delivery-Analytics-Prediction-System.git
cd Smart-Delivery-Analytics-Prediction-System
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Run the Python pipeline:

```bash
python kaggle_delivery_pipeline.py
```

To run the notebook:

```bash
jupyter notebook
```

Open:

```text
Smart Delivery Analytics Prediction System.ipynb
```

## Verified Script Output

The pipeline was tested successfully. Current model result:

```text
Mean Absolute Error : 8.56 minutes
Predicted Time      : 74.09 minutes
Expected Range      : 65.53 to 82.66 minutes
Delay Risk          : High
Difficulty          : Hard
Delivery Category   : Slow
```

## Main Workflow

1. Load the raw CSV dataset.
2. Fill missing values.
3. Select useful delivery columns.
4. Convert raw columns into clean project columns.
5. Encode categorical text values into numbers.
6. Split the dataset into training and testing data.
7. Train a Linear Regression model.
8. Evaluate error using Mean Absolute Error.
9. Predict delivery time for a sample order.
10. Add rule-based outputs such as risk, difficulty, category, and reasons.
11. Generate the distance vs delivery time graph.

## Sample Prediction Input

The notebook and script use this example order:

```python
sample_order = {
    "distance_km": 12.0,
    "traffic_level": "High",
    "weather": "Rain",
    "time_of_day": "Evening",
    "driver_rating": 2,
}
```

The prediction output includes estimated delivery time, expected range, delay risk, difficulty level, delivery category, and delay reasons.
