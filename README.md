# Smart Delivery Analytics & Prediction System

This project predicts food delivery time using distance, traffic, weather, time of day, and driver experience. It uses a real delivery dataset, prepares it for machine learning, trains a Linear Regression model, and gives extra outputs such as delay risk, difficulty level, delay reasons, a what-if comparison, and a graph.

## Files Kept For Presentation

| File | Purpose |
| --- | --- |
| `Smart Delivery Analytics Prediction System.ipynb` | Main notebook to present and run step by step |
| `kaggle_delivery_pipeline.py` | Python script that prepares the dataset, trains the model, predicts, and creates the graph |
| `Food_Delivery_Times.csv` | Original raw dataset |
| `cleaned_delivery_data.csv` | Cleaned dataset used by the notebook |
| `kaggle_distance_vs_delivery_time.png` | Saved visualization output |
| `CODE_EXPLANATION.md` | Block-by-block explanation for viva preparation |
| `requirements.txt` | Python libraries needed to run the project |

Ignored local files: `.DS_Store`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, and generated `notebook_prediction_logs.csv`.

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

## Machine Learning Method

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

Open a terminal:

```bash
cd "Smart Delivery Analytics & Prediction System"
```

Install packages:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook
```

Open:

```text
Smart Delivery Analytics Prediction System.ipynb
```

Run the Python pipeline:

```bash
python kaggle_delivery_pipeline.py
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

## Sample Output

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

Expected output:

| Output | Meaning |
| --- | --- |
| Predicted delivery time | Model prediction in minutes |
| Mean Absolute Error | Average model error in minutes |
| Expected range | Prediction plus or minus MAE |
| Delay risk | Low, Medium, or High based on predicted time |
| Difficulty | Easy, Medium, or Hard based on delivery conditions |
| Delivery category | Fast, Moderate, or Slow |
| Delay reasons | Human-readable explanation of likely delay factors |

## Viva Points

- Pandas is used for reading and cleaning data.
- Matplotlib is used for plotting the graph.
- Scikit-learn is used for train-test split, Linear Regression, and MAE.
- The model learns the relationship between delivery conditions and delivery time.
- MAE is easy to explain because it is measured in minutes.
- Rule-based logic is added after prediction to make the output understandable.
- The graph helps show how distance affects delivery time.
