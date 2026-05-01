from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


PROJECT_NAME = "Smart Delivery Analytics & Prediction System"
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_FILE = PROJECT_DIR / "Food_Delivery_Times.csv"
CLEANED_DATA_FILE = PROJECT_DIR / "cleaned_delivery_data.csv"
GRAPH_FILE = PROJECT_DIR / "kaggle_distance_vs_delivery_time.png"

TRAFFIC_MAP = {"Low": 1, "Medium": 2, "High": 3}
WEATHER_MAP = {"Clear": 0, "Rain": 1}
TIME_MAP = {"Morning": 1, "Afternoon": 2, "Evening": 3}

FEATURE_COLUMNS = [
    "distance_km",
    "traffic_level",
    "weather",
    "time_of_day",
    "driver_rating",
]


def print_section(title):
    """Print a readable heading in the terminal output."""
    print(f"\n{title}")
    print("-" * 70)


def load_raw_dataset():
    """Read the original Kaggle CSV file."""
    data = pd.read_csv(RAW_DATA_FILE)

    print_section(PROJECT_NAME)
    print(f"Raw dataset: {RAW_DATA_FILE.name}")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    print_section("Raw Data Preview")
    print(data.head().to_string(index=False))

    return data


def fill_missing_values(data):
    """Fill empty values so the model does not receive NaN values."""
    cleaned_data = data.copy()

    for column in cleaned_data.columns:
        if pd.api.types.is_numeric_dtype(cleaned_data[column]):
            cleaned_data[column] = cleaned_data[column].fillna(
                cleaned_data[column].median()
            )
        else:
            cleaned_data[column] = cleaned_data[column].fillna(
                cleaned_data[column].mode()[0]
            )

    return cleaned_data


def standardize_traffic(value):
    """Convert traffic text into Low, Medium, or High."""
    value = str(value).strip().lower()

    if "low" in value or "light" in value:
        return "Low"
    if "high" in value or "heavy" in value:
        return "High"
    return "Medium"


def standardize_weather(value):
    """Keep weather simple: Clear means normal, everything else means Rain/bad weather."""
    value = str(value).strip().lower()

    if "clear" in value or "sun" in value:
        return "Clear"
    return "Rain"


def standardize_time_of_day(value):
    """Convert time text into Morning, Afternoon, or Evening."""
    value = str(value).strip().lower()

    if "morning" in value:
        return "Morning"
    if "afternoon" in value or "noon" in value:
        return "Afternoon"
    return "Evening"


def experience_to_rating(years):
    """Convert courier experience into a 1 to 5 driver rating."""
    years = float(years)

    if years <= 1:
        return 1
    if years <= 3:
        return 2
    if years <= 5:
        return 3
    if years <= 7:
        return 4
    return 5


def prepare_project_dataset(raw_data):
    """Select useful columns and convert them into the project format."""
    data = fill_missing_values(raw_data)

    cleaned_data = pd.DataFrame(
        {
            "distance_km": pd.to_numeric(data["Distance_km"], errors="coerce"),
            "traffic_level": data["Traffic_Level"].apply(standardize_traffic),
            "weather": data["Weather"].apply(standardize_weather),
            "time_of_day": data["Time_of_Day"].apply(standardize_time_of_day),
            "driver_rating": data["Courier_Experience_yrs"].apply(experience_to_rating),
            "actual_delivery_time": pd.to_numeric(
                data["Delivery_Time_min"], errors="coerce"
            ),
        }
    )

    cleaned_data = fill_missing_values(cleaned_data)
    cleaned_data["distance_km"] = cleaned_data["distance_km"].round(2)
    cleaned_data["actual_delivery_time"] = cleaned_data[
        "actual_delivery_time"
    ].round(2)
    cleaned_data["driver_rating"] = cleaned_data["driver_rating"].clip(1, 5).astype(int)

    return cleaned_data


def encode_features(cleaned_data):
    """Convert text features into numeric values before training."""
    encoded_data = cleaned_data.copy()
    encoded_data["traffic_level"] = encoded_data["traffic_level"].map(TRAFFIC_MAP)
    encoded_data["weather"] = encoded_data["weather"].map(WEATHER_MAP)
    encoded_data["time_of_day"] = encoded_data["time_of_day"].map(TIME_MAP)

    X = encoded_data[FEATURE_COLUMNS]
    y = encoded_data["actual_delivery_time"]

    return X, y


def train_model(X, y):
    """Split the data, train Linear Regression, and calculate MAE."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_predictions)

    return model, mae


def encode_order(order):
    """Convert one delivery order into the same numeric format used for training."""
    return pd.DataFrame(
        [
            {
                "distance_km": order["distance_km"],
                "traffic_level": TRAFFIC_MAP[order["traffic_level"]],
                "weather": WEATHER_MAP[order["weather"]],
                "time_of_day": TIME_MAP[order["time_of_day"]],
                "driver_rating": order["driver_rating"],
            }
        ]
    )


def calculate_delay_risk(minutes):
    """Classify the prediction as Low, Medium, or High delay risk."""
    if minutes < 35:
        return "Low"
    if minutes <= 65:
        return "Medium"
    return "High"


def calculate_delivery_category(minutes):
    """Classify the delivery as Fast, Moderate, or Slow."""
    if minutes < 30:
        return "Fast"
    if minutes <= 60:
        return "Moderate"
    return "Slow"


def calculate_difficulty(order):
    """Give a rule-based difficulty label using delivery conditions."""
    score = 0

    if order["distance_km"] >= 10:
        score += 2
    elif order["distance_km"] >= 5:
        score += 1

    if order["traffic_level"] == "High":
        score += 2
    elif order["traffic_level"] == "Medium":
        score += 1

    if order["weather"] == "Rain":
        score += 1

    if order["time_of_day"] == "Evening":
        score += 1

    if order["driver_rating"] <= 2:
        score += 1

    if score <= 2:
        return "Easy"
    if score <= 5:
        return "Medium"
    return "Hard"


def explain_delay(order):
    """List the main conditions that can increase delivery time."""
    reasons = []

    if order["traffic_level"] == "High":
        reasons.append("High traffic increases travel time")
    elif order["traffic_level"] == "Medium":
        reasons.append("Medium traffic adds some delay")

    if order["weather"] == "Rain":
        reasons.append("Rain or bad weather can slow the driver")

    if order["distance_km"] >= 10:
        reasons.append("Long distance increases delivery time")
    elif order["distance_km"] >= 5:
        reasons.append("Medium distance affects delivery time")

    if order["time_of_day"] == "Evening":
        reasons.append("Evening deliveries can face peak-hour traffic")

    if order["driver_rating"] <= 2:
        reasons.append("Low driver rating may increase delay risk")

    if not reasons:
        reasons.append("No major delay factors found")

    return reasons


def predict_sample_order(model, mae):
    """Run one fixed prediction that is easy to explain during presentation."""
    sample_order = {
        "distance_km": 12.0,
        "traffic_level": "High",
        "weather": "Rain",
        "time_of_day": "Evening",
        "driver_rating": 2,
    }

    predicted_time = max(1, model.predict(encode_order(sample_order))[0])
    confidence_min = max(1, predicted_time - mae)
    confidence_max = predicted_time + mae

    print_section("Sample Prediction")
    print(f"{'Predicted Time':<28}: {predicted_time:.2f} minutes")
    print(f"{'Expected Range':<28}: {confidence_min:.2f} to {confidence_max:.2f} minutes")
    print(f"{'Delay Risk':<28}: {calculate_delay_risk(predicted_time)}")
    print(f"{'Difficulty':<28}: {calculate_difficulty(sample_order)}")
    print(f"{'Delivery Category':<28}: {calculate_delivery_category(predicted_time)}")

    print("\nReasons:")
    for reason in explain_delay(sample_order):
        print(f"- {reason}")


def create_visualization(cleaned_data):
    """Save a scatter plot showing distance against actual delivery time."""
    plt.figure(figsize=(8, 5))
    plt.scatter(
        cleaned_data["distance_km"],
        cleaned_data["actual_delivery_time"],
        color="teal",
        alpha=0.65,
        edgecolors="black",
        linewidths=0.3,
    )
    plt.title("Distance vs Actual Delivery Time")
    plt.xlabel("Distance (km)")
    plt.ylabel("Actual Delivery Time (minutes)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(GRAPH_FILE)
    plt.close()

    print_section("Visualization")
    print(f"Graph saved as: {GRAPH_FILE.name}")


def main():
    raw_data = load_raw_dataset()
    cleaned_data = prepare_project_dataset(raw_data)

    print_section("Cleaned Dataset Preview")
    print(cleaned_data.head().to_string(index=False))
    print("\nCleaned columns:", list(cleaned_data.columns))

    cleaned_data.to_csv(CLEANED_DATA_FILE, index=False)
    print(f"\nSaved cleaned dataset as: {CLEANED_DATA_FILE.name}")

    X, y = encode_features(cleaned_data)
    model, mae = train_model(X, y)

    print_section("Model Evaluation")
    print(f"{'Algorithm':<28}: Linear Regression")
    print(f"{'Mean Absolute Error':<28}: {mae:.2f} minutes")

    predict_sample_order(model, mae)
    create_visualization(cleaned_data)


if __name__ == "__main__":
    main()
