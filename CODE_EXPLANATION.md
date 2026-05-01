# Code Explanation For Viva

Use this file to revise the project flow before presenting. The main idea is simple: clean the delivery data, train a regression model, predict delivery time, and explain the result in plain language.

## Notebook Block 1: Project Title

The first code block prints the project name and goal.

What to say:

```text
This block only introduces the project. The aim is to predict delivery time and explain which delivery conditions may cause delay.
```

## Notebook Block 2: Import Libraries And Load Data

This block imports the required libraries:

| Library | Use |
| --- | --- |
| `pathlib.Path` | Handles file paths |
| `pandas` | Reads and processes CSV data |
| `matplotlib.pyplot` | Creates the graph |
| `LinearRegression` | Trains the ML model |
| `mean_absolute_error` | Measures prediction error |
| `train_test_split` | Splits data into training and testing parts |

It reads `cleaned_delivery_data.csv` into a DataFrame named `df`.

What to say:

```text
I load the cleaned dataset here because the notebook is for model training and presentation. The raw data cleaning is handled in the pipeline script.
```

## Notebook Block 3: Data Preprocessing

Machine learning models need numbers, so text columns are converted into numeric values:

```text
Low traffic = 1, Medium = 2, High = 3
Clear weather = 0, Rain/bad weather = 1
Morning = 1, Afternoon = 2, Evening = 3
```

Missing numeric values are filled with the median. Missing text values are filled with the most common value, called the mode.

`X` stores the input features. `y` stores the target column, `actual_delivery_time`.

What to say:

```text
This block prepares the dataset for Linear Regression. X contains the factors that affect delivery time, and y contains the actual delivery time that the model learns to predict.
```

## Notebook Block 4: Model Building

The dataset is split into:

| Part | Purpose |
| --- | --- |
| Training data | Used to teach the model |
| Testing data | Used to check the model on unseen data |

`test_size=0.2` means 20 percent of the rows are used for testing and 80 percent are used for training.

`random_state=42` keeps the split the same each time, so results are repeatable.

What to say:

```text
I used Linear Regression because delivery time is a numeric value. The model finds a mathematical relationship between the input features and actual delivery time.
```

## Notebook Block 5: Sample Prediction

This block creates one sample delivery order:

```text
12 km distance
High traffic
Rain
Evening
Driver rating 2
```

The sample is encoded using the same maps used for training, then passed to the model.

What to say:

```text
The model cannot understand text directly, so I convert the sample order into numbers before prediction. Then the model returns the predicted delivery time in minutes.
```

## Notebook Block 6: Model Evaluation

This block calculates Mean Absolute Error, or MAE.

MAE tells the average difference between actual delivery time and predicted delivery time.

Example:

```text
If MAE is 8.5 minutes, the model is usually wrong by around 8.5 minutes.
```

The expected range is calculated as:

```text
predicted time - MAE to predicted time + MAE
```

What to say:

```text
I used MAE because it is easy to understand. Since the unit is minutes, I can explain the model error directly.
```

## Notebook Block 7: Risk, Difficulty, Category, And Reasons

This block adds rule-based logic after the ML prediction.

Functions used:

| Function | What it does |
| --- | --- |
| `calculate_delay_risk` | Converts predicted minutes into Low, Medium, or High risk |
| `calculate_delivery_category` | Converts predicted minutes into Fast, Moderate, or Slow |
| `calculate_difficulty` | Scores distance, traffic, weather, time, and rating |
| `explain_delay` | Lists readable reasons for possible delay |

What to say:

```text
The machine learning model predicts the time. The rule-based functions make the result easier for a user to understand.
```

## Notebook Block 8: What-If Simulation

This block changes the sample order conditions:

```text
Traffic changes from High to Low
Weather changes from Rain to Clear
```

Then it predicts again and compares the new result with the original result.

What to say:

```text
This shows how the predicted time changes when delivery conditions improve. It is useful for analysis, not just prediction.
```

## Notebook Block 9: Prediction Logging

This block saves the main prediction and what-if prediction into `notebook_prediction_logs.csv`.

The file is generated when the notebook runs, so it does not need to be kept permanently in the project folder.

What to say:

```text
Logging is useful because real applications usually store prediction results for future checking or reporting.
```

## Notebook Block 10: Visualization

This block creates a scatter plot of:

```text
distance_km vs actual_delivery_time
```

Each dot represents one delivery record.

What to say:

```text
The graph helps show the relationship between delivery distance and actual delivery time. In general, longer distance tends to increase delivery time.
```

## Pipeline Script Function Explanation

| Function | Explanation |
| --- | --- |
| `print_section` | Prints clean headings in terminal output |
| `load_raw_dataset` | Reads `Food_Delivery_Times.csv` and prints a preview |
| `fill_missing_values` | Replaces missing numeric values with median and missing text values with mode |
| `standardize_traffic` | Converts raw traffic text into Low, Medium, or High |
| `standardize_weather` | Converts Clear weather to Clear and other weather to Rain/bad weather |
| `standardize_time_of_day` | Converts time values into Morning, Afternoon, or Evening |
| `experience_to_rating` | Converts courier experience years into a 1 to 5 driver rating |
| `prepare_project_dataset` | Creates the final six-column cleaned dataset |
| `encode_features` | Converts text features into numbers for ML |
| `train_model` | Splits data, trains Linear Regression, and calculates MAE |
| `encode_order` | Converts one sample order into model-ready numeric format |
| `calculate_delay_risk` | Labels delay risk from predicted minutes |
| `calculate_delivery_category` | Labels the delivery as Fast, Moderate, or Slow |
| `calculate_difficulty` | Gives Easy, Medium, or Hard difficulty using a simple score |
| `explain_delay` | Returns reasons such as high traffic, rain, and long distance |
| `predict_sample_order` | Runs one fixed prediction and prints the final output |
| `create_visualization` | Saves the distance vs delivery time graph |
| `main` | Runs the full pipeline in order |

## Full Project Explanation In One Minute

```text
This project predicts food delivery time using a real delivery dataset. First, I clean the dataset and keep useful columns like distance, traffic, weather, time of day, driver rating, and actual delivery time. Then I encode text values into numbers because Linear Regression needs numeric input. I split the data into training and testing parts, train the model, and evaluate it using Mean Absolute Error. After prediction, I add simple rule-based logic to show delay risk, delivery difficulty, delivery category, and delay reasons. I also added what-if analysis and a graph to make the output easier to understand.
```
