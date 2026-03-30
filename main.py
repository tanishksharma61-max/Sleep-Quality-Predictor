import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("data.csv")

# Features (input)
X = data[["screen_time", "caffeine", "study_hours", "physical_activity"]]

# Target (output)
y = data["sleep_quality"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Take user input
print("Enter your details:")
screen_time = float(input("Screen time (hours): "))
caffeine = float(input("Cups of caffeine: "))
study_hours = float(input("Study hours: "))
physical_activity = float(input("Physical activity (hours): "))

# Predict
prediction = model.predict([[screen_time, caffeine, study_hours, physical_activity]])

print(f"\nPredicted Sleep Quality (1-5): {prediction[0]:.2f}")