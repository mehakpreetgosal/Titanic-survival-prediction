import pandas as pd
import tkinter as tk

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("C:\\Users\\kau13192\\Downloads\\Titanic-Dataset.csv")

# Keep only Age and Survived
df = df[['Age', 'Survived']]

# Fill missing ages
df['Age'] = df['Age'].fillna(df['Age'].mean())

# =========================
# TRAIN MODEL
# =========================
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = df[['Age']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# GUI
# =========================
root = tk.Tk()
root.title("Titanic Survival Prediction")
root.geometry("500x350")

# Heading
title_label = tk.Label(
    root,
    text="Titanic Survival Prediction",
    font=("Arial", 18, "bold")
)
title_label.pack(pady=15)

# Instruction
instruction_label = tk.Label(
    root,
    text="Enter Passenger Age:",
    font=("Arial", 12)
)
instruction_label.pack()

# Input Box
input_entry = tk.Entry(
    root,
    width=20,
    font=("Arial", 14)
)
input_entry.pack(pady=10)

# Output Label
output_label = tk.Label(
    root,
    text="",
    font=("Arial", 14, "bold")
)
output_label.pack(pady=20)

# =========================
# PREDICTION FUNCTION
# =========================
def predict_survival():
    try:
        age = float(input_entry.get())

        prediction = model.predict([[age]])[0]

        if prediction == 1:
            output_label.config(
                text="Prediction: Passenger Survived ✅"
            )
        else:
            output_label.config(
                text="Prediction: Passenger Did Not Survive ❌"
            )

    except ValueError:
        output_label.config(
            text="Please enter a valid age."
        )

# Button
predict_button = tk.Button(
    root,
    text="Predict Survival",
    command=predict_survival,
    font=("Arial", 12)
)
predict_button.pack()

root.mainloop()