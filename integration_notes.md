Housing Price Prediction Model 
This integration task implements a simple neural network using PyTorch to predict housing prices based on property features.

1. Model Description
The model is a regression neural network designed to estimate property values.

Target Variable: price (The predicted market value of the house).

Input Features (5):
- area_sqm: Apartment area in square meters (50–250)
- Bedrooms: Number of bedrooms (1–5)
- floor: Floor number (1–15)
- age_years: Building age in years (0–40)
- distance_to_center_km: Distance to city center in km (0.5–25)

2. Training Configuration
The model was trained using the following hyperparameters and components:

Architecture: Linear(5, 32) -> ReLU -> Linear(32, 1)
Number of Epochs: 100
Learning Rate (lr): 0.01
Optimizer: Adam Optimizer
Loss Function: MSELoss (Mean Squared Error)

3. Training Outcome
Loss Trend: The loss showed a consistent but very slow decrease.

Final Loss Value: Approximately 1,945,069,440.0000.

Analysis: While the loss is decreasing, the numerical value remains extremely high. This is expected since the housing prices are large numbers and have not been "standardized" or "normalized" before being fed into the network.

4. Behavioral Observation
Observation: "The initial loss was extremely high (starting at ~1.95 billion) and decreased very slowly over 100 epochs."

Reasoning: This behavior often occurs when the input features (like area in sq. ft.) and target prices (in thousands/millions) are not scaled. Because the values are large, the gradients become massive, making it harder for a standard learning rate of 0.01 to minimize the error significantly within just 100 epochs.