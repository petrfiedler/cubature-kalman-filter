# Cubature Kalman Filtering Library

This repository contains a Python library implementing various Kalman filtering algorithms, developed as part of a bachelor's thesis titled "Cubature Kalman filtering in engineering practice" by Petr Fiedler (2024).

The library provides implementations for state estimation in linear and non-linear systems, including the Cubature Kalman Filter (CKF).

## Features

The `filtering` package includes the following algorithms:

*   **KF**: Standard Kalman Filter (for linear systems)
*   **CKF**: Cubature Kalman Filter (for non-linear systems, using spherical-radial cubature rule)
*   **UKF**: Unscented Kalman Filter (for non-linear systems, using unscented transform)
*   **EKF**: Extended Kalman Filter (for non-linear systems, using linearization)

## Repository Structure

*   `filtering/`: Python package source code.
    *   `filtering/KF.py`: Kalman Filter implementation.
    *   `filtering/CKF.py`: Cubature Kalman Filter implementation.
    *   `filtering/UKF.py`: Unscented Kalman Filter implementation.
    *   `filtering/EKF.py`: Extended Kalman Filter implementation.
*   `examples/`: Jupyter notebooks demonstrating usage.
    *   `linear.ipynb`: Comparison of filters on a linear model.
    *   `nonlinear-comparison.ipynb`: Comparison on non-linear models.
    *   `drone.ipynb`: Application to drone state estimation.
*   `thesis.pdf`: The full text of the bachelor's thesis.

## Installation

### Prerequisites
*   Python 3.6+
*   `numpy`
*   `scipy` & `matplotlib` (for running examples)

### Steps

1.  Navigate to the library directory:
    ```bash
    cd filtering
    ```

2.  Install the package using pip:
    ```bash
    pip install .
    ```
    
    *For development (editable install):*
    ```bash
    pip install -e .
    ```

## Usage

Here is a simple example of how to initialize and use the standard Kalman Filter:

```python
import numpy as np
from filtering import KF

# Define system matrices
dt = 0.1
F = np.array([[1, dt], [0, 1]])  # State transition matrix
H = np.array([[1, 0]])           # Measurement matrix
Q = np.eye(2) * 0.01             # Process noise covariance
R = np.eye(1) * 0.1              # Measurement noise covariance

# Initial state
x0 = np.array([0, 0])
P0 = np.eye(2)

# Initialize the filter
kf = KF(x_init=x0, P_init=P0, F=F, H=H, Q=Q, R=R)

# Predict step function (typically internal, but called via update/predict cycle)
# In this library structure, you typically call predict() and update(z) separately.

# Predict step
kf.predict()

# Update step with a measurement
z = np.array([1.2])
kf.update(z)

print("Estimated state:", kf.x)
print("Estimated covariance:\n", kf.P)
```

## Running Examples

The `examples/` directory contains Jupyter notebooks with detailed demonstrations. To run them:

1.  Ensure you have `jupyter` and `matplotlib` installed:
    ```bash
    pip install jupyter matplotlib scipy
    ```
2.  Launch Jupyter Notebook:
    ```bash
    jupyter notebook
    ```
3.  Open `examples/linear.ipynb` or other notebooks to explore the filters.

## Detailed Information

For theoretical background and detailed derivation of the algorithms, please refer to the enclosed `thesis.pdf`.
