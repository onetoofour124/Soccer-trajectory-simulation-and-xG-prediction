# Soccer Modeling Project

This project explores two mathematical approaches to modeling soccer:

1. A physics-based ball trajectory simulator
2. A statistical expected goals (xG) model

The physics portion simulates how a soccer ball moves through the air under gravity, drag, spin, and wind effects. The xG portion uses event data to estimate the probability that a shot becomes a goal.

For the full explanation of the equations, modeling choices, evaluation, and limitations, see the project paper:

[Soccer Modeling Independent Study](paper/Soccer_Modeling_Independent_Study.pdf)

## Project Overview

The project combines physics, numerical methods, and statistical modeling to study different parts of soccer performance.

The trajectory simulator focuses on the motion of the ball after it is kicked. It models realistic flight behavior such as curved shots, spin effects, and drag. The expected goals model focuses on shot quality, using information about each shot to estimate how likely it is to result in a goal.

Together, these two models show how mathematical modeling can be used to analyze both the physical and tactical sides of soccer.

## Physics Trajectory Model

The trajectory model simulates the flight path of a soccer ball in three dimensions. It accounts for:

- Gravity
- Aerodynamic drag
- Magnus force from ball spin
- Spin decay
- Knuckleball-style effects
- Wind

The equations of motion are solved numerically using fourth-order Runge-Kutta integration. This allows the model to approximate the ball's position and velocity over time while accounting for forces that change throughout the flight.

The physics simulator was also connected to an interactive visualization, allowing different shot parameters to be tested and compared.

## Expected Goals Model

The xG model estimates the probability that a shot will become a goal. It was trained using shot-level data from StatsBomb Open Data.

The model uses logistic regression, a common and interpretable classification method for estimating probabilities. Features described in the project paper include:

- Shot distance
- Shot angle
- Goalkeeper position
- Defensive pressure
- Pass context
- Shot type

The goal of the model is not just to predict goals, but to explain which shot conditions tend to produce higher or lower scoring chances.

## Model Performance

The xG model reported the following performance results:

| Metric | Value |
| --- | ---: |
| ROC AUC | 0.804 |
| Cross-Entropy Loss | 0.292 |
| Brier Score | 0.0857 |

These results suggest that the model is able to distinguish between higher-quality and lower-quality shots while producing probability estimates that can be evaluated with both ranking and calibration-based metrics.

## Key Methods

This project uses methods from both applied mathematics and data science:

- Numerical integration with fourth-order Runge-Kutta
- Force modeling for projectile motion
- Aerodynamic drag modeling
- Magnus force modeling
- Feature engineering from soccer event data
- Logistic regression for probability estimation
- Model evaluation using ROC AUC, cross-entropy loss, and Brier score

## Data Source

The xG portion of this project uses StatsBomb Open Data.

StatsBomb Open Data is publicly available soccer event data provided by StatsBomb. The data is used here for educational and research purposes. Any use of the data should follow the terms and attribution requirements provided by StatsBomb.

StatsBomb Open Data: https://github.com/statsbomb/open-data

## Project Structure

A suggested organization for the repository is:

```text
Soccer_Modeling_Project/
├── README.md
├── paper/
│   └── Soccer_Modeling_Independent_Study.pdf
├── src/
│   ├── curve.py
│   ├── xg_train.py
│   └── ...
├── data/
│   └── ...
├── xg_artifacts/
│   └── ...
└── requirements.txt
```

Depending on the final repository layout, some files or folders may have different names.

## Setup

The exact environment setup may depend on the final dependency list for the project. Once the dependencies are confirmed, add the installation command here.

```bash
# Example placeholder:
# pip install -r requirements.txt
```

## Running the Project

Add the exact commands for the final script names here.

```bash
# Example placeholders:
# python src/curve.py
# python src/xg_train.py
```

If the physics visualization is run through an interactive app, add the app launch command here once confirmed.

```bash
# Example placeholder:
# streamlit run src/curve.py
```

## Results and Outputs

The project may include generated model outputs, figures, or saved artifacts in the `xg_artifacts/` folder. These outputs can be used to document training results, performance metrics, or visualizations from the xG model.

## Full Paper

The full written report explains the mathematical derivation, implementation details, evaluation, and limitations of the project:

[Soccer Modeling Independent Study](paper/Soccer_Modeling_Independent_Study.pdf)

