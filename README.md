# Knapsack Problem Solver Using Genetic and Memetic Algorithms

## Overview

This project implements and compares two optimization algorithms — **Genetic Algorithm (GA)** and **Memetic Algorithm (MA)** — to solve two variations of the Knapsack Problem:

- **0/1 Knapsack (Bounded):** Each item can be selected at most once.
- **Unbounded Knapsack:** Each item can be selected multiple times.

The project provides an interactive interface built with Streamlit, allowing users to configure algorithm parameters, run experiments, visualize results, and compare the performance of different approaches.

## Problem Description

The Knapsack Problem is an optimization problem in which we have a set of items, each with a specific weight and value, and a knapsack with a limited capacity.

The objective is to maximize the total value of selected items without exceeding the knapsack capacity.

### 1. 0/1 Knapsack (Bounded)

Each item can either be selected once or not selected.

The decision variable is binary:

- `1`: The item is selected.
- `0`: The item is not selected.

### 2. Unbounded Knapsack

Each item can be selected multiple times.

The decision variable represents the number of copies selected for each item.

## Algorithms Implemented

The project implements four optimization approaches:

| Algorithm | Problem Type | Description |
|---|---|---|
| GA Bounded | 0/1 Knapsack | Genetic Algorithm with binary representation |
| GA Unbounded | Unbounded Knapsack | Genetic Algorithm with integer representation |
| MA Bounded | 0/1 Knapsack | Genetic Algorithm enhanced with Local Search |
| MA Unbounded | Unbounded Knapsack | Genetic Algorithm enhanced with Local Search |

### Genetic Algorithm (GA)

Genetic Algorithm is a population-based optimization technique inspired by natural evolution.

Its main operations include:

1. **Population Initialization:** Generate an initial population of candidate solutions.
2. **Fitness Evaluation:** Evaluate each solution based on its total value while respecting the capacity constraint.
3. **Selection:** Select individuals to participate in reproduction.
4. **Crossover:** Combine parents to generate new offspring.
5. **Mutation:** Introduce random changes to maintain population diversity.
6. **Elitism:** Preserve the best solution to avoid losing good results.
7. **Repair:** Adjust invalid solutions that exceed the knapsack capacity.

### Memetic Algorithm (MA)

Memetic Algorithm combines Genetic Algorithm with Local Search.

After generating new individuals through genetic operations, Local Search is applied to selected individuals to improve their solutions.

This combination aims to balance:

- **Exploration:** Finding promising solutions across the search space.
- **Exploitation:** Improving existing solutions through local optimization.

The Local Search process can be controlled using parameters such as Local Search Rate and Local Search Steps.

## Project Structure

The project is organized into separate modules for algorithms, optimization logic, visualization, and the user interface.

```text
Knapsack_AI/
│
├── GA_BOUNDED.py
├── GA_UNBOUNDED.py
├── MA_BOUNDED.py
├── MA_UNBOUNDED.py
│
├── bounded_local_search.py
├── unbounded_local_search.py
│
├── engine.py
├── charts.py
│
├── app.py
├── Comparison.ipynb
│
└── README.md
```

## Technologies Used

- Python
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Plotly (if used in the visualization modules)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/eng-boda/Knapsack_AI.git
```

### 2. Navigate to the Project Directory

```bash
cd Knapsack_AI
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install streamlit numpy pandas matplotlib plotly
```

If the project includes a `requirements.txt` file, install the dependencies using:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Streamlit application:

```bash
python -m streamlit run "app (1).py"
```

If the application file is renamed to `app.py`, use:

```bash
python -m streamlit run app.py
```

Streamlit will open the application in your default browser.

## Application Features

The graphical user interface allows users to:

- Choose between Bounded and Unbounded Knapsack problems.
- Select Genetic Algorithm or Memetic Algorithm.
- Configure the knapsack capacity.
- Set the population size.
- Specify the number of generations.
- Set a random seed for reproducible experiments.
- Customize genetic operators when enabled.
- Configure Local Search parameters for Memetic Algorithm.
- Run optimization experiments.
- Visualize optimization progress and compare algorithm performance.

## Algorithm Parameters

| Parameter | Description |
|---|---|
| Capacity | Maximum allowed weight of the knapsack |
| Population Size | Number of candidate solutions in each generation |
| Generations | Number of evolutionary iterations |
| Seed | Controls random number generation for reproducibility |
| Retain | Controls the proportion of parents retained |
| Random Select | Controls the selection of additional individuals |
| Mutation Rate | Controls the probability of mutation |
| Local Search Rate | Proportion of individuals selected for Local Search |
| Local Search Steps | Maximum number of Local Search iterations |

### Custom Operators

Custom operators can be enabled through the **Customize operators** checkbox.

- When disabled, the algorithms use their default operator settings.
- When enabled, the user-provided values for Retain, Random Select, and Mutation are passed to the algorithm.

## Results and Visualization

The application provides visualizations to help analyze the optimization process, such as:

- Best Fitness over generations.
- Average Fitness over generations.
- Comparison between GA and MA.
- Comparison between Bounded and Unbounded approaches.
- Execution time and solution quality, where supported by the implementation.

These visualizations help evaluate convergence behavior and the impact of different parameter settings.

## Comparison

The main goal of the project is to investigate how adding Local Search to Genetic Algorithm affects solution quality and optimization performance.

The comparison focuses on:

- Best fitness achieved.
- Average population fitness.
- Execution time.
- Convergence behavior.
- The effect of different parameter configurations.

The performance of each algorithm may vary depending on the problem instance and selected parameters.

## Future Improvements

- Add more benchmark datasets.
- Perform experiments with multiple random seeds.
- Export comparison results to CSV.
- Improve algorithm performance and parameter tuning.
- Add additional optimization techniques for comparison.

## Contributors

Developed as an Artificial Intelligence project focused on evolutionary computation and optimization techniques.

---

**Note:** The results depend on the input data, algorithm configuration, and random seed. No single algorithm is guaranteed to produce the optimal solution in every run.
