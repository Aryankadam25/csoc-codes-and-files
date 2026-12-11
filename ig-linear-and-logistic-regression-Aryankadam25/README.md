[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/0YIS72i2)
# Assignment: Comparative Study of Multivariable Linear Regression Implementations

## Objective

Implement and compare three distinct approaches to multivariable linear regression, with emphasis on convergence speed and predictive accuracy (Source: CSOC'26 Course Material).

**Data Set:** [Melbourne Housing Price Dataset Kaggle](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot) 

## Repository Structure Instructions

To maintain clean code practices, please adhere to the following folder structure for your repository (Source: Standard GitHub Educational Templates):

* **data/**: Place your downloaded Kaggle dataset files here. This folder is placed in `.gitignore`, so that the dataset files are not commited to github. If you download anywhere else, then please add that filepath in `.gitignore`
* **src/**: All your code, Python files and Jupyter notebooks, should be in this folder only. 
* **requirements.txt**: Before submitting, run `pip freeze > requirements.txt` so that your library versions are all logged so that your experiments can be easily reproduced by anyone else. 
* **report.pdf**: Your final LaTeX generated report should be placed in the root directory.

## Project Tasks

### Part 1: Pure Python Implementation

* Develop a multivariable linear regression algorithm using only core Python features.
* Do not utilize external libraries (e.g., NumPy, Pandas, Scikit-learn).
* Avoid using large language models (LLMs) such as ChatGPT for code generation. If you do use them, **clearly mention in the report** where you have used it or else you will be disqualified directly.
* Prioritize simplicity and mathematical clarity.
* Employ gradient descent as the optimization technique.

### Part 2: Optimized NumPy Implementation

* Re-implement the algorithm using NumPy to leverage vectorized operations.
* Enhance performance through appropriate parallelization.
* Maintain consistency with the pure Python logic to ensure a fair comparison.

### Part 3: Scikit-learn Implementation 

* Utilize the LinearRegression class from the scikit-learn library.
* Train the model on the identical dataset used in Parts 1 and 2.

## Evaluation Criteria

1. **Convergence Time**
* Measure the time taken for models in Parts 1 and 2 to converge.
* For the scikit-learn model, record the fitting duration.
* Ensure uniform initialization across all methods for a fair assessment.


2. **Performance Metrics** (training + validation, or cross-validation)
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R-squared (R2 Score)


3. **Visualization**
* Plot the cost function convergence over iterations for Parts 1 and 2.
* Compare convergence speeds and final costs visually.
* Present a bar or line chart contrasting the regression metrics across all three methods.



## Submission Guidelines

* **GitHub Classroom:** All submissions go through GitHub Classroom. Ensure everything is pushed to your forked repository.
* **Code Files:** There is no strict code formatting - you have the freedom to have the code structure as you please, but keep in mind that it should easily understandable for someone who sees your code for the first time. Make sure to put your code structre in `src/README.md` for a quick overview of which file is for what purpose. 
* **Final Report:** A concise report must be submitted along with your final assignment. Reports must be written in LaTeX (use Overleaf) and submitted in PDF format only. We are not interested in surface-level descriptions; focus strictly on your analysis, approach, and reasoning.
* **Deadlines:** Deadlines are strict and will not be extended.
