# a corn yeild prediction model made using real data

## overview
this project predicts corn yields using linear regression.
this project was made after studying the first course of deeplearning.ai of supervised learning, applying the techniques taught such as linear regression, gradient descent, regularization , feature scaling,model evaluation, and train/validate/test splits workflow.

## Dataset
the dataset contains county-level corn yeild and weather prediction from 1994-2024

## target
'yeild_t_ha' was the target y to predict, which is the yield in tonnes per hectare

# inputs
the main input tables included were:
- year
- growing season precipitation
- growing season mean tempreatures
- july precipitation
- july averaged maximum tempreatures
- polynomial and interaction tables added

## Approach
1. Inspecting and cleaning the data.
2. Testing some polynomial and interaction features.
3. Spliting the data .
4. Standardize features using training-set statistics.
5. Implement linear regression from scratch with gradient descent.
6. Add regularization.
7. Train with 1994_2006 then use 2004–2007 as validation data to select the regularization strength.
8. Retrain again using 1990–2007.
9. Evaluate on the  2008–2024 test period.
10. Reproduce the model and analyze the results difference against scikit-learn Ridge regression.

## Model
The from-scratch implementation includes vectorized predictions, gradient computation, gradient descent, L2 regularization and cost tracking
Selected regularization strength was lambda = 13 based on validation MAE.

## Results
| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train R² | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| From scratch | 0.825 | 1.590 | 1.065 | 1.997 | 0.615 | -0.261 |
| scikit-learn Ridge | 0.825 | 1.590 | 1.065 | 1.997 | 0.615 | -0.261 |
The two implementations surprisingly produced almost identical results.

## Baseline
A training mean baseline achieved: Test MAE: 2.677, Test RMSE: 2.985
The model therefore substantially reduced MAE and RMSE relative to this baseline.
## What I Learned: 
- How linear regression represents predictions as Xw + b.
- How vectorized gradients are calculated.
- Why each feature has its own gradient.
- How gradient descent updates weights and bias.
- Why the bias is not regularized.
- Importance of splitting the data into test/validate/train.
- How feature scaling and normalization can help at training phase.
- Feature engineering and how it can help generate more accurate results.
- Why overfitting/ underfitting might happen and how to avoid it.

## How to Run
```bash
pip install -r requirements.txt
python main.py

## Limitations and Next Steps
This is a first supervised learning project focused on understanding fundamentals rather than maximizing the predictive performance.
Possible next steps include stronger baselines, additional error analysis, alternative regression models, and improved feature analysis.