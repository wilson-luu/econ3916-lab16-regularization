# Regularization: Buying Bias to Sell Variance

## Objective
I compared unpenalized OLS, Ridge, and LASSO on a high-dimensional simulated dataset to show how deliberate shrinkage trades bias for lower out-of-sample variance and how $L_1$ and $L_2$ penalties behave on sparse and correlated predictors.

## Methodology
* Built a simulated dataset with 200 predictors, only 5 of them real, and 105 training rows, and fitted OLS, LASSO, and Ridge to it.
* Compared out-of-sample test MSE across OLS, Ridge, and LASSO alongside the number of nonzero coefficients each model kept.
* Traced the LASSO regularization path to record when all five true predictors entered and when the first noise predictor appeared.
* Selected the LASSO penalty by 5-fold cross-validation with `StandardScaler` fitted inside every fold to prevent preprocessing leakage.
* Scored LASSO's selected features against the known five true predictors to count true positives and false positives.
* Constructed a correlated design with two near-duplicate predictors and compared how LASSO and Ridge assigned weight to the pair.
* Wrote my own prompt from scratch asking an AI to implement the explicit 5-fold cross-validation loop, refined the prompt across 2 rounds, and verified its chosen penalty and CV MSE against `GridSearchCV`.

## Key Findings
* On the sparse high-dimensional design, OLS had a test MSE of 12.9587, Ridge reduced it to 10.1128, and LASSO reduced it to 1.4219.
* Along the LASSO path, all 5 true predictors were in from step 6, while the first noise variable did not enter until step 17.
* With 5-fold cross-validation and per-fold scaling, CV chose lambda = 0.1995 with a CV MSE of 1.5502.
* Against the known truth, LASSO recovered 5 of 5 true predictors while keeping 11 false positives.
* On the two near-duplicate predictors, LASSO put 4.462 on one and 0.000 on the other, whereas Ridge split the weight to 1.618 and 1.609.
* Across 2 rounds of prompting, the AI-written cross-validation loop reproduced both lambda = 0.1995 and CV MSE = 1.5502 to every printed digit.
