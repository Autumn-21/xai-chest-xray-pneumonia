Pilot run (not used for the final results): LIME explained P(class) instead of the log-odds.
Because M1 outputs P = 1.000 for many images, the probability hardly changes under perturbation:
the LIME surrogate R^2 was only 0.13-0.56 and two LIME runs with different seeds disagreed
(Spearman 0.28 for TP1 and -0.01 for FP1). The final run explains the log-odds of the predicted class
(R^2 0.57-0.91, seed-to-seed Spearman 0.87 and 0.69). Same model, cases, superpixels and settings otherwise.
