---
tags: [interview]
---
# Interview Q&A

Back to [[00 Home]]. Write each answer in your own words once the step that teaches it is done.

1. Why PR-AUC and not ROC-AUC here? *(step 1.7)*
2. How did you choose the threshold? *(1.8)*
3. How did you prevent leakage in velocity and graph features? *(1.4, 1.5)*
4. Why LightGBM over logistic regression? What was the gap? *(1.7)*
5. What do SHAP values mean, and how did you turn them into reason codes? *(1.9)*
6. Why does the agent need tools instead of just a prompt? *(2.4)*
7. How do you stop the agent from closing real fraud? *(2.5, 4.2)*
8. How did you evaluate the agent? Why not trust the LLM judge directly? *(4.2–4.4)*
9. What happens with prompt injection in merchant names? *(2.6)*
10. How would this change in a real bank (real-time scale, label delay, regulation)? *(1.5, 3.1)*
11. What is training/serving skew and how did you test for it? *(3.1)*
12. Why can precision at 100 alerts/day never exceed ~11% on this data? *(1.2)*
13. What data-quality problems did you find before modelling, and how did you handle them? *(1.1)*
14. What patterns separate fraud from legit in this data, and how did you avoid peeking at the test set while finding them? *(1.2)*
15. What's unrealistic about this simulated dataset, and how does it affect your results? *(1.2)*
16. Why a time-based split instead of a random one? What did it reveal about the test period? *(1.3)*
