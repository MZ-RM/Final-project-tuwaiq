# Titanic Survival Analysis — Capstone Report

**Student:** Makki  
**Dataset:** Titanic Passenger Records (891 rows, 12 columns)  
**Bootcamp:** ML Foundations  

---

## 1. Introduction

For this project I used the Titanic passenger dataset, which contains records of 891 passengers who were aboard the RMS Titanic when it sank in April 1912. Each record includes demographic details (age, sex), travel details (ticket class, fare paid, port of embarkation), and whether the passenger survived.

The central question I wanted to answer was: **what factors most strongly predicted whether a passenger survived?** Secondary questions included: Did wealthy passengers have higher survival rates? Was there an age or gender effect? How large was the role of family size?

---

## 2. Data Cleaning Summary

The raw dataset contained three types of problems:

**Missing values** were the biggest issue. Age was missing for about 20% of passengers — I filled these with the median age (approximately 28 years) rather than the mean, because the age distribution has a slight rightward skew caused by a small number of older passengers. Using the median is more robust in this case. The Cabin column was missing for nearly 79% of passengers, which is too many to fill meaningfully; instead, I created a binary flag column `Has_Cabin` (1 if cabin was recorded, 0 if not) and dropped the original. Only 2 rows were missing Embarked, so I filled those with the most common value (Southampton).

**Data type errors** were also present. Pclass (passenger class) was stored as a plain integer, but it represents ordered categories — I converted it to a proper categorical type. Survived was similarly stored as a plain 0/1 integer; I converted it to a categorical label. Embarked was also recoded as categorical.

**Outliers** were found in the Fare column. A small number of passengers paid extremely high fares that would distort any analysis. I capped Fare values at the 99th percentile, which removed the extreme tail without throwing away real data.

After cleaning, the dataset had 891 rows, no missing values in key columns, and all data types were correct.

---

## 3. Feature Engineering Summary

I created seven new features:

**One-hot encoded Sex and Embarked** — these text columns were turned into binary (0/1) columns because models and correlation measures need numbers. Sex became `Sex_male` and `Sex_female`; Embarked became three columns for each port.

**Ordinal encoded Pclass** — rather than treating Pclass as one-hot, I encoded it as 3 = 1st class (best), 2 = 2nd class, 1 = 3rd class (lowest), so a higher number always means higher quality.

**Scaled Age and Fare** using `StandardScaler` so that both columns have mean 0 and standard deviation 1. This prevents Fare (which can reach £100+) from visually or mathematically dominating Age (which tops out around 80).

**Fare_per_Age** — fare divided by age, with safe division to handle the theoretical edge case of Age = 0. This captures whether older passengers generally paid more per year of life.

**Family_Size** — SibSp + Parch + 1. A person travelling with a large family may have had more difficulty evacuating than someone travelling alone.

**Class_x_Family** — Pclass_ord multiplied by Family_Size, to capture the combined effect of class and family size on survival chances.

**Fare_log** — the log transform of Fare using `np.log1p()`. The skewness dropped from approximately 2.4 to 0.6 after transformation, making the distribution much closer to normal.

**Age_Group** — passengers were binned into five life-stage groups: Child (0–12), Teen (13–18), Adult (19–35), Middle-aged (36–55), Senior (56+). This allows us to check if broad age categories show different survival patterns.

---

## 4. Key Findings

**Finding 1 — Passenger class was the strongest predictor of survival.**  
The grouped bar chart (Chart 5) shows that 1st class passengers survived at roughly double the rate of 3rd class passengers. This is likely because 1st class cabins were higher in the ship and closer to the lifeboats, and social norms of the era meant that wealthier passengers were given priority access. Pclass and Pclass_ord were among the top features in the correlation heatmap.

**Finding 2 — Sex was a more important predictor than age.**  
The correlation heatmap (Chart 3) shows that `Sex_female` has the highest positive correlation with survival of any feature. The groupby analysis confirmed that female passengers survived at a much higher rate than male passengers, consistent with the "women and children first" evacuation policy. By contrast, Age showed only a weak correlation with survival overall.

**Finding 3 — Higher fares strongly separated survivors from non-survivors.**  
The boxplot comparison (Chart 2) shows that survivors had a noticeably higher median fare than non-survivors. The scatter plot (Chart 4) makes this even clearer: almost all survivors with Fare below £10 are absent — the low-fare crowd is predominantly non-survivors. This reinforces the class effect: cheap tickets meant 3rd class, which meant worse survival odds.

---

## 5. What I Would Do Next

If I had more time, I would explore three things:

1. **Build a simple prediction model** — with the clean, engineered features ready, the next step would be to train a logistic regression or a decision tree to predict survival. The feature correlations suggest this model would achieve a reasonably high accuracy.

2. **Investigate the children's survival pattern more closely** — the binned Age_Group feature hints that children (0–12) may have had higher survival rates, but I did not have enough time to fully explore this by class.

3. **Use the real Kaggle train.csv** — the dataset used in this project was generated to match the known structure and statistics of the original Titanic data. Using the official Kaggle file would allow the findings to be validated against the actual historical records and also allow submission to the Kaggle competition for benchmarking. 

---

*This report covers all three phases of the ML Foundations Capstone Project. All notebooks are in the `my-capstone/` folder and run from top to bottom without errors.*
