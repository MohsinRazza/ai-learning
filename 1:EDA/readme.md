# Exploratory Data Analysis (EDA) on Student Performance Dataset

## Objective

The objective of this project is to explore and understand the student performance dataset through Exploratory Data Analysis (EDA). Since no specific business problem is provided, the focus is on understanding the dataset, cleaning it, identifying patterns, visualizing relationships, and extracting meaningful insights that could support future machine learning or decision-making tasks.


## Data Quality Assessment
- No missing values are found
- 10000 duplicate records found which leads not-unique student_id(s)
- Categorical values are consistent
- Numerical values are in expected/suitable ranges

## Data Cleaning
- 10000 duplicate records were dropped leading to unique student_id(s)
- These duplicate records didn't give any extra information, means all the columns has same repeated values
- Dataset shape changes from 25000 rows to 15000 rows

## Variable Analysis

> Univariate Analysis

***Age***

_Histogram Tells_
- The Data is distributed normally
- There's no skewness in the data

_Boxplot Tells_
- There are no outliers in the data
- Records range from 14 to 19
- Q1 is 15
- Q2 is 16 (The Median)
- Q3 is 18
- Interquartile ranges from 15 to 18

***Overall Scores***

_Historgram Tells_
- The Data distribution is approximately normal with a slight right skew

_Boxplot Tells_
- There are no outliers in the data
- Records range from 0 to 100
- Q1 is ~48
- Q2 is 65 (The Median)
- Q3 is ~78
- Interquartile ranges from 45 to 78

***Categorical Columns***
- Almost all categorical columns are approximately equally distributed
- Whereas internet access is imbalanced, more students have internet access

> Bivariate Analysis

***Study Hours & Overall Score***
- They both have positive corelation of 0.905
- There are no situations like students studies a lot but has poor score

***Student Attendance & Overall Score***
- They both have positive corelation of 0.29
- They have weak positive corelation means that it's not like on increases and other also does
- It may or may not be affected by each other

***Study Method & Overall Score***
- Students using online videos have the highest average overall score, although the difference among study methods is small.

> Multivariate Analysis

***Scatterplot | Study Hours | Overall Scores | Gender***
- There's no gender specification, any gender can have high scores and greater study hours or vice versa

***Pivot Table | Overall Score | Parent Education***

***Correlation Heatmap***


## Conclusion
- The dataset initially contained 10,000 exact duplicate records, which were removed.
- No missing values or inconsistent categorical labels were found.
- Study hours show a very strong positive correlation (≈0.91) with overall score.
- Attendance has only a weak positive correlation (≈0.29) with overall score.
- Subject scores are highly correlated with the overall score.
- Age has almost no relationship with academic performance.
- Online video study method has the highest average score, although differences among study methods are small.
- Gender does not appear to change the relationship between study hours and overall score.

