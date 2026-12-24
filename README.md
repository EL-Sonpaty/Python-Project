# Suicide rates by country, 1985–2016

A data analysis exercise in Python. It explores how suicide rates differ by age, sex, country, year and national income, then trains a model to see which of those factors matter most.

The aim is to practise cleaning, charting and modelling real public-health data. It gives no medical advice.

## The data

`master.csv` has 27,820 rows covering 101 countries from 1985 to 2016. Each row is one group of people in one country and year, with its age range, sex, population, number of suicides, rate per 100,000 people and the country's GDP.

## What the script does

1. **Cleans the data:** drops two columns it doesn't need, renames the rest and turns GDP into a number.
2. **Draws charts:** rates by age and sex, by country, by year, and against GDP per person.
3. **Trains a random forest** on 70% of the rows, tries 19 tree depths, and scores each on the other 30%.
4. **Ranks the factors** by how much the model relied on them.

Rows with a rate of zero are left out. The model is also given the number of suicides and the population, which the rate is worked out from, so a high score doesn't mean it can predict rates from social factors alone.

## Run it

```
pip install pandas numpy matplotlib seaborn scikit-learn
```

The script was exported from a Jupyter notebook. It reads `C:/Suicide.csv`, so change that line to `master.csv` first. It is easiest to follow step by step in a notebook, where each chart appears under its step.

## If you are struggling

If this subject touches you personally, please talk to someone you trust or a local helpline. [findahelpline.com](https://findahelpline.com) lists free helplines by country.
