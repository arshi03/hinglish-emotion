# Is it the language, or just a few words?

**Hindi, English and emotion in Hinglish tweets**

Term project for the B.Sc. (Honours) in Data Science and Artificial Intelligence, Indian Institute of Technology Guwahati.

**Author:** Arshiya Dutta (Roll Number: 23035010681)

**Interactive dashboard:** https://arshi03.github.io/hinglish-emotion/

## The question

Hinglish speakers are known to use more Hindi when they are negative. Does that run through the whole tweet, or is it created by a few common words such as "happy birthday" and Hindi insults?

## The answer

It is mostly the language. Common phrases and topic also play a part.

| Test on 5,522 held-out tweets | Gap (percentage points) | 95% interval |
|---|---|---|
| No change | 30.8 | 28.9 to 32.8 |
| 1. Delete the 100 most emotional words | 28.3 | 26.3 to 30.3 |
| 2. Drop every tweet that contains them | 18.8 | 12.6 to 25.0 |
| 3. Count grammar words only | 38.3 | 35.8 to 40.8 |

*Gap = average Hindi share of negative tweets minus that of positive tweets.*

![The gap as emotional words are removed](figures/fig4_removal_tests.png)

The gap is much smaller in political tweets (11.2) than in other tweets (34.3).

## A small model shows the risk

A logistic regression model tried to guess whether a held-out tweet was negative or positive.

| What the model sees | Correct answers | Mostly Hindi positive tweets misread as negative |
|---|---|---|
| A. Hindi share only | 72.6% | 67.6% |
| B. 100 emotional words | 83.0% | 34.8% |
| C. Both together | 84.1% | 35.3% |

Language alone looks useful, but it treats happy Hindi tweets unfairly.

## What is in this repository

| Folder | Contents |
|---|---|
| `src/` | `analysis.py` (all calculations), `make_figures.py`, `make_dashboard.py` and the dashboard template |
| `data/word_lists/` | Word lists for tag corrections, names and grammar words |
| `data/processed/` | One row per tweet with its measurements. No tweet text or usernames |
| `results/` | Every number and table used in the report |
| `figures/` | The seven figures |
| `docs/` | The interactive dashboard |
| `report/` | Appendix with step-by-step calculations |

`results/word_table.csv` and `results/top100_meaning_words.csv` contain some abusive words, because they come from real tweets.

## Data

SentiMix Hinglish, from SemEval-2020 Task 9, by Patwa et al. (2020), licensed under CC BY 4.0: https://doi.org/10.5281/zenodo.3974927

The original tweets are not copied here. The language tags were corrected for this project, as described in the report.

> P. Patwa et al., "SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets", Proc. SemEval, 2020, pp. 774-790.

**Read the step-by-step calculations:** https://github.com/arshi03/hinglish-emotion/blob/main/report/Appendix_Calculations.pdf

## Run it again (optional)

All results are already included. To repeat the analysis, download `Semeval_2020_task9_data.zip` from the link above, then:

```bash
pip install -r requirements.txt
python src/analysis.py path/to/Semeval_2020_task9_data.zip
python src/make_figures.py
python src/make_dashboard.py
```

## Limitations

- Some language tags are still wrong, mainly for rare spellings.
- The tweets were collected by searching for Hindi words, so they do not represent all Hinglish.
- The results show a link between language and emotion, not a cause.
