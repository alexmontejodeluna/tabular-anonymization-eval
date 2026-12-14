# Can we share this customer table?

[![tests](https://github.com/alexmontejodeluna/tabular-anonymization-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/tabular-anonymization-eval/actions/workflows/tests.yml)

A company wants to give a table of people to an analytics vendor or a data science team. Removing names is not enough: age, sex, education and country together can point to one person. This repository compares three ways of preparing such a table and measures, on the same 16,000 census records, how much each one still allows an attacker to learn and how useful the data stays.

- **k-anonymity**: generalise the columns an outsider could know (age, sex, race, marital status, country, education) until every combination is shared by at least k people, and drop the rows that cannot be hidden.
- **Differentially private synthetic data**: fit a model of the table with MST (McKenna et al., 2021) under a privacy budget ε, then release generated rows instead of real ones.
- **Two baselines**: the original rows, and the original rows with the numbers put into bands.

The privacy checks follow the three risks in the European guidance on anonymisation (Article 29 Working Party, Opinion 05/2014): singling someone out, linking a record to a person, and inferring something about them.

![Membership attack, model quality and query error for each release](assets/anonymization_overview.png)

## Results

16,000 people released, 2,000 of them and 2,000 people outside the table as attack targets, 10,561 other people as the test set. Synthetic rows: mean of 3 runs (± standard deviation).

| Release | People unique on the 6 known columns | Membership attack AUC (0.5 = no signal) | Income inference advantage | Income model AUC on real test people | Error in share over 50K by group |
|---|---|---|---|---|---|
| Original rows | 22.2% | 0.94 | +6.6 points | 0.923 | 0 |
| Numbers in bands | 12.4% | 0.85 | +3.6 points | 0.914 | 0 |
| k-anonymity, k = 5 | 0% (154 rows dropped) | 0.76 | −0.4 points | 0.921 | 0.1 points |
| k-anonymity, k = 20 | 0% (206 rows dropped) | 0.71 | −1.5 points | 0.918 | 0.4 points |
| DP synthetic, ε = 1 | not applicable | 0.50 ± 0.004 | +0.8 points | 0.807 ± 0.011 | 10.1 points |
| DP synthetic, ε = 3 | not applicable | 0.50 ± 0.001 | +0.3 points | 0.834 ± 0.005 | 10.0 points |
| DP synthetic, ε = 10 | not applicable | 0.50 ± 0.003 | +0.5 points | 0.835 ± 0.008 | 10.1 points |

95% bootstrap intervals for the attack AUC: 0.936–0.949 (original), 0.841–0.861 (bands), 0.753–0.774 (k = 5), 0.704–0.726 (k = 20). Every number comes from [`results/metrics.json`](results/metrics.json); one file per release and run is in [`results/releases/`](results/releases).

## What I found

**With no names or IDs, one person in five was still exposed.** In the original 16,000 rows, 3,550 people (22.2%) are the only one with their combination of age, sex, race, marital status, country and education. Anyone who knows those six facts about them finds their row, income included. Putting the numbers into bands only halves that (12.4%).

**k-anonymity fixed singling out at almost no cost to the model.** With k = 5 the search chose 20-year age bands, white/non-white, married/not married, US/outside US and five education groups, and dropped 154 rows (1%). The income model lost 0.002 AUC and the share over 50K by education, sex or marriage moved by at most 0.6 points. At k = 20 the search removed age entirely.

**But k-anonymity does not hide who is in the table.** The columns outside the six known ones (occupation, hours, capital gains, relationship) are released as they are, so they still make most rows distinctive. An attacker who already holds someone's full record finds an identical row for 99.2% of people in the k = 5 table and for 46.1% of people who are not in it (AUC 0.76). k-anonymity is designed against singling out by the chosen columns; it says nothing about this attack.

**The synthetic data gave this attack nothing, and lost relationships analysts need.** Against the DP releases the attack scores 0.50 at every ε tested: identical rows appear for 21.7% of people in the table and 20.8% of people outside it, because common profiles repeat. The cost showed up in the analysis. MST keeps a tree of 12 two-column relationships out of the 78 possible, and education is linked to income only through a long chain (occupation, sex, relationship). In the real data 62.1% of people with a postgraduate degree earn over 50K and 5.1% of those without a high school diploma; in the ε = 1 synthetic data both groups sit at about 24%. More budget did not help: ε = 10 kept nearly the same tree, so the error stayed at 10 points while the model AUC rose only from 0.807 to 0.835.

**The default sampler broke the data without changing any column on its own.** My first synthetic tables matched every single-column distribution, yet 56% of synthetic widowed people earned over 50K (8% in the real data). In mbi 1.1.0, the library SmartNoise uses, the default "round" sampler assigns each column's values in row order within every group of parent values, so two columns that share a parent end up aligned with each other. I draw rows independently from the fitted model instead (`method="sample"`), which is post-processing and does not change the privacy guarantee. Checking one-column distributions would not have caught this; checking a cross-tab did.

## Check your own table

```bash
pip install -e .
tabanon check customers.csv --qi age,postcode,sex --k 5
```

On the original Adult file (no header, columns by position):

```text
$ tabanon check data/adult.data --no-header --qi 0,9,8,5,13,3
Rows: 32,561
Quasi-identifiers: 0, 9, 8, 5, 13, 3
Unique on those columns: 5,594 rows (17.2%)
Smallest group: 1
Rows in groups smaller than 5: 10,138 (31.1%)
Columns that are almost unique per row: 2 (66% distinct)
```

Column 2 is `fnlwgt`, a survey weight. Nobody would call it an identifier, but 66% of its values are distinct, so it pins most rows on its own. This repository drops it before any release.

## How it works

- **Data**: UCI Adult (Becker & Kohavi, 1996), 32,561 rows, 13 columns after dropping `fnlwgt` and `education_num` (a copy of `education`). Fixed split with seed 0: 16,000 people in the shared table, 6,000 known outsiders for the attacks, 10,561 for testing.
- **k-anonymity** ([`kanon.py`](src/tabanon/kanon.py)): one hierarchy per known column (for example age: exact, 5, 10 and 20-year bands, hidden). The search tries all 1,080 combinations, keeps those that drop at most 2% of rows, and picks the one with the lowest information loss (Iyengar, 2002).
- **DP synthetic data** ([`synth.py`](src/tabanon/synth.py)): numbers are put into fixed public bands and the category lists are fixed in advance, so only the MST fit sees the private rows. δ = 10⁻⁹. The noise comes from OpenDP's secure random generator, which cannot be seeded on purpose, so each run differs; I report three runs per ε.
- **Singling out**: share of the 16,000 people whose six known columns match exactly one released row. Not applicable to synthetic rows, which are not people.
- **Membership attack** (linkability): the attacker holds the full record of 2,000 people in the table and 2,000 outside it, and scores each by the distance to the closest released row (mismatched columns plus scaled numeric differences).
- **Income inference**: the attacker knows a person's six columns and guesses whether they earn over 50K from the released rows that share them. Advantage = accuracy on people in the table minus accuracy on people outside it.
- **Utility**: gradient boosting trained on each release and tested on the 10,561 real test people, expressed in the release's format; plus the share over 50K by education group, by married or not and by sex, compared with the real 16,000.

## Reproduce

```bash
pip install -e ".[synth,dev]"
tabanon download        # fetches the original file and checks its SHA-256
tabanon run --force     # about 4 minutes on 2 CPU cores
tabanon report && tabanon plot
pytest
```

The original-rows and k-anonymous releases are deterministic, and a test rebuilds them and compares them with the committed results. The synthetic runs will differ slightly each time, within the spread shown above.

## Limitations

- One dataset, one split, and the six known columns are my choice. With other known columns the k-anonymous tables would look different.
- The membership attack is a simple distance attack. Stronger attacks could do better against the original and k-anonymous tables. For the synthetic data, differential privacy bounds every attack, not only this one, but at ε = 1 the bound is loose: an attacker's true-positive rate can be up to e¹ ≈ 2.7 times its false-positive rate, plus δ. An AUC of 0.50 means this attack found nothing, not that no attack could.
- I tried AIM, a method from the same authors that chooses which relationships to keep using more of the budget. After about 10 minutes it had spent 9% of its budget on 2 CPU cores, so I left it out. It is the next thing to test for the education–income loss.
- The category lists come from the dataset's documentation. In this file every documented category occurs, so fixing them in advance reveals nothing; for a real table, take them from a codebook, not from the data.
- Synthetic data does not by itself settle whether a release counts as anonymous under the GDPR. That still needs a documented assessment.

## References

- Article 29 Working Party (2014). *Opinion 05/2014 on Anonymisation Techniques* (WP216).
- Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 (CC BY 4.0).
- Iyengar, V. S. (2002). Transforming data to satisfy privacy constraints. *KDD*.
- McKenna, R., Miklau, G. & Sheldon, D. (2021). Winning the NIST Contest: A scalable and general approach to differentially private synthetic data. *Journal of Privacy and Confidentiality*.
- Sweeney, L. (2002). k-anonymity: a model for protecting privacy. *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*.

## Licence

Code: MIT. Data: UCI Adult, CC BY 4.0; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
