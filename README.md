# HR analytics: who leaves, when and why

**Summary:** Analysis of 1,470 employees (237 left, 16.1%) to find who leaves, when, and what goes with leaving.
**Finding:** Overtime, the first two years, low pay and the Sales Representative role stand out; 58% of low-paid staff doing overtime left.

## Run
    pip install pandas numpy scipy scikit-learn matplotlib
    python analysis.py      # prints all results, writes output.txt, factor_summary.csv, screenshots/

## Data source (read this)
`attrition.csv` is the **IBM HR Employee Attrition** sample data (1,470 rows), taken from the `modeldata` package through the Rdatasets collection (https://github.com/vincentarelbundock/Rdatasets). IBM describes it as **a fictional data set created by IBM data scientists**, so these are not real employees and findings should not be used as facts about any real company. Income is monthly, in dollars.

## Questions and answers
### Who leaves?
| Group | Attrition |
|---|---|
| Overtime: yes / no | **30.5%** / 10.4% |
| Sales Representatives | **39.8%** (Research Directors 2.5%) |
| Lowest income quartile | **29.3%** (highest quartile 10.3%) |
| Travels frequently / non-travel | 24.9% / 8.0% |
| Age 18-25 | 35.8% (age 36-45: 9.2%) |
| Gender | No clear difference (p = 0.29) |

### When do they leave?
Attrition falls with tenure: **34.9%** in years 0-1, 18.4% in years 2-3, 13.1% in years 4-5, 8.1% after 11 years. Nearly a third of all leavers (31.6%) were in their first two years. Note: for leavers, tenure is length of service at leaving; for stayers it is service so far.

### Why (what goes with leaving)?
With factors considered together (logistic regression, cross-validated AUC 0.83), the strongest signs are overtime (odds ratio 5.4), Sales Representative role (5.1, compared with the baseline Healthcare Representative role), frequent travel (3.4), low work-life balance (3.0) and low environment satisfaction (2.9). Longer tenure, higher income and older age go with staying.

### Riskiest groups
| Group | Employees | Left | Attrition | Share of all leavers |
|---|---|---|---|---|
| Overtime + lowest income quartile | 106 | 62 | **58%** | 26% |
| Overtime + first 2 years | 104 | 53 | 51% | 22% |
| Overtime + frequent travel | 86 | 36 | 42% | 15% |
| Sales Representatives | 83 | 33 | 40% | 14% |
| No overtime, 4+ years | 728 | 55 | 8% | 23% |

Overtime staff are 28% of employees but 54% of leavers.

## Recommendations
1. **Tackle overtime first.** Cap hours, add staff where overtime is routine, and pay or give time off in lieu. Start with the 106 low-paid overtime staff.
2. **Fix the first two years.** Structured onboarding and check-ins at 30, 60 and 90 days, plus a named buddy.
3. **Review the Sales Representative role:** pay structure, targets and travel load.
4. **Pay review in the lowest income quartile.** Pay is mixed up with role, age and level, so treat this as something to test, not a proven cause.
5. **Ask people why.** Add exit interviews and a short stay survey, because this data shows who leaves, not their reasons.
6. **Measure it.** Track monthly attrition for these groups and judge a pilot by whether it falls against a comparison group.

Use the findings to change **jobs and policies**, not to judge individuals. Do not target people by age, marital status or gender.

Assumed cost: replacing a person costs about 50% of annual pay (a rough rule of thumb, set by me). On that basis the 237 leavers cost about **$6.8 million**.

## Limits
- Fictional data. Real results will differ.
- Associations, not causes. For example, overtime may be a symptom of a burned-out team, not a cause by itself.
- A single snapshot: no dates of leaving, so I cannot show trends over time.
- I tested about 14 factors, so some small p-values (for example promotion gap, p = 0.04) could be chance. Its pattern is also not steady (rates 19%, 15%, 10%, 16%), so I did not use it.
- Model odds ratios are for ranking factors, not for predicting a specific person.

## If I used AI tools, what I checked myself
AI helped write the code and documents. Tick only what you really did:
- [ ] I ran `analysis.py` and got the same numbers.
- [ ] I recalculated one attrition rate by hand (leavers divided by employees).
- [ ] I can explain overtime 30.5% vs 10.4% and why that is not proof of cause.
- [ ] I checked the data source and understood it is fictional.

## What I would do differently next time
Use real, dated exit data, add survival analysis (time to leaving), and test a fix with a pilot group.
