# Related work

## Leakage

- **Kapoor, S. & Narayanan, A. (2023).** Leakage and the reproducibility crisis in
  machine-learning-based science. *Patterns* 4(9), 100804.
  [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804).
  The leakage types named in [Case 001](autopsy.md) and the information sheet in the
  [model card](model-card.md) come from this paper.
- **Chorev, S. et al. (2022).** Deepchecks: A library for testing and validating machine learning
  models and data. *JMLR* 23(285), 1–6. [Paper](https://jmlr.org/papers/v23/22-0281.html).
  A broad, general-purpose validation library. The Leakage Auditor here is much narrower: it knows
  the transactions behind the features, so it can rebuild them as of the cutoff and compare, and
  its detection rate is measured against leaks planted at known strengths.

## Buying behaviour

- **Fader, P. S., Hardie, B. G. S. & Lee, K. L. (2005).** "Counting your customers" the easy way: An
  alternative to the Pareto/NBD model. *Marketing Science* 24(2), 275–284.
  [doi:10.1287/mksc.1040.0098](https://doi.org/10.1287/mksc.1040.0098).
  The BG/NBD model that matches gradient boosting in [RetentionBench](benchmark.md).

## Churn and profit

- **Verbeke, W. et al. (2012).** New insights into churn prediction in the telecommunication sector:
  A profit driven data mining approach. *European Journal of Operational Research* 218(1), 211–229.
  [doi:10.1016/j.ejor.2011.09.031](https://doi.org/10.1016/j.ejor.2011.09.031).
- **Manzoor, A. et al. (2025).** e-Profits: A business-aligned evaluation metric for
  profit-sensitive customer churn prediction. [arXiv:2507.08860](https://arxiv.org/abs/2507.08860).

Both score churn models by profit instead of accuracy, on telecom customers. In a subscription,
leaving is an event with a date. In a shop it has to be inferred from silence, which is why the
definition of *lost* in the [method](method.md) matters so much here.

## Who can be saved

- **Ascarza, E. (2018).** Retention futility: Targeting high-risk customers might be ineffective.
  *Journal of Marketing Research* 55(1), 80–98.
  [doi:10.1509/jmr.16.0163](https://doi.org/10.1509/jmr.16.0163).
- **Lemmens, A. & Gupta, S. (2020).** Managing churn to maximize profits. *Marketing Science* 39(5),
  956–973. [doi:10.1287/mksc.2020.1229](https://doi.org/10.1287/mksc.2020.1229).

Ascarza's title is the most important caveat to this project: the customers most likely to leave are
not necessarily the ones a campaign can keep. Learning who responds takes an experiment in which
some customers are left alone at random. This dataset has none, so the save rate is an assumption
that is the same for everyone.
