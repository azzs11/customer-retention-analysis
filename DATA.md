# Data

## Source

**Online Retail II** — UCI Machine Learning Repository, dataset 502.
All transactions of a UK-based online gift retailer between 1 December 2009 and 9 December 2011
(1,067,371 rows across two yearly sheets that overlap on 1–9 December 2010; `retention fetch`
keeps each invoice from the later sheet only, leaving 1,044,848 rows).

- Page: <https://archive.ics.uci.edu/dataset/502/online+retail+ii>
- File: `online+retail+ii.zip`, SHA-256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`
  (pinned in `configs/data.toml`; first verified 27 November 2026)

## Licence and attribution

Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
Required attribution:

> Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

The data is not redistributed in this repository; `retention fetch` downloads it from UCI.

## Reproducing

```bash
uv run retention fetch                     # or: --from-file path/to/online+retail+ii.zip
uv run retention clean                     # writes data/clean/ and cleaning_report.json
uv run retention features --cutoff 2011-06-01
```

## Cleaning rules (in order)

| Step | Rule | Rows removed |
|---|---|---|
| missing_customer_id | No customer ID, so the line cannot be attributed | 235,287 |
| non_sale_invoice | Invoice is not `NNNNNN` or `CNNNNN` (e.g. `A…` bad-debt adjustments) | 0 after the step above |
| non_product_code | Postage, fees, manual adjustments, tests, gift vouchers (`configs/data.toml`) | 3,671 |
| exact_duplicate | Identical rows within a sheet | 11,667 |
| non_positive_price | Price ≤ 0 | 60 |
| inconsistent_sign | Cancellation with positive quantity or sale with negative quantity | 0 |
| unbacked_cancellation | Cancellation with no earlier purchase of that product by that customer (original order predates the data) | 1,586 |

Result: 792,577 lines. Of 17,586 cancellation lines, 15,874 were fully and 126 partially matched
to earlier purchases. Cancellations stay as their own dated negative lines, valued at the price
originally paid; see [ADR 0003](docs/adr/0003-cancellations-as-dated-lines.md).

Known reading traps: the sheet overlap above (22,523 rows), and spreadsheet type inference, which reads `Invoice` as an integer and silently nulls
every `C…` cancellation invoice. `read_workbook` forces string types, and a test guards it.
