# Per-instance results

One CSV per configuration, one row per instance. 

## browsecomp_plus/ (BrowseComp-Plus, N = 100)

| File | Configuration |
| --- | --- |
| `baseline.csv` | Baseline |
| `fixed4.csv` | Fixed-4 |
| `fixed4_kr.csv` | Fixed-4 + K/R |
| `kr_guidance_only.csv` | K/R guidance only |
| `kr_rstop.csv` | R-stop |
| `kr_rstop_kveto.csv` | R-stop + K-veto |
| `join_stop.csv` | Join-stop |

## finance_agent/ (FinanceAgent, N = 50)

| File | Configuration |
| --- | --- |
| `baseline.csv` | Baseline |
| `fixed4.csv` | Fixed-4 |
| `kr_natural.csv` | K/R natural completion |
| `kr_rstop.csv` | R-stop |
| `kr_rstop_kveto.csv` | R-stop + K-veto |

## Columns

- `instance`: instance index within the benchmark sample used in the paper.
- `is_correct`: 1 if the judge marked the final answer correct, else 0.
- `rubric_score`: rubric score of the final answer (FinanceAgent only).
- `evidence_recall`: fraction of the instance's gold evidence documents retrieved during the run (BrowseComp-Plus only).
- `n_gold_evidence`: number of gold evidence documents for the instance (BrowseComp-Plus only).
- `tokens`: total tokens consumed on the instance.


