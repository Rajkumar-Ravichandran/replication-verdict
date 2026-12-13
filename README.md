# replication-verdict

Reproduce one **table cell** from a fictional working paper; write **[VERDICT.md](VERDICT.md)**.

```bash
pip install -e ".[dev]"
make check
```

Status: `REPLICATED` | `PARTIAL` | `FAILED` with reason codes.
The JSON result and `VERDICT.md` include the coefficient's standard error and 95% confidence interval.

See [PLAN.md](PLAN.md).
