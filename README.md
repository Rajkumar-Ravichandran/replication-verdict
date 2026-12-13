# replication-verdict

Reproduce one **table cell** from a fictional working paper; write **[VERDICT.md](VERDICT.md)**.

```bash
make install
make check
```

`make check` runs lint, formatting, tests, and the offline replication pipeline. It writes `VERDICT.md` and prints the result as JSON.

To regenerate the synthetic data and verdict without running the checks, use `make demo`. The generated data and verdict stay local and are ignored by Git.

Status: `REPLICATED` | `PARTIAL` | `FAILED` with reason codes.
The JSON result and `VERDICT.md` include the coefficient's standard error and 95% confidence interval.

See [PLAN.md](PLAN.md).
