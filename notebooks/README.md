# notebooks/

Optional, exploratory only. **Not the source of truth.**

The authoritative pipeline lives in `../src/` and produces every reported number
and plot deterministically (`torch.manual_seed(42)`). Anything explored here must
be promoted into `src/` — with a naive baseline and honest evaluation — before it
counts as a result.
