"""Training scaffolding: job specs, preflight, a resumable runner, resource guard.

There is deliberately NO real trainer backend here yet (no QLoRA/PEFT code): training needs
eligible, labelled data and a GPU run this repository cannot honestly fake. What exists is
everything AGENTS.md requires AROUND training: jobs read only audited ``train/`` data, run only
when resources allow, yield to interactive work, resume from checkpoints, record code/config/
base model/dataset manifest/seeds/metrics/hardware, and produce a *candidate* that never replaces
the active model (see ``napmem.models``). A fake backend exists for tests only.
"""
