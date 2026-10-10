"""Background job scheduler: ``registry/jobs.toml`` + launchd.

Jobs are plain shell / CLI commands on an interval (``every = "30m"``) or a
cron schedule (``cron = "30 7 * * *"``). ``codeagents jobs run`` — invoked by
a launchd agent every 15 minutes, see :mod:`.launchd` — starts whatever is
due, catching up on runs missed while the Mac slept (:mod:`.runner`).
"""
