"""News analysis: feeds → dedupe → story clusters → digests and alerts.

Pipeline (``codeagents news fetch``, normally every 30 min via ``codeagents
jobs``): :mod:`.sources` pulls RSS / Google News / Hacker News / GDELT /
RSSHub, :mod:`.dedup` drops exact and wire-copy duplicates, :mod:`.http`
extracts article text locally (trafilatura), :mod:`.store` keeps everything
in ``.codeagents/news.sqlite3``, :mod:`.embed` + :mod:`.cluster` group
articles into stories, :mod:`.watch` alerts on watchlist topics, and
:mod:`.digest` writes the daily / weekly map-reduce digest.

Read side: :mod:`.service` (agent tools ``news_search`` / ``news_digest`` /
``news_watch``, the CLI and the HTTP endpoints behind the GUI «Лента»).
Configuration: ``registry/news/sources.toml``; the watchlist lives in
``.codeagents/news/watchlists.toml``, seeded from the shipped
``registry/news/watchlists.toml`` (see :mod:`.config`).
"""
