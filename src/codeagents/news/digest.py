"""Daily / weekly digests: map-reduce over ranked story clusters.

* rank — :func:`codeagents.news.views.story_views` (size × source diversity
  × watchlist match) picks the top clusters of the window;
* map — one call to the ``general`` model per cluster: a headline and at
  most three one-sentence bullets, each ending with ``[n]`` markers that
  point at the numbered articles of the prompt. The code, not the model,
  turns markers into links, so every link is a real fetched article;
* reduce — one more call writes a short "what matters" overview.

Without a reachable model the digest falls back to an extractive version
(lead sentence + other outlets' headlines). Stories carried by a single
outlet are flagged. Output: ``<key>.md``, ``<key>.html`` and ``<key>.json``
in ``.codeagents/news/digests/`` with keys ``daily-YYYY-MM-DD`` and
``weekly-YYYY-MM-DD`` (the window's last day).
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from codeagents.news.config import (
    NewsConfig,
    NewsPaths,
    WatchTopic,
    default_paths,
    load_news_config,
    load_watchlists,
)
from codeagents.news.store import Article, NewsStore
from codeagents.news.views import StoryView, day_start, iso, parse_day, story_views

LLM = Callable[[str, str, int], str]  # (system, prompt, max_tokens) -> text

PERIODS = ("day", "week")
MAX_ARTICLES_PER_STORY = 6
EXCERPT_CHARS = 700
WEEKLY_EXTRA = 1.25

_LANG_NAMES = {"ru": "Russian", "en": "English", "uk": "Ukrainian", "de": "German"}
_LABELS = {
    "ru": {
        "daily": "Дайджест новостей", "weekly": "Недельный дайджест", "overview": "Главное",
        "articles": "статей", "stories": "сюжетов", "sources": "источников",
        "single": "один источник", "watch": "темы", "window": "Период",
        "generated": "Собран", "extractive": "без модели: заголовки и первые абзацы",
        "empty": "За этот период новостей нет. Запустите `codeagents news fetch`.",
    },
    "en": {
        "daily": "News digest", "weekly": "Weekly digest", "overview": "Top line",
        "articles": "articles", "stories": "stories", "sources": "sources",
        "single": "single source", "watch": "topics", "window": "Window",
        "generated": "Generated", "extractive": "no model: headlines and lead paragraphs",
        "empty": "No news in this window. Run `codeagents news fetch`.",
    },
}
_MARKER_RE = re.compile(r"\[(\d{1,2})\]")
_BULLET_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+(.*)$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Link:
    publisher: str
    url: str


@dataclass
class Bullet:
    text: str
    sources: list[Link] = field(default_factory=list)


@dataclass
class DigestStory:
    id: int
    title: str
    bullets: list[Bullet]
    size: int
    sources: int
    single_source: bool
    watch: list[str]
    links: list[Link]


@dataclass
class Digest:
    key: str
    period: str
    lang: str
    start: float
    end: float
    generated: float
    method: str  # llm | mixed (some stories fell back) | extractive
    model: str
    articles: int
    clusters: int
    overview: str
    stories: list[DigestStory]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["start_iso"] = iso(self.start)
        out["end_iso"] = iso(self.end)
        out["generated_iso"] = iso(self.generated)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Digest":
        stories = [
            DigestStory(
                **{
                    **s,
                    "bullets": [
                        Bullet(b["text"], [Link(**l) for l in b.get("sources", [])])
                        for b in s.get("bullets", [])
                    ],
                    "links": [Link(**l) for l in s.get("links", [])],
                }
            )
            for s in raw.get("stories", [])
        ]
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw and k != "stories"}
        return cls(**fields, stories=stories)


# ── windows ──────────────────────────────────────────────────────────


def digest_window(period: str, day: str | None, *, now: float) -> tuple[float, float, str]:
    """``(start, end, key)``: the 24 h / 7 days ending now (today) or at the end of ``day``."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)}")
    target = parse_day(day, now=now)
    today = datetime.fromtimestamp(now).date()
    if target > today:
        raise ValueError("the date is in the future")
    end = now if target == today else day_start(target + timedelta(days=1))
    span = 86400 if period == "day" else 7 * 86400
    prefix = "daily" if period == "day" else "weekly"
    return end - span, end, f"{prefix}-{target.isoformat()}"


# ── LLM plumbing ─────────────────────────────────────────────────────


def make_llm(profile: str = "general") -> tuple[LLM, str]:
    """Chat callable for model profile ``profile`` (falls back to the default model)."""
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.providers import RoutedRuntime
    from codeagents.core.schemas import Chat

    config = load_app_config()
    try:
        model = config.model(profile)
    except ValueError:
        model = config.model(None)
    runtime = RoutedRuntime(config)

    def _call(system: str, prompt: str, max_tokens: int) -> str:
        result = runtime.chat_with_metrics(
            model=model,
            chat=Chat.from_prompt(prompt, system=system),
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return result.content

    return _call, model.name


def _clean_reply(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _story_articles(view: StoryView) -> list[Article]:
    """Up to six articles, one per outlet first, originals before wire copies."""
    ordered = sorted(view.articles, key=lambda a: (a.dup_of is not None, not a.text, -a.ts))
    picked: list[Article] = []
    seen: set[str] = set()
    for article in ordered:
        name = (article.publisher or article.source).lower()
        if name not in seen:
            picked.append(article)
            seen.add(name)
        if len(picked) >= MAX_ARTICLES_PER_STORY:
            return picked
    for article in ordered:
        if article not in picked:
            picked.append(article)
        if len(picked) >= MAX_ARTICLES_PER_STORY:
            break
    return picked


def _excerpt(article: Article) -> str:
    body = " ".join((article.text or article.summary or "").split())
    if len(body) > EXCERPT_CHARS:
        body = body[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "…"
    return body


def story_prompt(view: StoryView, articles: list[Article], lang: str) -> tuple[str, str]:
    language = _LANG_NAMES.get(lang, "Russian")
    system = (
        "You write a concise, neutral news digest. Use only facts stated in the numbered "
        f"articles. Write in {language}, whatever the language of the articles."
    )
    lines = [f"Story covered by {len(view.publishers)} outlet(s), {view.size} article(s).", ""]
    for n, article in enumerate(articles, 1):
        when = datetime.fromtimestamp(article.ts).strftime("%Y-%m-%d %H:%M")
        lines.append(f"[{n}] {article.publisher or article.source} — {article.title} ({when})")
        excerpt = _excerpt(article)
        if excerpt:
            lines.append(excerpt)
        lines.append("")
    lines += [
        "Answer in exactly this format:",
        f"TITLE: <one-line headline in {language}>",
        "- <bullet> [n]",
        "",
        "Rules: at most 3 bullets, one sentence each, the key facts (who, what, numbers, "
        "when). End every bullet with the numbers of the articles that support it, like "
        "[1] or [2][3]. Do not add facts, opinions or links that are not in the articles.",
    ]
    return system, "\n".join(lines)


def parse_story_reply(text: str, articles: list[Article]) -> tuple[str, list[Bullet]]:
    title = ""
    bullets: list[Bullet] = []
    for raw in _clean_reply(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("TITLE:") or upper.startswith("ЗАГОЛОВОК:"):
            title = line.split(":", 1)[1].strip().strip("*# ")
            continue
        match = _BULLET_RE.match(line)
        if not match or len(bullets) >= 3:
            continue
        body = match.group(1).strip()
        numbers = [int(n) for n in _MARKER_RE.findall(body)]
        body = _MARKER_RE.sub("", body).strip().rstrip(" ,;")
        body = re.sub(r"\s+([.,;:!?])", r"\1", body).strip("* ")
        if not body:
            continue
        links: list[Link] = []
        for n in numbers:
            if 1 <= n <= len(articles):
                a = articles[n - 1]
                link = Link(a.publisher or a.source, a.href)
                if link not in links:
                    links.append(link)
        if not links and articles:
            links = [Link(articles[0].publisher or articles[0].source, articles[0].url)]
        bullets.append(Bullet(body, links))
    return title, bullets


def _first_sentences(text: str, limit: int = 280) -> str:
    text = " ".join((text or "").split())
    if not text:
        return ""
    out = ""
    for sentence in _SENTENCE_RE.split(text):
        if out and len(out) + len(sentence) > limit:
            break
        out = f"{out} {sentence}".strip()
    if len(out) > limit:
        out = out[: limit - 1].rsplit(" ", 1)[0] + "…"
    return out


def extractive_story(view: StoryView, articles: list[Article]) -> tuple[str, list[Bullet]]:
    lead = articles[0]
    bullets: list[Bullet] = []
    first = _first_sentences(lead.summary or lead.text or "") or lead.title
    bullets.append(Bullet(first, [Link(lead.publisher or lead.source, lead.href)]))
    for article in articles[1:]:
        if len(bullets) >= 3:
            break
        link = Link(article.publisher or article.source, article.href)
        bullets.append(Bullet(article.title, [link]))
    return view.title, bullets


def overview_prompt(stories: list[DigestStory], lang: str, period: str) -> tuple[str, str]:
    language = _LANG_NAMES.get(lang, "Russian")
    span = "day" if period == "day" else "week"
    system = f"You are a news editor. Write in {language}. Use only the facts given."
    lines = [f"The most important stories of the {span}, ranked:", ""]
    for n, story in enumerate(stories[:10], 1):
        lines.append(f"{n}. {story.title}")
        for bullet in story.bullets[:2]:
            lines.append(f"   - {bullet.text}")
    lines += [
        "",
        f"Write a 3-4 sentence overview of the {span} in {language}: what matters most and "
        "why. Plain prose: no lists, no headings, no links.",
    ]
    return system, "\n".join(lines)


# ── building ─────────────────────────────────────────────────────────


def build_digest(
    store: NewsStore,
    *,
    cfg: NewsConfig,
    period: str = "day",
    day: str | None = None,
    topics: list[WatchTopic] | None = None,
    llm: LLM | None = None,
    model_name: str = "",
    now: float | None = None,
    log: Callable[[str], None] | None = None,
) -> Digest:
    now = now or time.time()
    settings = cfg.settings
    start, end, key = digest_window(period, day, now=now)
    limit = settings.digest_clusters
    if period == "week":
        limit = int(round(limit * WEEKLY_EXTRA))
    all_views = story_views(store, start, end, topics=topics, limit=None)
    views = all_views[:limit]
    lang = settings.digest_lang
    stories: list[DigestStory] = []
    failures = 0  # after two failed calls the model is presumed down
    by_model = 0
    for n, view in enumerate(views, 1):
        articles = _story_articles(view)
        title, bullets = "", []
        if llm is not None and failures < 2:
            if log:
                log(f"  [{n}/{len(views)}] {view.title[:80]}")
            system, prompt = story_prompt(view, articles, lang)
            try:
                title, bullets = parse_story_reply(llm(system, prompt, 500), articles)
            except Exception as exc:
                failures += 1
                if log:
                    log(f"  model call failed: {exc}")
        if bullets:
            by_model += 1
        else:
            title, bullets = extractive_story(view, articles)
        links: list[Link] = []
        for article in articles:
            link = Link(article.publisher or article.source, article.href)
            if link not in links:
                links.append(link)
        stories.append(
            DigestStory(
                id=view.id,
                title=title or view.title,
                bullets=bullets,
                size=view.size,
                sources=len(view.publishers),
                single_source=view.single_source,
                watch=view.watch,
                links=links,
            )
        )
    if by_model == 0:
        method = "extractive"
    else:
        method = "llm" if by_model == len(stories) else "mixed"
    overview = ""
    if llm is not None and by_model and failures < 2:
        system, prompt = overview_prompt(stories, lang, period)
        try:
            overview = _clean_reply(llm(system, prompt, 400))
        except Exception as exc:
            if log:
                log(f"  overview failed: {exc}")
    return Digest(
        key=key,
        period=period,
        lang=lang,
        start=start,
        end=end,
        generated=time.time(),
        method=method,
        model=model_name if method != "extractive" else "",
        articles=sum(v.size for v in all_views),
        clusters=len(all_views),
        overview=overview,
        stories=stories,
    )


# ── rendering ────────────────────────────────────────────────────────


def _labels(lang: str) -> dict[str, str]:
    return _LABELS.get(lang, _LABELS["en"])


def _fmt(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d.%m.%Y %H:%M")


def _story_meta(story: DigestStory, labels: dict[str, str]) -> str:
    parts = [f"{story.sources} {labels['sources']}", f"{story.size} {labels['articles']}"]
    if story.single_source:
        parts.append(f"**{labels['single']}**")
    if story.watch:
        parts.append(f"{labels['watch']}: {', '.join(story.watch)}")
    return " · ".join(parts)


def _md_link(link: Link) -> str:
    name = link.publisher.replace("[", "(").replace("]", ")")
    return f"[{name}]({link.url.replace(')', '%29')})"


def render_markdown(digest: Digest) -> str:
    labels = _labels(digest.lang)
    heading = labels["daily"] if digest.period == "day" else labels["weekly"]
    date_label = digest.key.split("-", 1)[1]
    lines = [
        f"# {heading} · {date_label}",
        "",
        f"*{labels['window']}: {_fmt(digest.start)} – {_fmt(digest.end)} · "
        f"{digest.articles} {labels['articles']} · {digest.clusters} {labels['stories']}"
        + (f" · {digest.model}" if digest.model else "")
        + (f" · {labels['extractive']}" if digest.method == "extractive" else "")
        + "*",
        "",
    ]
    if not digest.stories:
        lines.append(labels["empty"])
        return "\n".join(lines) + "\n"
    if digest.overview:
        lines += [f"## {labels['overview']}", "", digest.overview, ""]
    for n, story in enumerate(digest.stories, 1):
        lines += [f"## {n}. {story.title}", "", f"*{_story_meta(story, labels)}*", ""]
        for bullet in story.bullets:
            refs = ", ".join(_md_link(l) for l in bullet.sources)
            lines.append(f"- {bullet.text}" + (f" ({refs})" if refs else ""))
        extra = [l for l in story.links if all(l not in b.sources for b in story.bullets)]
        if extra:
            lines.append("")
            lines.append("  " + " · ".join(_md_link(l) for l in extra[:6]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_HTML_STYLE = """
:root{--bg:#fbfaf7;--fg:#1d1d1f;--muted:#6b6b70;--line:#e4e1da;--accent:#2f6fde;--warn:#b5651d}
@media (prefers-color-scheme:dark){:root{--bg:#18181b;--fg:#ececee;--muted:#a1a1aa;
--line:#2e2e33;--accent:#7aa7ff;--warn:#e0a060}}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.15rem;margin:28px 0 4px}
.meta{color:var(--muted);font-size:.9rem}.warn{color:var(--warn);font-weight:600}
.overview{border-left:3px solid var(--accent);padding:4px 0 4px 14px;margin:20px 0}
ul{padding-left:20px;margin:8px 0}li{margin:4px 0}a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}.more{font-size:.85rem;color:var(--muted)}
"""


def render_html(digest: Digest) -> str:
    labels = _labels(digest.lang)
    e = html.escape
    heading = labels["daily"] if digest.period == "day" else labels["weekly"]
    date_label = digest.key.split("-", 1)[1]

    def link(l: Link) -> str:
        return f'<a href="{e(l.url, quote=True)}" rel="noopener">{e(l.publisher)}</a>'

    meta = (
        f"{labels['window']}: {_fmt(digest.start)} – {_fmt(digest.end)} · {digest.articles} "
        f"{labels['articles']} · {digest.clusters} {labels['stories']}"
        + (f" · {digest.model}" if digest.model else "")
        + (f" · {labels['extractive']}" if digest.method == "extractive" else "")
    )
    body = [f"<h1>{e(heading)} · {e(date_label)}</h1>", f'<p class="meta">{e(meta)}</p>']
    if not digest.stories:
        body.append(f"<p>{e(labels['empty'])}</p>")
    if digest.overview:
        body.append(f'<div class="overview"><strong>{e(labels["overview"])}.</strong> '
                    f"{e(digest.overview)}</div>")
    for n, story in enumerate(digest.stories, 1):
        bits = [f"{story.sources} {labels['sources']}", f"{story.size} {labels['articles']}"]
        meta_html = " · ".join(e(b) for b in bits)
        if story.single_source:
            meta_html += f' · <span class="warn">{e(labels["single"])}</span>'
        if story.watch:
            meta_html += f" · {e(labels['watch'])}: {e(', '.join(story.watch))}"
        items = "".join(
            f"<li>{e(b.text)}"
            + (f" ({', '.join(link(l) for l in b.sources)})" if b.sources else "")
            + "</li>"
            for b in story.bullets
        )
        extra = [l for l in story.links if all(l not in b.sources for b in story.bullets)]
        more = (f'<p class="more">{" · ".join(link(l) for l in extra[:6])}</p>' if extra else "")
        body.append(
            f"<h2>{n}. {e(story.title)}</h2><p class=\"meta\">{meta_html}</p><ul>{items}</ul>{more}"
        )
    return (
        "<!doctype html><html lang=\"{lang}\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>{title}</title><style>{style}</style></head>"
        "<body><main>{body}</main></body></html>\n"
    ).format(
        lang=e(digest.lang),
        title=e(f"{heading} {date_label}"),
        style=_HTML_STYLE,
        body="\n".join(body),
    )


# ── persistence ──────────────────────────────────────────────────────


def save_digest(digest: Digest, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for ext, content in (
        ("md", render_markdown(digest)),
        ("html", render_html(digest)),
        ("json", json.dumps(digest.to_dict(), ensure_ascii=False, indent=1)),
    ):
        target = directory / f"{digest.key}.{ext}"
        tmp = target.with_suffix(f".{ext}.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
        paths[ext] = str(target)
    return paths


def load_digest(directory: Path, key: str) -> dict[str, Any] | None:
    meta = directory / f"{key}.json"
    md = directory / f"{key}.md"
    if not md.exists():
        return None
    out: dict[str, Any] = {"key": key, "markdown": md.read_text(encoding="utf-8")}
    if meta.exists():
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            out.update({k: raw.get(k) for k in ("period", "lang", "method", "model",
                                                 "articles", "clusters", "start_iso", "end_iso",
                                                 "generated_iso")})
            out["stories"] = len(raw.get("stories") or [])
        except ValueError:
            pass
    html_path = directory / f"{key}.html"
    if html_path.exists():
        out["html_path"] = str(html_path)
    out["path"] = str(md)
    return out


def list_digests(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    out = []
    for md in sorted(directory.glob("*.md"), reverse=True):
        key = md.stem
        period = "week" if key.startswith("weekly-") else "day"
        out.append({"key": key, "period": period, "date": key.split("-", 1)[-1],
                    "modified": iso(md.stat().st_mtime)})
    return out


def digest_key(period: str, day: str | None, *, now: float | None = None) -> str:
    return digest_window(period, day, now=now or time.time())[2]


def run_digest(
    *,
    period: str = "day",
    day: str | None = None,
    paths: NewsPaths | None = None,
    config: NewsConfig | None = None,
    store: NewsStore | None = None,
    use_llm: bool = True,
    llm: LLM | None = None,
    model_name: str = "",
    notifier: Callable[[str, str, str | None], None] | None = None,
    now: float | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build, save and (optionally) announce a digest; returns the saved paths."""
    paths = paths or default_paths()
    cfg = config or load_news_config(paths.sources)
    if use_llm and llm is None:
        try:
            llm, model_name = make_llm(cfg.settings.digest_model)
        except Exception as exc:
            print(f"news: digest model unavailable ({exc}); writing an extractive digest",
                  file=sys.stderr)
            llm = None
    own = store is None
    store = store or NewsStore(paths.db)
    try:
        digest = build_digest(
            store,
            cfg=cfg,
            period=period,
            day=day,
            topics=load_watchlists(paths.watchlists, seed=paths.watchlists_seed),
            llm=llm if use_llm else None,
            model_name=model_name,
            now=now,
            log=log,
        )
    finally:
        if own:
            store.close()
    saved = save_digest(digest, paths.digests_dir)
    if notifier is not None and digest.stories:
        top = digest.stories[0].title
        title = "CodeAgents · " + _labels(digest.lang)["daily" if period == "day" else "weekly"]
        notifier(title, f"{len(digest.stories)} · {top}", None)
    return {"key": digest.key, "stories": len(digest.stories), "method": digest.method,
            "model": digest.model, "paths": saved}


__all__ = [
    "Digest",
    "DigestStory",
    "build_digest",
    "digest_key",
    "digest_window",
    "extractive_story",
    "list_digests",
    "load_digest",
    "make_llm",
    "parse_story_reply",
    "render_html",
    "render_markdown",
    "run_digest",
    "save_digest",
    "story_prompt",
]
