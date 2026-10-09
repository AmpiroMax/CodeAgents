# Архитектура v2: предложение (октябрь 2026)

Ответ на вопросы: почему агентам тесно и медленно, что пришло на смену MCP,
как переключать инференс с Ollama на других провайдеров, как добавить Meta Muse,
как сделать нативное аудио и веб-агента с параллельным поиском.
Все цифры ниже — замеры на этом репозитории и этой машине (M3 Max, 36 ГБ,
Ollama 0.32.5) либо ссылки на первоисточники.

## 1. Почему контекст забит и генерация медленная (замеры)

| Что | Замер до правок |
|---|---|
| Постоянная «плата» режима agent | 6.7k токенов на каждый запрос (21% окна 32k): 34 инструмента = 6.3k |
| Схемы инструментов в реальном трафике | 40% всех prompt-токенов |
| Результаты инструментов | 66% токенов в чатах; лимита не было (web_search ~4.7k, read_file до 32k) |
| Скорость prefill qwen3.6-27b dense | ~100–120 ток/с без кеша → каждые 10k промахнувшихся токенов ≈ 1.5 мин |
| Окно контекста | `num_ctx` через `/v1` Ollama **игнорирует** (проверено: просили 6144 — получили 32768) |

Главные причины задержек:
1. История переигрывалась в другом формате (thinking и JSON вызовов склеивались
   в текст) → кеш промпта Ollama промахивался на 2-м сообщении → каждый новый
   ход пользователя = полный пересчёт ~25k токенов (3–4 минуты до первого токена).
2. Суммаризация «молотила»: синхронный LLM-вызов, переписывала всю историю и
   съедала 63% всего prefill в симуляции.
3. Модель не знала, где находится: в промпте не было рабочей папки, а промпт
   ссылался на несуществующие инструменты (`list_directory`, `search`, `git_status`).
4. `bash` был сломан (без параметров — любой вызов отклонялся) и не виден в agent.

**Сделано в ветке `overnight/agents-v2`:** всё перечисленное исправлено (см. коммиты),
набор инструментов agent сокращён до ~15, результаты ограничены, двухуровневая
компакция (сначала без LLM), окно контекста берётся у Ollama (`/api/ps`),
текстовые вызовы инструментов распознаются, cwd сохраняется.

Модель: dense 27B на 36-гигабайтном M3 Max (300 ГБ/с) упирается в ~18 ток/с
генерации. MoE с 3B активных параметров (`qwen3.6:35b-a3b-coding-*`) в разы быстрее —
см. результаты турнира. `qwen3-coder-next:q4_K_M` (51 ГБ) в 36 ГБ не помещается.

## 2. Что вместо MCP

Протокола «лучше MCP» не появилось: MCP передан в Linux Foundation (AAIF),
спецификация 2026-07-28 стала stateless. Поменялось то, **как клиенты потребляют
инструменты** — показывать модели только нужное и держать сырые данные вне её
контекста:

| Подход | Суть | Эффект (по источникам) | Для нас |
|---|---|---|---|
| **Agent Skills** (SKILL.md, открытый стандарт с дек. 2025) | В промпте только имя+описание навыка, тело грузится при использовании | SkillsBench: 33.9→50.5%; «gh + skill» ≈200 ток. против ~23–50k у GitHub MCP | Да, первым |
| **Поиск инструментов** | `search_tools` + `call_tool`, схемы подгружаются по запросу | Anthropic: −85% токенов; RAG-MCP: точность выбора 13.6→43.1% | Да; фиксированный массив tools ради KV-кеша |
| **Code mode** | Модель пишет скрипт против типизированных API в песочнице | −30…98% токенов на многошаговых задачах | Эксперимент: замеров на ~27B нет |
| **Сабагенты** | Разведка/поиск/ревью в отдельном контексте, наверх — сводка ≤1–2k | Claude Code, Codex, Gemini CLI | Да |
| **ACP** (Zed/JetBrains) | Протокол редактор↔агент | Zed 1.0 стабилен | Опционально |
| **MCP** | Подключение внешних систем | — | Только как адаптер: долгоживущие сессии, никогда не сырые схемы в промпт |

Источники: anthropic.com/engineering/code-execution-with-mcp (2025-11-04),
anthropic.com/engineering/advanced-tool-use (2025-11-24), blog.cloudflare.com/code-mode,
arXiv 2602.12670 (SkillsBench), arXiv 2505.03275 (RAG-MCP),
blog.modelcontextprotocol.io/posts/2026-07-28.

## 3. Целевая архитектура

```
 GUI (проекты+чаты) / VS Code & Cursor / TUI / MCP-server   ← тонкие клиенты
                │
   Sessions API v2: проекты, серверные запуски, события, отмена, inbox
                │
 ┌──────────────┴───────────────┐
 │ Agent Runtime (context engine)│ стабильный префикс, лимиты, artifact store,
 │ роли: coder/explorer/researcher│ двухуровневая компакция, сабагенты
 └───┬──────────────┬───────────┘
     │              │
 Capabilities   Web Swarm (asyncio): поиск ∥ fetch ∥ extract → малая модель
 core tools,    (map) → evidence store → gap-анализ → writer
 skills, tool
 search, MCP-адаптер
     │
 Inference Gateway: провайдеры + каталог моделей + роли + quirks
   ├ ollama (нативный /api/chat: num_ctx, keep_alive, think)
   ├ openai_compat (llama-server, LM Studio, mlx_lm, vllm-mlx, OpenRouter, Meta, …)
   ├ anthropic (Messages)
   └ runtime manager (ca-services: ollama / llama-server router / mlx)
```

Sessions API v2 — `docs/api-sessions-v2.md` (в работе в этой же ветке).

## 4. Inference Gateway: смена провайдеров

Было: один глобальный `base_url` + ключ на все модели.

**Сделано (ветка `inference-gateway-v2`):** `src/codeagents/core/runtime/providers/`.

- `[providers.<id>]` в `config/models.toml`: `kind` (`openai_compat` | `ollama` |
  `anthropic`), `base_url`, `api_key_env` или `api_key_keychain` (macOS Keychain,
  `security find-generic-password -s … -a … -w`, кешируется, в логи не попадает),
  `locality` (`local` | `cloud`; облако ходит через `HTTP(S)_PROXY`, локальные — нет),
  `headers`, `auth_scheme` (`bearer` | `api-key` у Яндекса | `x-api-key` у Anthropic),
  `quirks` (`server`, `reasoning_field`, `send_back_reasoning`, `tool_choice`,
  `context_window`, `extra_body`, …).
- `[runtime]` остался и виден как провайдер `default` — конфиги без `[providers]`
  работают как раньше. `[runtime].default_provider` / `embedding_provider` —
  куда идут модели без `provider` и эмбеддинги (по умолчанию `default`).
- `[models.x] provider = "<id>"`; сырое имя `"<provider>/<model>"`
  (`openrouter/meta/muse-spark-1.3`) режется по первому `/`, только если префикс —
  настроенный id.
- Адаптеры: `openai_compat` (бывший `OpenAICompatibleRuntime`, имя сохранено;
  Ollama-`options` и `/api/ps` — только для Ollama, у llama-server окно берётся из
  `/props`), `ollama` (нативный `/api/chat`: `num_ctx` из `registry/model_params`,
  `keep_alive`, `think`; включается только через `kind = "ollama"`), `anthropic`
  (Messages + SSE, tool_use/tool_result, подписанные thinking-блоки переигрываются в
  цикле инструментов). Все отдают прежние нормализованные события.
- `AgentCore.runtime` — `RoutedRuntime`: выбирает провайдера по модели, поэтому
  разные чаты/модели одновременно ходят к разным провайдерам. Для облачных моделей
  окно контекста берётся из `context_tokens` профиля с первого хода.
- HTTP: `GET /providers` (`?health=1` — проверка), `POST /providers/{id}/test`,
  у `GET /models` добавлены `provider` и `locality`. Ключи наружу не отдаются (`has_key`).
- Пресеты: `config/providers.example.toml` (ollama-native, llama.cpp, LM Studio,
  mlx_lm, vllm-mlx, OpenRouter, Meta, Groq, DeepSeek, Gemini, Yandex, Anthropic,
  `muse-glimmer:30b-mlx`, `muse-spark-1.3`).

Как переключить модель на другого провайдера:

```toml
[providers.meta]
kind = "openai_compat"
base_url = "https://api.meta.ai/v1"
api_key_keychain = { service = "codeagents", account = "meta" }   # или api_key_env = "META_API_KEY"

[providers.ollama]                 # нативный API: num_ctx/keep_alive реально применяются
kind = "ollama"
base_url = "http://127.0.0.1:11434"
keep_alive = "30m"

[models.spark]
name = "muse-spark-1.3"
provider = "meta"
context_tokens = 1048576

[models.glimmer]
name = "muse-glimmer:30b-mlx"
provider = "ollama"
context_tokens = 131072
```

Ключ в Keychain: `security add-generic-password -s codeagents -a meta -w`.
Проверка: `codeagents runtime` (все провайдеры) или `POST /providers/meta/test`.
Всё сразу на нативный Ollama: `[runtime] default_provider = "ollama"`.

Не сделано: GigaChat (OAuth-токен + российский корневой сертификат + формат
`functions`; обходной путь — локальный прокси gpt2giga как `openai_compat`),
LiteLLM не используется (24.03.2026 версии 1.82.7–1.82.8 на PyPI были
скомпрометированы), runtime manager в ca-services (подъём `llama-server`/`mlx_lm.server`),
каталог моделей облачных провайдеров в `/inference/models`, адаптивный thinking
Anthropic только через `quirks.thinking`.

Сравнение runtime на M3 Max (один источник, май 2026, Qwen3.6-35B-A3B 4-bit):
mlx-lm 163 ток/с, vllm-mlx 155, Ollama MLX preview 55 (до июньского ускорения
Ollama MLX на ~20%). Нужно перемерить у себя.

## 5. Meta Muse (проверено по dev.meta.ai/docs и ollama.com/library)

| | Muse Spark 1.3 | Muse Glimmer 30B |
|---|---|---|
| Веса | закрытые, только API | открытые, Apache 2.0 |
| Где | `https://api.meta.ai/v1` (OpenAI CC/Responses + Anthropic Messages), OpenRouter `meta/muse-spark-1.3` | `ollama pull muse-glimmer:30b-mlx` (19 ГБ) / GGUF |
| Контекст | 1M | 128K |
| Модальности | текст, изображения, видео, PDF; аудио в 1.3 «не полностью поддержано» (в 1.2 есть) | текст + изображения |
| Цена | $1.25 / $4.25 за 1M ток.; дешёвый Contributor-тариф = Meta обучается на ваших данных | бесплатно, локально |
| Качество (данные Meta) | DeepSWE 75.4, Terminal-Bench 88.8 | ≈ Qwen3.6-27B в SWE-bench, лучше в tool-use (MCP Atlas 75.5 vs 62.5), хуже в Terminal-Bench (51.7 vs 60.7) |

Нюансы: бенчмарки — заявления Meta; доступность API из России не подтверждена;
у Glimmer заявлено 28.4% успешных prompt-injection атак (важно для веб-агента).
Glimmer участвует в ночном турнире; Spark — после Inference Gateway.

## 6. Нативное аудио (Qwen / Gemma / MiMo)

| Модель | Аудиовход | Русский | Размер 4-bit | Runtime |
|---|---|---|---|---|
| Gemma 4 E4B | да, клипы ≤30 с, 16 кГц, 25 ток/с | язык не указан, замеров нет | ~5 ГБ (у вас `gemma4:e4b-mlx-bf16` 16 ГБ) | Ollama, llama-server, mlx-vlm |
| Gemma 4 E2B / 12B | да, ≤30 с (12B по независимому тесту хуже E4B) | — | — | то же |
| Qwen3-Omni-30B-A3B-Instruct | да, длинные записи; 19 языков ввода, русский официально | WER не опубликован; Qwen3-ASR (на его базе): FLEURS ru 6% | GGUF Q4_K_M 18.6 ГБ (проверено) | llama-server, mlx-vlm; **Ollama не умеет** |
| Xiaomi MiMo | MiMo-Audio-7B — только en/zh, без сервера; MiMo-V2.5 — 310B; MiMo-V2-Omni — только API | — | — | локально не вариант |
| `gemma4:31b`, 26B-A4B | **аудио нет** | | | |

Встраивание: тип `AudioContent` в чате (ссылка на файл), адаптер превращает его в
`{"type":"input_audio","input_audio":{"data":<base64 WAV без data:-префикса>,"format":"wav"}}`
(единственная форма, которую принимают Ollama, llama-server и mlx-vlm);
предобработка ffmpeg → моно 16 кГц PCM16, нарезка ≤28 с для Gemma; определение
возможностей через Ollama `/api/show` и llama-server `/props`; кнопка микрофона в
GUI (`NSMicrophoneUsageDescription` в Swift-обёртке). Для Gemma с аудио выключать
thinking (Ollama #16584). Собрать свой набор из ~50 русских клипов и сравнить с
GigaAM-v3. Требует Inference Gateway (Qwen3-Omni — через llama-server).

## 7. Веб-агент «web swarm»

Сейчас: всё последовательно, `auto` берёт первого успешного провайдера, один
`web_fetch` приносит ~15k токенов, `extract_facts` заставляет 27B заново
генерировать текст страницы аргументом.

Предложение — детерминированный asyncio-пайплайн, модели только думают:
план (главная модель) → запросы (малая модель, ru/en) → поиск параллельно по всем
ключам (Yandex Search API XML с passages, отложенный режим в 16× дешевле; Ollama
web search; arXiv/Semantic Scholar) с RRF-слиянием и дедупом → fetch-пул
(httpx/curl_cffi, robots.txt, 2 соединения на хост) → извлечение (trafilatura →
Crawl4AI для JS → pymupdf4llm для PDF) → редукция без LLM (BM25) → map малой
моделью с проверкой дословности цитат → evidence store (SQLite+FTS5) → gap-анализ
главной моделью по дайджесту ≤5k → writer с ID утверждений → `[n]`-ссылки.
Главная модель никогда не видит сырых страниц — это и экономия контекста, и
граница безопасности против prompt injection. На 36 ГБ: главная модель 1 слот,
малая (Gemma 4 E4B) 2–4 слота на отдельном llama-server (MLX-движок Ollama
сериализует запросы).

## 8. Порядок работ

| Этап | Что | Статус |
|---|---|---|
| A. Харнесс | рабочая папка, промпт, bash, история, лимиты, компакция, окно контекста | **сделано** (ветка) |
| A'. Турнир | Pac-Man / Tetris / обзор статей × 5 моделей | идёт ночью |
| B. Sessions API + GUI + VS Code/Cursor | проекты, параллельные сессии, общение сессий | в работе (агенты) |
| C. Научный поиск | `paper_search` (arXiv + S2), чтение PDF по разделам, слим web-инструментов | в работе (агент) |
| D. Inference Gateway | провайдеры, Muse Spark, llama-server/mlx, Keychain | следующий |
| E. Capability layer | Skills + AGENTS.md, search_tools, сабагенты, новый MCP-адаптер | следующий |
| F. Web swarm | движок параллельного поиска | после D |
| G. Аудио | AudioContent, Gemma E4B, Qwen3-Omni, микрофон | после D |
| P0 безопасность | CSRF/DNS rebinding на HTTP, path traversal, rg-инъекция, SAFE_COMMANDS | частично (проверка прав при вызове, bash), остальное — до веб-агента |
