import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import {
  AUTO_MODEL,
  LISTENS_TOOLTIP,
  cloudTooltip,
  findPickerModel,
  flattenGroups,
  isAutoModel,
  type ModelGroup,
  type PickerModel,
} from "../lib/models";
import { IconChevronDown, IconMic } from "./Icons";

type Option = { id: string; model: PickerModel | null; label: string };

function CloudBadge({ host }: { host: string }) {
  return (
    <span className="cloud-badge" title={cloudTooltip(host)}>
      cloud
    </span>
  );
}

function ListensGlyph() {
  return (
    <span aria-label="can listen" className="listens-glyph" role="img" title={LISTENS_TOOLTIP}>
      <IconMic size={11} />
    </span>
  );
}

/**
 * Model picker grouped by provider (``GET /models`` + ``GET /providers``).
 * Cloud models carry a "cloud" badge (data leaves the machine); models that
 * can listen to audio carry a mic glyph. The selected id is what
 * ``POST /chats/{id}/messages`` gets as ``model``; "Авто" (``"auto"``, also
 * shown for ``""``) lets the server's router pick per message.
 */
export function ModelPicker({
  value,
  groups,
  onChange,
  openRequest = 0,
}: {
  value: string;
  groups: ModelGroup[];
  onChange: (model: string) => void;
  /** Bump to open the menu from elsewhere (the stop banner's «Сменить модель»). */
  openRequest?: number;
}) {
  const [open, setOpen] = useState(false);
  const seenRequest = useRef(openRequest);
  useEffect(() => {
    if (openRequest === seenRequest.current) return;
    seenRequest.current = openRequest;
    setOpen(true);
  }, [openRequest]);
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const auto = isAutoModel(value);
  const current = auto ? null : findPickerModel(groups, value);
  const hostOf = useMemo(() => new Map(groups.map((g) => [g.provider, g.host])), [groups]);

  // Flat option list in display order: Авто, an unknown current value,
  // then every group's models.
  const options = useMemo<Option[]>(() => {
    const list: Option[] = [{ id: AUTO_MODEL, model: null, label: "Авто" }];
    if (!auto && !current) list.push({ id: value, model: null, label: value });
    for (const m of flattenGroups(groups)) list.push({ id: m.id, model: m, label: m.label });
    return list;
  }, [auto, current, groups, value]);
  const selectedId = auto ? AUTO_MODEL : (current?.id ?? value);
  const selectedIndexRef = useRef(0);
  selectedIndexRef.current = Math.max(
    0,
    options.findIndex((o) => o.id === selectedId),
  );

  useEffect(() => {
    if (!open) return;
    setActive(selectedIndexRef.current);
    menuRef.current?.focus();
    const onDown = (event: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false);
    };
    const close = () => setOpen(false);
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("blur", close);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("blur", close);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    menuRef.current
      ?.querySelector<HTMLElement>(`[data-option-index="${active}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [active, open]);

  const choose = (id: string) => {
    setOpen(false);
    if (id !== selectedId) onChange(id);
  };

  const onMenuKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const last = options.length - 1;
    if (event.key === "Escape" || event.key === "Tab") {
      event.preventDefault();
      setOpen(false);
      rootRef.current?.querySelector<HTMLButtonElement>(".model-picker-button")?.focus();
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive((i) => Math.min(last, i + 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive((i) => Math.max(0, i - 1));
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      setActive(event.key === "Home" ? 0 : last);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const option = options[active];
      if (option) choose(option.id);
    }
  };

  const cloudHost = current?.locality === "cloud" ? (hostOf.get(current.provider) ?? "") : null;
  const buttonTitle = [
    `Model for the next message: ${current ? `${current.label} (${current.provider})` : auto ? "Авто (the router picks per message; the chat shows its choice)" : value}`,
    cloudHost !== null ? cloudTooltip(cloudHost) : null,
    current?.canListen ? LISTENS_TOOLTIP : null,
  ]
    .filter(Boolean)
    .join("\n");

  let index = 0;
  const optionButton = (option: Option, extra: { detail?: string; host?: string }) => {
    const i = index++;
    const m = option.model;
    const selected = option.id === selectedId;
    return (
      <button
        aria-selected={selected}
        className={`model-option${i === active ? " active" : ""}${selected ? " selected" : ""}`}
        data-option-index={i}
        key={`opt-${option.id}`}
        onClick={() => choose(option.id)}
        onMouseEnter={() => setActive(i)}
        role="option"
        title={m ? `${m.runtimeName} · ${m.provider}` : undefined}
        type="button"
      >
        <span className="model-option-label">{option.label}</span>
        {extra.detail ? <span className="model-option-detail">{extra.detail}</span> : null}
        <span className="model-option-badges">
          {m?.canListen ? <ListensGlyph /> : null}
          {m?.locality === "cloud" ? <CloudBadge host={extra.host ?? ""} /> : null}
        </span>
      </button>
    );
  };

  return (
    <div className="model-picker" ref={rootRef}>
      <button
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label="Model"
        className="model-picker-button"
        onClick={() => setOpen((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" && !open) {
            e.preventDefault();
            setOpen(true);
          }
        }}
        title={buttonTitle}
        type="button"
      >
        <span className="model-picker-label">{current?.label ?? (auto ? "Авто" : value)}</span>
        {current?.canListen ? <ListensGlyph /> : null}
        {cloudHost !== null ? <CloudBadge host={cloudHost} /> : null}
        <IconChevronDown size={12} />
      </button>
      {open ? (
        <div
          aria-label="Models by provider"
          className="model-picker-menu"
          onKeyDown={onMenuKey}
          ref={menuRef}
          role="listbox"
          tabIndex={-1}
        >
          {optionButton(options[0]!, { detail: "picks a model per message" })}
          {!auto && !current ? optionButton(options[1]!, { detail: "not in the catalog" }) : null}
          {groups.map((g) => (
            <div aria-label={`${g.provider} (${g.locality})`} className="model-group" key={g.provider} role="group">
              <div className="model-group-header" title={g.kind ? `${g.kind} · ${g.host}` : g.host}>
                <span className="model-group-name">{g.provider}</span>
                {g.host ? <span className="model-group-host">{g.host}</span> : null}
                <span className={`locality-tag ${g.locality}`}>{g.locality}</span>
              </div>
              {g.models.map((m) =>
                optionButton({ id: m.id, model: m, label: m.label }, { detail: m.detail, host: g.host }),
              )}
            </div>
          ))}
          {groups.length === 0 ? <div className="model-picker-empty">Loading models…</div> : null}
        </div>
      ) : null}
    </div>
  );
}
