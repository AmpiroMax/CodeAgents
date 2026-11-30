import { useEffect, useState, type ComponentType } from "react";
import { Modal } from "./Modal";

/** Load on first open. Closing a loading panel must never reopen it on resolution. */
function deferredPanel<P extends object>(load: () => Promise<ComponentType<P>>, close?: (props: P) => () => void) {
  let cached: ComponentType<P> | undefined;
  return function DeferredPanel(props: P) {
    const [View, setView] = useState(() => cached);
    const [failed, setFailed] = useState(false);
    useEffect(() => {
      if (View) return;
      let mounted = true;
      load().then((component) => {
        cached = component;
        if (mounted) setView(() => component);
      }, () => { if (mounted) setFailed(true); });
      return () => { mounted = false; };
    }, [View]);
    if (View) return <View {...props} />;
    const status = <p role={failed ? "alert" : "status"}>{failed
      ? "Не удалось загрузить панель. Сохраните черновик и обновите окно CodeAgents."
      : "Загрузка панели…"}</p>;
    if (!close) return status;
    const onClose = close(props);
    return <Modal onClose={onClose}>{status}<button onClick={onClose} type="button">Закрыть</button></Modal>;
  };
}

function deferredDialog<P extends { onClose: () => void }>(load: () => Promise<ComponentType<P>>) {
  return deferredPanel(load, props => props.onClose);
}

export const BackgroundTasks = deferredDialog(() => import("./BackgroundTasks").then(m => m.BackgroundTasks));
export const MetricsPanel = deferredDialog(() => import("./MetricsPanel").then(m => m.MetricsPanel));
export const ModelsDialog = deferredDialog(() => import("./ModelsDialog").then(m => m.ModelsDialog));
export const NewsFeed = deferredDialog(() => import("./NewsFeed").then(m => m.NewsFeed));
export const ProvidersDialog = deferredDialog(() => import("./ProvidersDialog").then(m => m.ProvidersDialog));
export const ObservationWidget = deferredPanel(() => import("./ObservationWidget").then(m => m.ObservationWidget));
