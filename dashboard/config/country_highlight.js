// Translate Plotly clicks into a country selection shared across dashboard tabs.
export default function ({ setTriggerValue }) {
  const selector = '[class*="st-key-country-chart-"] .js-plotly-plot';
  let gesture;
  let timer;

  // Detach listeners between gestures and cancel pending click reports.
  function reset() {
    clearTimeout(timer);
    if (gesture) {
      gesture.plot.removeListener("plotly_click", gesture.onPoint);
      gesture = undefined;
    }
  }

  // Handle only dashboard charts and leave legend and toolbar interactions to Plotly.
  function pointerDown(event) {
    reset();
    if (event.button !== 0 || event.target.closest(".modebar, .legend")) return;
    const plot = event.target.closest(selector);
    if (!plot?.on) return;

    gesture = {
      plot,
      x: event.clientX,
      y: event.clientY,
      onPoint(event) {
        gesture.hitPoint = true;
        for (const point of event.points ?? []) {
          // Country lines carry a trace-level name because their point IDs are unique per semester.
          const country = point.data?.meta?.country ?? point.data?.ids?.[point.pointNumber ?? point.pointIndex];
          if (country) {
            gesture.country = country;
            break;
          }
        }
      },
    };
    plot.on("plotly_click", gesture.onPoint);
  }

  // Treat pointer movement as a drag so panning preserves the selected country.
  function pointerUp(event) {
    if (!gesture) return;
    if (Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) > 5) {
      reset();
      return;
    }
    const target = event.target;
    const blankPlotArea = target.closest(".draglayer, .geolayer, .bg") &&
      !target.closest(".modebar, .legend, .annotation");
    // Allow Plotly to emit a point click before deciding whether the plot was clicked on blank space.
    timer = setTimeout(() => {
      const { country, hitPoint } = gesture;
      reset();
      if (country || (!hitPoint && blankPlotArea)) {
        setTriggerValue("pick", { country: country ?? null });
      }
    }, 350);
  }

  document.addEventListener("pointerdown", pointerDown, true);
  document.addEventListener("pointerup", pointerUp, true);
  document.addEventListener("pointercancel", reset, true);
  // Remove document listeners when Streamlit disposes of the component.
  return () => {
    reset();
    document.removeEventListener("pointerdown", pointerDown, true);
    document.removeEventListener("pointerup", pointerUp, true);
    document.removeEventListener("pointercancel", reset, true);
  };
}
