import { useMemo, useState } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Gauge,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  BreathCurvesRecord,
  BreathRecord,
  SessionRecord,
} from "../types/api";
import { QualityBadge, StatusBadge, formatNum } from "./ui";

interface CurveExplorerProps {
  curves: BreathCurvesRecord[];
  sessions: SessionRecord[];
  breaths: BreathRecord[];
  selectedSessionId: number | null;
  selectedBreathUid: string | null;
  onSelectSession: (espId: number) => void;
  onSelectBreath: (espId: number, breathUid: string) => void;
}

export function CurveExplorer({
  curves,
  sessions,
  breaths,
  selectedSessionId,
  selectedBreathUid,
  onSelectSession,
  onSelectBreath,
}: CurveExplorerProps) {
  const [hoveredPointIdx, setHoveredPointIdx] = useState<number | null>(null);

  const activeSessionId =
    selectedSessionId ??
    curves[0]?.Espirometria_ID ??
    sessions[0]?.Espirometria_ID ??
    null;

  const sessionCurves = useMemo(
    () =>
      activeSessionId != null
        ? curves.filter((c) => c.Espirometria_ID === activeSessionId)
        : curves,
    [curves, activeSessionId]
  );

  const activeCurve = useMemo(() => {
    if (sessionCurves.length === 0) return curves[0] ?? null;
    if (selectedBreathUid) {
      const exact = sessionCurves.find((c) => c.Breath_UID === selectedBreathUid);
      if (exact) return exact;
    }
    return sessionCurves[0];
  }, [curves, sessionCurves, selectedBreathUid]);

  const activeBreathMeta = useMemo(() => {
    if (!activeCurve) return null;
    return (
      breaths.find(
        (b) =>
          b.Espirometria_ID === activeCurve.Espirometria_ID &&
          b.Respiracion_ID === activeCurve.Respiracion_ID
      ) ?? null
    );
  }, [activeCurve, breaths]);

  const timeSeriesData = useMemo(() => {
    if (!activeCurve) return [];
    const n = Math.min(
      activeCurve.flow_time.t_s.length,
      activeCurve.flow_time.flow_ls.length,
      activeCurve.volume_time.volume_l.length
    );
    const pts = [];
    for (let i = 0; i < n; i += 1) {
      pts.push({
        idx: i,
        t_s: activeCurve.flow_time.t_s[i],
        flow_ls: activeCurve.flow_time.flow_ls[i],
        volume_l: activeCurve.volume_time.volume_l[i],
      });
    }
    return pts;
  }, [activeCurve]);

  const loopData = useMemo(() => {
    if (!activeCurve) return [];
    const n = Math.min(
      activeCurve.flow_volume_loop.volume_l.length,
      activeCurve.flow_volume_loop.flow_ls.length,
      activeCurve.flow_time.t_s.length
    );
    const pts = [];
    for (let i = 0; i < n; i += 1) {
      pts.push({
        idx: i,
        volume_l: activeCurve.flow_volume_loop.volume_l[i],
        flow_ls: activeCurve.flow_volume_loop.flow_ls[i],
        t_s: activeCurve.flow_time.t_s[i],
      });
    }
    return pts;
  }, [activeCurve]);

  if (curves.length === 0 || !activeCurve) {
    return (
      <div className="bg-white p-8 rounded-2xl border border-slate-100 shadow-sm mb-12 text-center">
        <p className="text-sm font-medium text-slate-400">
          El archivo analizado contiene características pre-extraídas sin señal temporal
          cruda (<code className="font-mono">Time / flow</code>), por lo que no hay curvas para mostrar.
        </p>
      </div>
    );
  }

  const currentIdxInSession = sessionCurves.findIndex(
    (c) => c.Breath_UID === activeCurve.Breath_UID
  );
  const canPrev = currentIdxInSession > 0;
  const canNext =
    currentIdxInSession >= 0 && currentIdxInSession < sessionCurves.length - 1;

  const lm = activeCurve.landmarks;
  const hoveredPoint =
    hoveredPointIdx !== null &&
    hoveredPointIdx >= 0 &&
    hoveredPointIdx < timeSeriesData.length
      ? timeSeriesData[hoveredPointIdx]
      : null;

  const startLoopPt = loopData[0] ?? null;

  return (
    <div className="bg-white p-6 md:p-8 rounded-2xl border border-slate-100 shadow-sm mb-14">
      {/* Encabezado y controles de selección */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div>
          <div className="flex items-center gap-2.5">
            <Activity className="h-5 w-5 text-teal-600" />
            <h3 className="text-lg font-bold text-slate-900">
              Explorador Interactivo Sincronizado de Curvas Respiratorias
            </h3>
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Señal pre-diezmada LTTB + preservación exacta de picos (
            <strong>{activeCurve.n_points}</strong> de{" "}
            <strong>{activeCurve.raw_n_points}</strong> muestras
            {activeCurve.sampling_rate_hz
              ? ` · ${activeCurve.sampling_rate_hz} Hz`
              : ""}
            ). Pasa el cursor sobre cualquier gráfica para sincronizar tiempo, flujo y volumen.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Selector Sesión */}
          <select
            value={activeCurve.Espirometria_ID}
            onChange={(e) => onSelectSession(Number(e.target.value))}
            className="px-3 py-2 bg-slate-50 border border-slate-200 rounded-xl text-xs font-semibold text-slate-800 focus:outline-none focus:border-teal-500 cursor-pointer"
          >
            {sessions.map((s) => (
              <option key={s.Espirometria_ID} value={s.Espirometria_ID}>
                Sesión #{s.Espirometria_ID} · {s.Animal} ({s.File})
              </option>
            ))}
          </select>

          {/* Selector Respiración + Prev/Next */}
          <div className="inline-flex items-center gap-1">
            <button
              type="button"
              disabled={!canPrev}
              onClick={() => {
                if (canPrev) {
                  const prev = sessionCurves[currentIdxInSession - 1];
                  onSelectBreath(prev.Espirometria_ID, prev.Breath_UID);
                }
              }}
              className="p-2 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
              title="Respiración anterior"
            >
              <ChevronLeft className="h-4 w-4 text-slate-700" />
            </button>

            <select
              value={activeCurve.Breath_UID}
              onChange={(e) =>
                onSelectBreath(activeCurve.Espirometria_ID, e.target.value)
              }
              className="px-3 py-2 bg-teal-50 border border-teal-200 rounded-xl text-xs font-bold text-teal-900 focus:outline-none focus:border-teal-600 cursor-pointer"
            >
              {sessionCurves.map((c) => (
                <option key={c.Breath_UID} value={c.Breath_UID}>
                  Resp. {c.Breath_UID} ({c.Predicted_Health ?? "—"} ·{" "}
                  {c.quality_flag ?? "OK"})
                </option>
              ))}
            </select>

            <button
              type="button"
              disabled={!canNext}
              onClick={() => {
                if (canNext) {
                  const next = sessionCurves[currentIdxInSession + 1];
                  onSelectBreath(next.Espirometria_ID, next.Breath_UID);
                }
              }}
              className="p-2 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
              title="Siguiente respiración"
            >
              <ChevronRight className="h-4 w-4 text-slate-700" />
            </button>
          </div>
        </div>
      </div>

      {/* Cinta de hitos fisiológicos de la respiración activa */}
      <div className="flex flex-wrap items-center justify-between gap-3 py-4 mb-4 border-b border-slate-50 text-xs">
        <div className="flex flex-wrap items-center gap-2.5">
          {activeCurve.Predicted_Health ? (
            <StatusBadge status={activeCurve.Predicted_Health} />
          ) : null}
          <QualityBadge flag={activeCurve.quality_flag} />
          <span className="px-2.5 py-1 rounded-lg bg-rose-50 text-rose-700 font-semibold">
            Pico Espiratorio (PEF): {formatNum(lm.pef_flow_ls, 2)} L/s @{" "}
            {formatNum(lm.pef_time_s, 3)} s
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-emerald-50 text-emerald-700 font-semibold">
            Pico Inspiratorio (PIF): +{formatNum(lm.pif_flow_ls, 2)} L/s @{" "}
            {formatNum(lm.pif_time_s, 3)} s
          </span>
          {lm.phase_switch_time_s != null ? (
            <span className="px-2.5 py-1 rounded-lg bg-indigo-50 text-indigo-700 font-semibold">
              Cambio Esp→Insp: {formatNum(lm.phase_switch_time_s, 3)} s
            </span>
          ) : null}
          <span className="px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 font-medium">
            Duración: {formatNum(lm.duration_s, 3)} s
          </span>
        </div>

        {hoveredPoint ? (
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-lg bg-slate-900 text-white font-mono text-[11px]">
            <Gauge className="h-3.5 w-3.5 text-teal-400" />
            <span>t={hoveredPoint.t_s.toFixed(3)}s</span>
            <span>·</span>
            <span>F={hoveredPoint.flow_ls.toFixed(2)} L/s</span>
            <span>·</span>
            <span>V={hoveredPoint.volume_l.toFixed(2)} L</span>
          </div>
        ) : activeBreathMeta?.clinical_warning ? (
          <span className="text-amber-700 font-semibold">
            ⚠ {activeBreathMeta.clinical_warning}
          </span>
        ) : null}
      </div>

      {/* Layout clínico: Izquierda (Flujo-Tiempo + Volumen-Tiempo apiladas y sincronizadas) | Derecha (Bucle Flujo-Volumen) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 space-y-6">
          {/* 1. Flujo vs. Tiempo */}
          <div className="p-4 rounded-xl border border-slate-100 bg-slate-50/40">
            <div className="flex items-center justify-between mb-2">
              <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">
                Flujo vs. Tiempo (L/s)
              </h4>
              <span className="text-[11px] text-slate-400">
                Espiración (−) · Inspiración (+)
              </span>
            </div>
            <div className="h-[235px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={timeSeriesData}
                  syncId="spirometry-time"
                  onMouseMove={(state) => {
                    if (
                      state &&
                      typeof state.activeTooltipIndex === "number"
                    ) {
                      setHoveredPointIdx(state.activeTooltipIndex);
                    }
                  }}
                  onMouseLeave={() => setHoveredPointIdx(null)}
                  margin={{ top: 10, right: 18, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="t_s"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    tickFormatter={(v: number) => `${v.toFixed(2)}s`}
                    tick={{ fontSize: 11, fill: "#64748b" }}
                  />
                  <YAxis
                    tick={{ fontSize: 11, fill: "#64748b" }}
                    unit=" L/s"
                    width={64}
                  />
                  <Tooltip
                    labelFormatter={(t: number) => `Tiempo: ${Number(t).toFixed(3)} s`}
                    formatter={(val: number) => [`${Number(val).toFixed(2)} L/s`, "Flujo"]}
                  />
                  <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 4" />
                  {lm.phase_switch_time_s != null ? (
                    <ReferenceLine
                      x={lm.phase_switch_time_s}
                      stroke="#6366f1"
                      strokeDasharray="3 3"
                      label={{
                        value: "Esp→Insp",
                        position: "insideTopRight",
                        fill: "#4f46e5",
                        fontSize: 10,
                      }}
                    />
                  ) : null}
                  <Line
                    type="monotone"
                    dataKey="flow_ls"
                    stroke="#0d9488"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <ReferenceDot
                    x={lm.pef_time_s}
                    y={lm.pef_flow_ls}
                    r={5}
                    fill="#f43f5e"
                    stroke="#ffffff"
                    strokeWidth={1.5}
                    label={{
                      value: "PEF",
                      position: "bottom",
                      fill: "#e11d48",
                      fontSize: 10,
                      fontWeight: 700,
                    }}
                  />
                  <ReferenceDot
                    x={lm.pif_time_s}
                    y={lm.pif_flow_ls}
                    r={5}
                    fill="#10b981"
                    stroke="#ffffff"
                    strokeWidth={1.5}
                    label={{
                      value: "PIF",
                      position: "top",
                      fill: "#059669",
                      fontSize: 10,
                      fontWeight: 700,
                    }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 2. Volumen vs. Tiempo */}
          <div className="p-4 rounded-xl border border-slate-100 bg-slate-50/40">
            <div className="flex items-center justify-between mb-2">
              <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">
                Volumen vs. Tiempo (L)
              </h4>
              <span className="text-[11px] text-slate-400">
                Volumen integrado referenciado a 0 L al inicio del ciclo
              </span>
            </div>
            <div className="h-[225px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={timeSeriesData}
                  syncId="spirometry-time"
                  onMouseMove={(state) => {
                    if (
                      state &&
                      typeof state.activeTooltipIndex === "number"
                    ) {
                      setHoveredPointIdx(state.activeTooltipIndex);
                    }
                  }}
                  onMouseLeave={() => setHoveredPointIdx(null)}
                  margin={{ top: 10, right: 18, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="t_s"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    tickFormatter={(v: number) => `${v.toFixed(2)}s`}
                    tick={{ fontSize: 11, fill: "#64748b" }}
                  />
                  <YAxis
                    tick={{ fontSize: 11, fill: "#64748b" }}
                    unit=" L"
                    width={64}
                  />
                  <Tooltip
                    labelFormatter={(t: number) => `Tiempo: ${Number(t).toFixed(3)} s`}
                    formatter={(val: number) => [`${Number(val).toFixed(3)} L`, "Volumen"]}
                  />
                  <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 4" />
                  {lm.phase_switch_time_s != null ? (
                    <ReferenceLine
                      x={lm.phase_switch_time_s}
                      stroke="#6366f1"
                      strokeDasharray="3 3"
                    />
                  ) : null}
                  <Line
                    type="monotone"
                    dataKey="volume_l"
                    stroke="#2563eb"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  {lm.phase_switch_time_s != null &&
                  lm.phase_switch_volume_l != null ? (
                    <ReferenceDot
                      x={lm.phase_switch_time_s}
                      y={lm.phase_switch_volume_l}
                      r={4.5}
                      fill="#6366f1"
                      stroke="#ffffff"
                      strokeWidth={1.5}
                    />
                  ) : null}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* 3. Bucle Flujo-Volumen */}
        <div className="xl:col-span-5 p-4 rounded-xl border border-slate-100 bg-slate-50/40 flex flex-col">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">
              Bucle Flujo-Volumen (L/s vs. L)
            </h4>
            <span className="text-[11px] text-slate-400">
              Picos reales preservados
            </span>
          </div>

          <div className="flex-1 min-h-[460px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 16, right: 20, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="volume_l"
                  type="number"
                  name="Volumen"
                  domain={["auto", "auto"]}
                  tickFormatter={(v: number) => `${v.toFixed(1)} L`}
                  tick={{ fontSize: 11, fill: "#64748b" }}
                />
                <YAxis
                  dataKey="flow_ls"
                  type="number"
                  name="Flujo"
                  domain={["auto", "auto"]}
                  unit=" L/s"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  width={64}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const pt = payload[0].payload as {
                      t_s: number;
                      volume_l: number;
                      flow_ls: number;
                      idx: number;
                    };
                    return (
                      <div className="bg-white/95 border border-slate-200 shadow-md rounded-lg px-3 py-2 text-xs">
                        <div className="font-bold text-slate-800 mb-1">
                          t = {pt.t_s.toFixed(3)} s
                        </div>
                        <div className="text-teal-700">
                          Flujo: <strong>{pt.flow_ls.toFixed(2)} L/s</strong>
                        </div>
                        <div className="text-blue-700">
                          Volumen: <strong>{pt.volume_l.toFixed(3)} L</strong>
                        </div>
                      </div>
                    );
                  }}
                />
                <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 4" />
                <ReferenceLine x={0} stroke="#cbd5e1" strokeDasharray="4 4" />
                <Scatter
                  name="Bucle Flujo-Volumen"
                  data={loopData}
                  fill="#0d9488"
                  line={{ stroke: "#0d9488", strokeWidth: 2 }}
                  shape={() => <g />}
                  isAnimationActive={false}
                />

                {startLoopPt ? (
                  <ReferenceDot
                    x={startLoopPt.volume_l}
                    y={startLoopPt.flow_ls}
                    r={4.5}
                    fill="#0f172a"
                    stroke="#ffffff"
                    strokeWidth={1.5}
                    label={{
                      value: "Inicio",
                      position: "right",
                      fill: "#0f172a",
                      fontSize: 10,
                    }}
                  />
                ) : null}

                <ReferenceDot
                  x={lm.pef_volume_l}
                  y={lm.pef_flow_ls}
                  r={5.5}
                  fill="#f43f5e"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                  label={{
                    value: "PEF",
                    position: "bottom",
                    fill: "#e11d48",
                    fontSize: 10,
                    fontWeight: 700,
                  }}
                />

                <ReferenceDot
                  x={lm.pif_volume_l}
                  y={lm.pif_flow_ls}
                  r={5.5}
                  fill="#10b981"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                  label={{
                    value: "PIF",
                    position: "top",
                    fill: "#059669",
                    fontSize: 10,
                    fontWeight: 700,
                  }}
                />

                {lm.phase_switch_volume_l != null &&
                lm.phase_switch_flow_ls != null ? (
                  <ReferenceDot
                    x={lm.phase_switch_volume_l}
                    y={lm.phase_switch_flow_ls}
                    r={5}
                    fill="#6366f1"
                    stroke="#ffffff"
                    strokeWidth={1.5}
                    label={{
                      value: "Cambio",
                      position: "left",
                      fill: "#4f46e5",
                      fontSize: 10,
                      fontWeight: 600,
                    }}
                  />
                ) : null}

                {/* Punto sincronizado en vivo cuando el usuario recorre Flujo-Tiempo o Volumen-Tiempo */}
                {hoveredPoint ? (
                  <ReferenceDot
                    x={hoveredPoint.volume_l}
                    y={hoveredPoint.flow_ls}
                    r={6.5}
                    fill="#f59e0b"
                    stroke="#0f172a"
                    strokeWidth={2}
                  />
                ) : null}
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          {/* Leyenda compacta del bucle */}
          <div className="flex flex-wrap justify-center gap-4 pt-2 border-t border-slate-100 text-[11px] text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-full bg-slate-900" /> Inicio (0s)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-full bg-rose-500" /> PEF
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-full bg-indigo-500" /> Cambio Esp→Insp
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-full bg-emerald-500" /> PIF
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
