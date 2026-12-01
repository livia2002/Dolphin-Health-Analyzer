import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Info,
  LifeBuoy,
  RefreshCw,
  Waves,
  X,
} from "lucide-react";
import type { ModelsStatusResponse, RegimeType, SingleModelStatus } from "../types/api";
import { formatPct } from "./ui";

interface RegimeSelectorProps {
  regime: RegimeType;
  onChange: (next: RegimeType) => void;
  modelsStatus: ModelsStatusResponse | null;
  statusLoading: boolean;
  statusError: string | null;
  onRefreshStatus: () => void;
  disabled?: boolean;
}

function ModelStatusDot({
  model,
  loading,
}: {
  model: SingleModelStatus | undefined;
  loading: boolean;
}) {
  if (loading && !model) {
    return (
      <span
        className="h-2 w-2 rounded-full bg-slate-300 animate-pulse shrink-0"
        title="Verificando estado del modelo..."
      />
    );
  }
  const isLoaded = model?.loaded === true;
  return (
    <span
      className={`h-2 w-2 rounded-full shrink-0 ${
        isLoaded ? "bg-emerald-500" : "bg-rose-500"
      }`}
      title={
        isLoaded
          ? `Modelo activo (${model.model_variant})`
          : model?.error || "Modelo no disponible"
      }
    />
  );
}

export function RegimeSelector({
  regime,
  onChange,
  modelsStatus,
  statusLoading,
  statusError,
  onRefreshStatus,
  disabled = false,
}: RegimeSelectorProps) {
  const [showTechInfo, setShowTechInfo] = useState(false);

  const captiveModel = modelsStatus?.models.captive;
  const beachedModel = modelsStatus?.models.beached;
  const capVm = captiveModel?.validation_metrics;
  const bchVm = beachedModel?.validation_metrics;

  return (
    <div className="max-w-4xl mx-auto mb-10">
      <div className="flex items-center justify-between mb-3 px-1">
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center justify-center h-6 w-6 rounded-full bg-teal-600 text-white text-xs font-bold">
            1
          </span>
          <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider">
            Paso 1 · Seleccionar Condición Clínica del Delfín
          </h3>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowTechInfo((prev) => !prev)}
            aria-expanded={showTechInfo}
            aria-label="Información técnica de protocolos y modelos"
            title="Información técnica de protocolos y modelos"
            className={`h-7 w-7 rounded-full border flex items-center justify-center transition-colors cursor-pointer ${
              showTechInfo
                ? "bg-slate-200 border-slate-300 text-slate-800"
                : "bg-slate-100 hover:bg-slate-200 border-slate-200 text-slate-500 hover:text-slate-700"
            }`}
          >
            <Info className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onRefreshStatus}
            disabled={statusLoading}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-teal-700 hover:text-teal-800 bg-white/80 hover:bg-white px-3 py-1.5 rounded-lg border border-slate-200 shadow-xs transition-all disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${statusLoading ? "animate-spin" : ""}`}
            />
            Estado ML
          </button>
        </div>
      </div>

      {/* Panel colapsable de información técnica detallada */}
      {showTechInfo ? (
        <div className="mb-4 p-5 rounded-2xl bg-white border border-slate-200 shadow-sm text-xs text-slate-600 space-y-4">
          <div className="flex items-center justify-between pb-2.5 border-b border-slate-100">
            <span className="font-bold text-slate-800 uppercase tracking-wider text-[11px]">
              Especificaciones Técnicas y Calibración de Modelos
            </span>
            <button
              type="button"
              onClick={() => setShowTechInfo(false)}
              className="text-slate-400 hover:text-slate-600 transition-colors cursor-pointer"
              title="Cerrar especificaciones"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Detalle técnico Cautividad */}
            <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-100 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-900">
                  En agua / Cautividad (captive)
                </span>
                <span className="font-mono text-[11px] text-teal-700 font-semibold">
                  Umbral: {capVm?.optimal_threshold?.toFixed(3) ?? "0.500"}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                Maniobras respiratorias de alto flujo en flotación neutra
                (40–60 L/s), corrección de línea base por mediana y Random Forest
                de referencia ({captiveModel?.n_selected_features ?? 50}/
                {captiveModel?.n_features ?? 88} variables).
              </p>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-600 pt-1 border-t border-slate-200/70">
                <span>
                  Acc. Resp:{" "}
                  <strong>{formatPct(capVm?.accuracy_breath_level)}</strong>
                </span>
                <span>
                  Acc. Delfín:{" "}
                  <strong>{formatPct(capVm?.accuracy_animal_level)}</strong>
                </span>
                {capVm?.n_training_animals ? (
                  <span>
                    Cohorte:{" "}
                    <strong>
                      {capVm.n_training_animals} train /{" "}
                      {capVm.n_test_animals ?? 0} test
                    </strong>
                  </span>
                ) : null}
              </div>
            </div>

            {/* Detalle técnico Varado */}
            <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-100 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-900">
                  Varado / En playa (beached)
                </span>
                <span className="font-mono text-[11px] text-blue-700 font-semibold">
                  Umbrales: {bchVm?.optimal_threshold?.toFixed(3) ?? "0.325"} /{" "}
                  {bchVm?.fallback_threshold?.toFixed(3) ?? "0.359"}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                Detector adaptativo bajo compresión torácica (~14–21 L/s),
                detrending móvil, control de calidad de fuga de máscara (&gt;35%),
                normalización por masa corporal ({beachedModel?.n_selected_features ?? 25}/
                {beachedModel?.n_features ?? 91} variables) e índice logístico
                Fahlman 2025.
              </p>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-600 pt-1 border-t border-slate-200/70">
                <span>
                  Corte Fahlman 2025:{" "}
                  <strong>
                    {bchVm?.fahlman_2025_threshold?.toFixed(3) ?? "0.480"}
                  </strong>
                </span>
                {bchVm?.n_training_animals ? (
                  <span>
                    Cohorte LOAO:{" "}
                    <strong>
                      {bchVm.n_training_animals} delfines (
                      {bchVm.n_training_breaths ?? 0} resp.)
                    </strong>
                  </span>
                ) : null}
                {bchVm?.balanced_accuracy != null ? (
                  <span>
                    Bal. Acc: <strong>{formatPct(bchVm.balanced_accuracy)}</strong>
                  </span>
                ) : null}
              </div>
            </div>
          </div>

          {beachedModel?.submodels?.length ? (
            <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
              <Activity className="h-3.5 w-3.5 text-teal-600" />
              <span className="font-medium text-slate-600">
                Submodelos activos en cascada (varados):
              </span>
              {beachedModel.submodels.map((sm) => (
                <span
                  key={sm}
                  className="px-2 py-0.5 bg-slate-100 border border-slate-200 rounded-md font-mono text-[11px] text-slate-700"
                >
                  {sm}
                </span>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}

      {statusError ? (
        <div className="mb-4 p-3.5 rounded-xl bg-amber-50 border border-amber-200 flex items-center justify-between gap-3 text-xs text-amber-800">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0" />
            <span>
              No se pudo conectar con{" "}
              <code className="font-mono">GET /api/models/status</code>:{" "}
              <strong>{statusError}</strong>. Verifica que FastAPI esté activo en{" "}
              <code className="font-mono">http://localhost:8000</code>.
            </span>
          </div>
        </div>
      ) : null}

      {/* Tarjetas minimalistas de selección */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Opción Cautividad */}
        <button
          type="button"
          disabled={disabled}
          onClick={() => onChange("captive")}
          className={`text-left px-5 py-4 rounded-2xl border-2 transition-all cursor-pointer bg-white ${
            regime === "captive"
              ? "border-teal-600 ring-4 ring-teal-500/10 shadow-md"
              : "border-slate-100 hover:border-teal-200 shadow-sm"
          } disabled:opacity-60 disabled:cursor-not-allowed`}
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3.5 min-w-0">
              <div
                className={`p-2.5 rounded-xl shrink-0 ${
                  regime === "captive"
                    ? "bg-teal-600 text-white"
                    : "bg-teal-50 text-teal-600"
                }`}
              >
                <Waves className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold text-slate-900 truncate">
                    En agua / Cautividad
                  </span>
                  <ModelStatusDot
                    model={captiveModel}
                    loading={statusLoading}
                  />
                </div>
                <p className="text-xs text-slate-500 truncate mt-0.5">
                  Soplos en piscina o laguna
                </p>
              </div>
            </div>

            <span
              className={`h-5 w-5 rounded-full border-2 flex items-center justify-center shrink-0 ${
                regime === "captive"
                  ? "border-teal-600 bg-teal-600"
                  : "border-slate-300 bg-white"
              }`}
            >
              {regime === "captive" ? (
                <span className="h-2 w-2 rounded-full bg-white" />
              ) : null}
            </span>
          </div>
        </button>

        {/* Opción Varado */}
        <button
          type="button"
          disabled={disabled}
          onClick={() => onChange("beached")}
          className={`text-left px-5 py-4 rounded-2xl border-2 transition-all cursor-pointer bg-white ${
            regime === "beached"
              ? "border-teal-600 ring-4 ring-teal-500/10 shadow-md"
              : "border-slate-100 hover:border-teal-200 shadow-sm"
          } disabled:opacity-60 disabled:cursor-not-allowed`}
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3.5 min-w-0">
              <div
                className={`p-2.5 rounded-xl shrink-0 ${
                  regime === "beached"
                    ? "bg-teal-600 text-white"
                    : "bg-blue-50 text-blue-600"
                }`}
              >
                <LifeBuoy className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold text-slate-900 truncate">
                    Varado / En playa
                  </span>
                  <ModelStatusDot
                    model={beachedModel}
                    loading={statusLoading}
                  />
                </div>
                <p className="text-xs text-slate-500 truncate mt-0.5">
                  Respiración espontánea en tierra
                </p>
              </div>
            </div>

            <span
              className={`h-5 w-5 rounded-full border-2 flex items-center justify-center shrink-0 ${
                regime === "beached"
                  ? "border-teal-600 bg-teal-600"
                  : "border-slate-300 bg-white"
              }`}
            >
              {regime === "beached" ? (
                <span className="h-2 w-2 rounded-full bg-white" />
              ) : null}
            </span>
          </div>
        </button>
      </div>
    </div>
  );
}
