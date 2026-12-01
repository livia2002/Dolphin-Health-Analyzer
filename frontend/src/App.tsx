import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSearch,
  FolderKanban,
  Loader2,
  ShieldCheck,
  Users,
  Waves,
} from "lucide-react";
import {
  analyzeSpirometryFile,
  downloadExcelReport,
  fetchModelsStatus,
} from "./api/client";
import { CurveExplorer } from "./components/CurveExplorer";
import { DiagnosticTabs } from "./components/DiagnosticTabs";
import { RegimeSelector } from "./components/RegimeSelector";
import { UploadBox } from "./components/UploadBox";
import { StatCard, formatPct } from "./components/ui";
import type {
  AnalyzeResponse,
  ModelsStatusResponse,
  RegimeType,
} from "./types/api";

export default function App() {
  const [regime, setRegime] = useState<RegimeType>("captive");
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(
    null
  );
  const [statusLoading, setStatusLoading] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);

  const [selectedSessionId, setSelectedSessionId] = useState<number | null>(
    null
  );
  const [selectedBreathUid, setSelectedBreathUid] = useState<string | null>(
    null
  );
  const [isExporting, setIsExporting] = useState<boolean>(false);

  const curveSectionRef = useRef<HTMLDivElement | null>(null);

  const loadModelsStatus = useCallback(async () => {
    setStatusLoading(true);
    try {
      const data = await fetchModelsStatus();
      setModelsStatus(data);
      setStatusError(null);
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : "Backend no disponible"
      );
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadModelsStatus();
  }, [loadModelsStatus]);

  const handleAnalyze = async () => {
    if (!selectedFile || isProcessing) return;
    setIsProcessing(true);
    setAnalysisError(null);
    try {
      const result = await analyzeSpirometryFile(selectedFile, regime);
      setAnalysis(result);
      const firstCurve = result.curves[0];
      const firstSession = result.session_records[0];
      setSelectedSessionId(
        firstCurve?.Espirometria_ID ?? firstSession?.Espirometria_ID ?? null
      );
      setSelectedBreathUid(
        firstCurve?.Breath_UID ?? result.breath_records[0]?.Breath_UID ?? null
      );
    } catch (err) {
      setAnalysisError(
        err instanceof Error
          ? err.message
          : "Error inesperado durante el análisis espirométrico."
      );
    } finally {
      setIsProcessing(false);
    }
  };

  const handleExportExcel = async () => {
    if (!analysis || isExporting) return;
    setIsExporting(true);
    setAnalysisError(null);
    try {
      const fallback = `dolphin_report_${analysis.regime}_${analysis.session_id.slice(
        0,
        8
      )}.xlsx`;
      await downloadExcelReport(analysis.session_id, fallback);
    } catch (err) {
      setAnalysisError(
        err instanceof Error
          ? err.message
          : "No se pudo descargar el informe Excel."
      );
    } finally {
      setIsExporting(false);
    }
  };

  const handleSelectSession = (espId: number) => {
    setSelectedSessionId(espId);
    const firstInSession = analysis?.curves.find(
      (c) => c.Espirometria_ID === espId
    );
    if (firstInSession) {
      setSelectedBreathUid(firstInSession.Breath_UID);
    }
    curveSectionRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
  };

  const handleSelectBreath = (espId: number, breathUid: string) => {
    setSelectedSessionId(espId);
    setSelectedBreathUid(breathUid);
    curveSectionRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
  };

  const kpi = analysis?.kpi_summary ?? null;
  const isCoreOnline = modelsStatus?.all_loaded === true && !statusError;
  const totalAlerts =
    (kpi?.qc_flagged_breaths ?? 0) + (kpi?.mixed_sessions_animals ?? 0);

  return (
    <main className="font-['Inter']">
      {/* Barra superior fija */}
      <nav className="fixed top-0 w-full bg-white/80 backdrop-blur-md border-b border-slate-100 z-50">
        <div className="max-w-7xl mx-auto flex justify-between items-center px-6 h-16">
          <div className="flex items-center gap-3">
            <Waves className="h-8 w-8 text-teal-600" />
            <h1 className="text-xl font-bold text-slate-900 tracking-tight">
              Dolphin Spirometry Analyzer
            </h1>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden sm:inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold bg-slate-100 text-slate-700">
              Modo activo:{" "}
              <strong className="ml-1 text-teal-700">
                {regime === "beached" ? "Varado (Playa)" : "Cautividad (Agua)"}
              </strong>
            </span>

            {isCoreOnline ? (
              <div className="flex items-center gap-2 px-3 py-1 bg-emerald-50 rounded-full">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                <span className="text-xs font-bold text-emerald-700">
                  ML Core Active
                </span>
              </div>
            ) : (
              <div className="flex items-center gap-2 px-3 py-1 bg-amber-50 rounded-full">
                <span className="h-2 w-2 rounded-full bg-amber-500" />
                <span className="text-xs font-bold text-amber-700">
                  {statusLoading ? "Checking Models..." : "Model Offline"}
                </span>
              </div>
            )}
          </div>
        </div>
      </nav>

      <div className="min-h-screen bg-gradient-to-b from-slate-50 to-cyan-50">
        <section className="max-w-6xl mx-auto pt-28 pb-24 px-6">
          {/* Encabezado clínico */}
          <h2 className="text-4xl font-extrabold text-slate-900 text-center mb-4">
            Marine Mammal Health Diagnostics
          </h2>
          <p className="text-slate-500 text-center max-w-2xl mx-auto mb-10">
            Selecciona el protocolo clínico del cetáceo (en agua o varado en
            playa) y sube los registros de espirometría para evaluar métricas de
            Fahlman, control de calidad respiratoria y diagnóstico ML.
          </p>

          {/* Paso 1: Selector de Régimen */}
          <RegimeSelector
            regime={regime}
            onChange={setRegime}
            modelsStatus={modelsStatus}
            statusLoading={statusLoading}
            statusError={statusError}
            onRefreshStatus={() => void loadModelsStatus()}
            disabled={isProcessing}
          />

          {/* Paso 2: Subida Drag-and-Drop */}
          <UploadBox
            regime={regime}
            selectedFile={selectedFile}
            onSelectFile={setSelectedFile}
            onSubmit={() => void handleAnalyze()}
            isProcessing={isProcessing}
          />

          {/* Mensaje de error de análisis/exportación */}
          {analysisError ? (
            <div className="max-w-3xl mx-auto mb-10 p-4 rounded-2xl bg-rose-50 border border-rose-200 flex items-start gap-3 text-rose-800">
              <AlertCircle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
              <div className="text-xs leading-relaxed">
                <p className="font-bold text-sm mb-0.5">
                  Error al procesar la solicitud
                </p>
                <p>{analysisError}</p>
              </div>
            </div>
          ) : null}

          {/* Encabezado de Resultados Clínicos + Botón Exportar Excel */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
            <div>
              <h3 className="text-lg font-bold text-slate-900">
                Diagnostic Results
              </h3>
              {analysis ? (
                <p className="text-xs text-slate-500 mt-0.5">
                  Archivo: <strong>{analysis.filename}</strong> · Régimen:{" "}
                  <strong className="uppercase text-teal-700">
                    {analysis.regime}
                  </strong>
                  {kpi?.sampling_rates_hz?.length
                    ? ` · Frecuencia: ${kpi.sampling_rates_hz.join(", ")} Hz`
                    : ""}
                </p>
              ) : null}
            </div>

            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => void handleExportExcel()}
                disabled={!analysis || isExporting}
                className="flex items-center gap-2 px-4 py-2 bg-slate-900 text-white rounded-lg text-sm font-semibold hover:bg-slate-800 transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
              >
                {isExporting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Download className="h-4 w-4" />
                )}
                Export Excel Report
              </button>
            </div>
          </div>

          {analysis && kpi ? (
            <div className="w-full">
              {/* Avisos clínicos globales */}
              {analysis.warnings && analysis.warnings.length > 0 ? (
                <div className="mb-6 p-4 rounded-2xl bg-amber-50 border border-amber-200 space-y-1">
                  {analysis.warnings.map((warn, idx) => (
                    <div
                      key={idx}
                      className="flex items-center gap-2 text-xs font-semibold text-amber-800"
                    >
                      <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0" />
                      <span>{warn}</span>
                    </div>
                  ))}
                </div>
              ) : null}

              {/* Tarjetas KPI Globales */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
                <StatCard
                  label="Sesiones Evaluadas"
                  value={kpi.total_sessions}
                  subtitle={`${kpi.healthy_sessions} Healthy · ${kpi.sick_sessions} Sick`}
                  icon={<FolderKanban className="h-6 w-6" />}
                  color="blue"
                />
                <StatCard
                  label="Delfines Evaluados"
                  value={kpi.total_animals}
                  subtitle={`${kpi.total_breaths} respiraciones (${kpi.healthy_breaths}H / ${kpi.sick_breaths}S)`}
                  icon={<Users className="h-6 w-6" />}
                  color="teal"
                />
                <StatCard
                  label="Sanos vs. Enfermos"
                  value={`${kpi.healthy_animals}H / ${kpi.sick_animals}S`}
                  subtitle={
                    kpi.total_animals > 0
                      ? `Tasa sanos: ${formatPct(
                          kpi.healthy_animals / kpi.total_animals,
                          1
                        )} · Prob. Sick media: ${formatPct(
                          kpi.mean_probability_sick
                        )}`
                      : "Sin animales detectados"
                  }
                  icon={<CheckCircle2 className="h-6 w-6" />}
                  color={kpi.sick_animals > 0 ? "rose" : "emerald"}
                />
                <StatCard
                  label="Alertas QC y Sesiones Mixtas"
                  value={`${kpi.qc_flagged_breaths} QC / ${kpi.mixed_sessions_animals} Mix`}
                  subtitle={`${kpi.mask_leak_breaths} posible fuga máscara (MASK_LEAK) · ${kpi.qc_ok_breaths} resp. OK`}
                  icon={
                    totalAlerts > 0 ? (
                      <AlertCircle className="h-6 w-6" />
                    ) : (
                      <ShieldCheck className="h-6 w-6" />
                    )
                  }
                  color={totalAlerts > 0 ? "amber" : "emerald"}
                />
              </div>

              {/* Pestañas Clínicas: Por Delfín, Por Sesión y Por Respiración */}
              <DiagnosticTabs
                sessions={analysis.session_records}
                animals={analysis.animal_records}
                breaths={analysis.breath_records}
                selectedSessionId={selectedSessionId}
                selectedBreathUid={selectedBreathUid}
                onSelectSession={handleSelectSession}
                onSelectBreath={handleSelectBreath}
              />

              {/* Explorador Interactivo Sincronizado de Curvas */}
              <div ref={curveSectionRef}>
                <CurveExplorer
                  curves={analysis.curves}
                  sessions={analysis.session_records}
                  breaths={analysis.breath_records}
                  selectedSessionId={selectedSessionId}
                  selectedBreathUid={selectedBreathUid}
                  onSelectSession={handleSelectSession}
                  onSelectBreath={handleSelectBreath}
                />
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center py-20 bg-white border border-dashed border-slate-200 rounded-2xl">
              <FileSearch className="h-12 w-12 text-slate-200 mb-4" />
              <p className="text-slate-400 font-medium">No data analyzed yet</p>
              <p className="text-slate-300 text-sm mt-1">
                Selecciona el régimen clínico y sube un archivo (.xlsx, .xls o
                .csv) para iniciar el diagnóstico
              </p>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
