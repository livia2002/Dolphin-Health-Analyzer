import { useMemo, useState } from "react";
import { AlertTriangle, Eye, Search } from "lucide-react";
import type {
  AnimalRecord,
  BreathRecord,
  SessionRecord,
} from "../types/api";
import { QualityBadge, StatusBadge, formatNum, formatPct } from "./ui";

export type DiagnosticTabKey = "animals" | "sessions" | "breaths";
type QuickFilter = "all" | "Healthy" | "Sick" | "alerts";

interface DiagnosticTabsProps {
  sessions: SessionRecord[];
  animals: AnimalRecord[];
  breaths: BreathRecord[];
  selectedSessionId: number | null;
  selectedBreathUid: string | null;
  onSelectSession: (espId: number) => void;
  onSelectBreath: (espId: number, breathUid: string) => void;
}

function shortSubmodelInfo(submodel: string): {
  label: string;
  cls: string;
} {
  if (submodel === "primary_mass_normalized") {
    return {
      label: "Masa Corp.",
      cls: "bg-teal-50 text-teal-700 border-teal-200",
    };
  }
  if (submodel === "fallback_base_88") {
    return {
      label: "Base 88",
      cls: "bg-slate-100 text-slate-700 border-slate-200",
    };
  }
  if (submodel === "rf_captive_breath") {
    return {
      label: "RF Agua",
      cls: "bg-cyan-50 text-cyan-700 border-cyan-200",
    };
  }
  return {
    label: submodel,
    cls: "bg-slate-100 text-slate-700 border-slate-200",
  };
}

function SubmodelBadge({
  submodel,
  threshold,
}: {
  submodel: string;
  threshold: number;
}) {
  const { label, cls } = shortSubmodelInfo(submodel);
  return (
    <span
      title={`${submodel} · umbral ${threshold.toFixed(3)}`}
      className={`inline-flex items-center px-2 py-0.5 rounded-md border text-[11px] font-semibold whitespace-nowrap ${cls}`}
    >
      {label}
    </span>
  );
}

function animalRiskRank(a: AnimalRecord): number {
  if (a.Predicted_Health === "Sick") return a.Mixed_Sessions ? 3 : 2;
  if (a.Mixed_Sessions) return 1;
  return 0;
}

function sessionRiskRank(s: SessionRecord): number {
  if (s.Predicted_Health === "Sick") return 2;
  if (s.Flagged_QC_Breaths > 0 || s.Tie_Broken) return 1;
  return 0;
}

function breathRiskRank(b: BreathRecord): number {
  if (b.Predicted_Health === "Sick") return 2;
  if ((b.quality_flag || "OK") !== "OK") return 1;
  return 0;
}

export function DiagnosticTabs({
  sessions,
  animals,
  breaths,
  selectedSessionId,
  selectedBreathUid,
  onSelectSession,
  onSelectBreath,
}: DiagnosticTabsProps) {
  const [activeTab, setActiveTab] = useState<DiagnosticTabKey>("animals");
  const [query, setQuery] = useState("");
  const [quickFilter, setQuickFilter] = useState<QuickFilter>("all");

  const normQuery = query.trim().toLowerCase();

  const filteredAnimals = useMemo(() => {
    return animals
      .filter((a) => {
        if (quickFilter === "Healthy" && a.Predicted_Health !== "Healthy")
          return false;
        if (quickFilter === "Sick" && a.Predicted_Health !== "Sick")
          return false;
        if (
          quickFilter === "alerts" &&
          !a.Mixed_Sessions &&
          a.Flagged_QC_Breaths === 0
        )
          return false;
        if (!normQuery) return true;
        const shortModel = shortSubmodelInfo(a.submodel).label.toLowerCase();
        return (
          a.Animal.toLowerCase().includes(normQuery) ||
          a.Sex.toLowerCase().includes(normQuery) ||
          a.submodel.toLowerCase().includes(normQuery) ||
          shortModel.includes(normQuery)
        );
      })
      .sort((a, b) => {
        const rankDiff = animalRiskRank(b) - animalRiskRank(a);
        if (rankDiff !== 0) return rankDiff;
        return b.Mean_Probability_Sick - a.Mean_Probability_Sick;
      });
  }, [animals, quickFilter, normQuery]);

  const filteredSessions = useMemo(() => {
    return sessions
      .filter((s) => {
        if (quickFilter === "Healthy" && s.Predicted_Health !== "Healthy")
          return false;
        if (quickFilter === "Sick" && s.Predicted_Health !== "Sick")
          return false;
        if (
          quickFilter === "alerts" &&
          s.Flagged_QC_Breaths === 0 &&
          !s.Tie_Broken
        )
          return false;
        if (!normQuery) return true;
        const shortModel = shortSubmodelInfo(s.submodel).label.toLowerCase();
        return (
          s.Animal.toLowerCase().includes(normQuery) ||
          s.File.toLowerCase().includes(normQuery) ||
          String(s.Espirometria_ID).includes(normQuery) ||
          s.submodel.toLowerCase().includes(normQuery) ||
          shortModel.includes(normQuery)
        );
      })
      .sort((a, b) => {
        const rankDiff = sessionRiskRank(b) - sessionRiskRank(a);
        if (rankDiff !== 0) return rankDiff;
        return b.Mean_Probability_Sick - a.Mean_Probability_Sick;
      });
  }, [sessions, quickFilter, normQuery]);

  const filteredBreaths = useMemo(() => {
    return breaths
      .filter((b) => {
        if (quickFilter === "Healthy" && b.Predicted_Health !== "Healthy")
          return false;
        if (quickFilter === "Sick" && b.Predicted_Health !== "Sick")
          return false;
        if (
          quickFilter === "alerts" &&
          (b.quality_flag || "OK") === "OK" &&
          !b.clinical_warning
        )
          return false;
        if (!normQuery) return true;
        const shortModel = shortSubmodelInfo(b.submodel).label.toLowerCase();
        return (
          b.Breath_UID.toLowerCase().includes(normQuery) ||
          b.Animal.toLowerCase().includes(normQuery) ||
          b.File.toLowerCase().includes(normQuery) ||
          b.submodel.toLowerCase().includes(normQuery) ||
          shortModel.includes(normQuery) ||
          (b.quality_flag || "").toLowerCase().includes(normQuery) ||
          (b.clinical_warning || "").toLowerCase().includes(normQuery)
        );
      })
      .sort((a, b) => {
        const rankDiff = breathRiskRank(b) - breathRiskRank(a);
        if (rankDiff !== 0) return rankDiff;
        return b.Probability_Sick - a.Probability_Sick;
      });
  }, [breaths, quickFilter, normQuery]);

  const tabs: Array<{ id: DiagnosticTabKey; label: string; count: number }> = [
    { id: "animals", label: "Por Delfín", count: animals.length },
    { id: "sessions", label: "Por Sesión", count: sessions.length },
    { id: "breaths", label: "Por Respiración", count: breaths.length },
  ];

  const findFirstSessionForAnimal = (animalName: string): number | null => {
    const match = sessions.find((s) => s.Animal === animalName);
    return match ? match.Espirometria_ID : null;
  };

  return (
    <div className="mb-10">
      {/* Pestañas + Buscador + Filtros */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-5">
        <div className="inline-flex p-1.5 bg-slate-100 rounded-xl w-fit">
          {tabs.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-4 py-2 rounded-lg text-xs font-bold transition-all flex items-center gap-2 cursor-pointer ${
                  active
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-500 hover:text-slate-800"
                }`}
              >
                <span>{tab.label}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] ${
                    active
                      ? "bg-teal-50 text-teal-700"
                      : "bg-slate-200/70 text-slate-600"
                  }`}
                >
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative">
            <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Buscar delfín, archivo, ID..."
              className="pl-9 pr-3 py-2 bg-white border border-slate-200 rounded-xl text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:border-teal-500 w-56 shadow-2xs"
            />
          </div>

          <div className="inline-flex items-center gap-1 bg-white p-1 rounded-xl border border-slate-200">
            {(
              [
                ["all", "Todos"],
                ["Sick", "Sick"],
                ["Healthy", "Healthy"],
                ["alerts", "Alertas / Mixtas"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setQuickFilter(key)}
                className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                  quickFilter === key
                    ? "bg-teal-600 text-white"
                    : "text-slate-600 hover:bg-slate-50"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* TAB 1 (DEFAULT): POR DELFIN */}
      {activeTab === "animals" ? (
        <div className="bg-white rounded-2xl border border-slate-100 overflow-hidden shadow-sm">
          <div className="max-h-[480px] overflow-y-auto">
            <table className="w-full table-fixed">
              <thead className="bg-slate-50 border-b border-slate-100 sticky top-0 z-10">
                <tr>
                  <th className="w-[18%] px-4 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Delfín
                  </th>
                  <th className="w-[22%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Estado · Prob. Sick
                  </th>
                  <th className="w-[16%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Sesiones
                  </th>
                  <th className="w-[15%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Resp. (H/S)
                  </th>
                  <th className="w-[13%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Fahlman 25
                  </th>
                  <th className="w-[10%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Modelo
                  </th>
                  <th className="w-[6%] px-3 py-3.5 text-right text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Ver
                  </th>
                </tr>
              </thead>
              <tbody>
                {filteredAnimals.map((a) => {
                  const targetSessionId = findFirstSessionForAnimal(a.Animal);
                  const isAnimalSelected =
                    targetSessionId !== null &&
                    sessions.some(
                      (s) =>
                        s.Animal === a.Animal &&
                        s.Espirometria_ID === selectedSessionId
                    );
                  return (
                    <tr
                      key={a.Animal}
                      onClick={() => {
                        if (targetSessionId !== null) {
                          onSelectSession(targetSessionId);
                        }
                      }}
                      className={`transition-colors border-b border-slate-50 ${
                        targetSessionId !== null ? "cursor-pointer" : ""
                      } ${
                        isAnimalSelected ? "bg-teal-50/60" : "hover:bg-slate-50"
                      }`}
                    >
                      <td className="px-4 py-3">
                        <div className="text-sm font-bold text-slate-900 truncate">
                          {a.Animal}
                        </div>
                        <div className="text-[11px] text-slate-400 truncate">
                          {a.Sex} ·{" "}
                          {a.Body_mass != null ? `${a.Body_mass} kg` : "Sin masa"}
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <div className="flex items-center gap-2 flex-wrap">
                          <StatusBadge status={a.Predicted_Health} />
                          <span
                            className={`text-sm font-bold ${
                              a.Predicted_Health === "Sick"
                                ? "text-rose-700"
                                : "text-slate-700"
                            }`}
                          >
                            {formatPct(a.Mean_Probability_Sick)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          Conf. {formatPct(a.Mean_Class_Confidence, 0)}
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="text-xs font-semibold text-slate-700">
                            {a.N_Files} {a.N_Files === 1 ? "sesión" : "sesiones"}
                          </span>
                          {a.Mixed_Sessions ? (
                            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-100 text-amber-800">
                              <AlertTriangle className="h-3 w-3 shrink-0" />
                              Mixtas
                            </span>
                          ) : null}
                        </div>
                        {a.Flagged_QC_Breaths > 0 ? (
                          <div className="text-[11px] text-amber-700 font-medium mt-0.5">
                            {a.Flagged_QC_Breaths} alerta QC
                          </div>
                        ) : null}
                      </td>

                      <td className="px-3 py-3 text-xs text-slate-700">
                        <div className="font-semibold">{a.Total_Breaths} total</div>
                        <div className="text-[11px] text-slate-400">
                          {a.Healthy_Breaths}H / {a.Sick_Breaths}S
                        </div>
                      </td>

                      <td className="px-3 py-3 text-xs text-slate-600">
                        {a.Mean_Fahlman_2025_Prob_Sick != null ? (
                          <div>
                            <span className="font-semibold text-indigo-700">
                              {formatPct(a.Mean_Fahlman_2025_Prob_Sick)}
                            </span>
                            <div className="text-[11px] text-slate-400">
                              {a.Fahlman_2025_Pred ?? "—"}
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>

                      <td className="px-3 py-3">
                        <SubmodelBadge
                          submodel={a.submodel}
                          threshold={a.Optimal_Threshold}
                        />
                      </td>

                      <td className="px-3 py-3 text-right">
                        {targetSessionId !== null ? (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectSession(targetSessionId);
                            }}
                            title="Ver curvas respiratorias"
                            className="inline-flex items-center justify-center p-1.5 rounded-lg text-teal-700 bg-teal-50 hover:bg-teal-100 transition-colors cursor-pointer"
                          >
                            <Eye className="h-3.5 w-3.5" />
                          </button>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
                {filteredAnimals.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-6 py-10 text-center text-sm text-slate-400"
                    >
                      No hay delfines que coincidan con el filtro actual.
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      {/* TAB 2: POR SESION */}
      {activeTab === "sessions" ? (
        <div className="bg-white rounded-2xl border border-slate-100 overflow-hidden shadow-sm">
          <div className="max-h-[480px] overflow-y-auto">
            <table className="w-full table-fixed">
              <thead className="bg-slate-50 border-b border-slate-100 sticky top-0 z-10">
                <tr>
                  <th className="w-[24%] px-4 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Sesión / Archivo
                  </th>
                  <th className="w-[22%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Estado · Prob. Sick
                  </th>
                  <th className="w-[15%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Resp. (H/S)
                  </th>
                  <th className="w-[13%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Fahlman 25
                  </th>
                  <th className="w-[10%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Calidad QC
                  </th>
                  <th className="w-[10%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Modelo
                  </th>
                  <th className="w-[6%] px-3 py-3.5 text-right text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Ver
                  </th>
                </tr>
              </thead>
              <tbody>
                {filteredSessions.map((s) => {
                  const isSelected = selectedSessionId === s.Espirometria_ID;
                  return (
                    <tr
                      key={s.Espirometria_ID}
                      onClick={() => onSelectSession(s.Espirometria_ID)}
                      className={`transition-colors border-b border-slate-50 cursor-pointer ${
                        isSelected ? "bg-teal-50/60" : "hover:bg-slate-50"
                      }`}
                    >
                      <td className="px-4 py-3">
                        <div className="text-sm font-bold text-slate-900 truncate">
                          #{s.Espirometria_ID} · {s.Animal}
                        </div>
                        <div
                          className="text-[11px] text-slate-400 truncate"
                          title={s.File}
                        >
                          {s.File}
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <div className="flex items-center gap-2 flex-wrap">
                          <StatusBadge status={s.Predicted_Health} />
                          <span
                            className={`text-sm font-bold ${
                              s.Predicted_Health === "Sick"
                                ? "text-rose-700"
                                : "text-slate-700"
                            }`}
                          >
                            {formatPct(s.Mean_Probability_Sick)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          Acuerdo {formatPct(s.Breath_Agreement, 0)}
                        </div>
                      </td>

                      <td className="px-3 py-3 text-xs text-slate-700">
                        <div className="font-semibold">{s.Total_Breaths} total</div>
                        <div className="text-[11px] text-slate-400">
                          {s.Healthy_Breaths}H / {s.Sick_Breaths}S
                        </div>
                      </td>

                      <td className="px-3 py-3 text-xs text-slate-600">
                        {s.Mean_Fahlman_2025_Prob_Sick != null ? (
                          <div>
                            <span className="font-semibold text-indigo-700">
                              {formatPct(s.Mean_Fahlman_2025_Prob_Sick)}
                            </span>
                            <div className="text-[11px] text-slate-400">
                              {s.Fahlman_2025_Pred ?? "—"}
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>

                      <td className="px-3 py-3 text-xs">
                        <div className="font-semibold text-emerald-700">
                          {s.OK_QC_Breaths} OK
                        </div>
                        {s.Flagged_QC_Breaths > 0 ? (
                          <span className="inline-block mt-0.5 px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 text-[10px] font-bold">
                            {s.Flagged_QC_Breaths} alerta
                          </span>
                        ) : null}
                      </td>

                      <td className="px-3 py-3">
                        <SubmodelBadge
                          submodel={s.submodel}
                          threshold={s.Optimal_Threshold}
                        />
                      </td>

                      <td className="px-3 py-3 text-right">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectSession(s.Espirometria_ID);
                          }}
                          title="Ver curvas de la sesión"
                          className="inline-flex items-center justify-center p-1.5 rounded-lg text-teal-700 bg-teal-50 hover:bg-teal-100 transition-colors cursor-pointer"
                        >
                          <Eye className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
                {filteredSessions.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-6 py-10 text-center text-sm text-slate-400"
                    >
                      No hay sesiones que coincidan con el filtro actual.
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      {/* TAB 3: POR RESPIRACION */}
      {activeTab === "breaths" ? (
        <div className="bg-white rounded-2xl border border-slate-100 overflow-hidden shadow-sm">
          <div className="max-h-[500px] overflow-y-auto">
            <table className="w-full table-fixed">
              <thead className="bg-slate-50 border-b border-slate-100 sticky top-0 z-10">
                <tr>
                  <th className="w-[16%] px-4 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Resp. / Delfín
                  </th>
                  <th className="w-[21%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Estado · Prob. Sick
                  </th>
                  <th className="w-[12%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Fahlman 25
                  </th>
                  <th className="w-[14%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    QC / Fuga
                  </th>
                  <th className="w-[13%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Flujo / Vol.
                  </th>
                  <th className="w-[14%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Índices Fahlman
                  </th>
                  <th className="w-[10%] px-3 py-3.5 text-left text-[11px] font-bold text-slate-400 uppercase tracking-wider">
                    Modelo
                  </th>
                </tr>
              </thead>
              <tbody>
                {filteredBreaths.map((b) => {
                  const isSelected = selectedBreathUid === b.Breath_UID;
                  return (
                    <tr
                      key={`${b.Espirometria_ID}-${b.Respiracion_ID}-${b.Breath_UID}`}
                      onClick={() =>
                        onSelectBreath(b.Espirometria_ID, b.Breath_UID)
                      }
                      title={b.clinical_warning || undefined}
                      className={`transition-colors border-b border-slate-50 cursor-pointer ${
                        isSelected ? "bg-teal-50/70" : "hover:bg-slate-50"
                      }`}
                    >
                      <td className="px-4 py-3">
                        <div className="text-sm font-bold text-slate-900 truncate">
                          {b.Breath_UID} · {b.Animal}
                        </div>
                        <div
                          className="text-[11px] text-slate-400 truncate"
                          title={b.File}
                        >
                          {b.File}
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <div className="flex items-center gap-2 flex-wrap">
                          <StatusBadge status={b.Predicted_Health} />
                          <span
                            className={`text-sm font-bold ${
                              b.Predicted_Health === "Sick"
                                ? "text-rose-700"
                                : "text-slate-700"
                            }`}
                          >
                            {formatPct(b.Probability_Sick)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          H: {formatPct(b.Probability_Healthy)}
                        </div>
                      </td>

                      <td className="px-3 py-3 text-xs">
                        {b.Fahlman_2025_Prob_Sick != null ? (
                          <div>
                            <span className="font-semibold text-indigo-700">
                              {formatPct(b.Fahlman_2025_Prob_Sick)}
                            </span>
                            <div className="text-[11px] text-slate-400">
                              {b.Fahlman_2025_Pred ?? "—"}
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>

                      <td className="px-3 py-3">
                        <div className="flex flex-col gap-0.5">
                          <QualityBadge flag={b.quality_flag} />
                          <span className="text-[11px] text-slate-500">
                            Leak {formatPct(b.leak_ratio)}
                          </span>
                        </div>
                      </td>

                      <td className="px-3 py-3 text-[11px] text-slate-700">
                        <div className="truncate">
                          PEF {formatNum(b.PEF, 1)} · PIF {formatNum(b.PIF, 1)}
                        </div>
                        <div className="text-slate-400 truncate">
                          VE {formatNum(b.VE, 1)} · Vi {formatNum(b.Vi, 1)} L
                        </div>
                      </td>

                      <td className="px-3 py-3 text-[11px] text-slate-600">
                        <div className="truncate">
                          T75-25: {formatNum(b["T75-25VE"], 3, "s")}
                        </div>
                        <div className="text-slate-400 truncate">
                          Rd {formatNum(b["Rdec-ef"], 0)} · Vp {formatNum(b.Vpif, 1)}
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <SubmodelBadge
                          submodel={b.submodel}
                          threshold={b.Optimal_Threshold}
                        />
                        {b.clinical_warning ? (
                          <div
                            className="mt-1 text-[10px] text-amber-700 font-medium truncate"
                            title={b.clinical_warning}
                          >
                            ⚠ {b.clinical_warning}
                          </div>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
                {filteredBreaths.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-6 py-10 text-center text-sm text-slate-400"
                    >
                      No hay respiraciones que coincidan con el filtro actual.
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}
