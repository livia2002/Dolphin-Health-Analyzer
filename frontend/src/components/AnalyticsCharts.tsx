import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AnimalRecord, KpiSummary } from "../types/api";

interface AnalyticsChartsProps {
  kpi: KpiSummary;
  animals: AnimalRecord[];
}

export function AnalyticsCharts({ kpi, animals }: AnalyticsChartsProps) {
  if (animals.length === 0) {
    return null;
  }

  const pieData = [
    { name: "Healthy", value: kpi.healthy_animals, color: "#10b981" },
    { name: "Sick", value: kpi.sick_animals, color: "#f43f5e" },
  ].filter((d) => d.value > 0);

  const breathCountData = animals.map((a) => ({
    Animal: a.Animal,
    Healthy: a.Healthy_Breaths,
    Sick: a.Sick_Breaths,
  }));

  const confidenceData = animals.map((a) => ({
    Animal: a.Animal,
    Confidence: Number((a.Mean_Class_Confidence * 100).toFixed(1)),
  }));

  const hasFahlman = animals.some(
    (a) => a.Mean_Fahlman_2025_Prob_Sick !== null && a.Mean_Fahlman_2025_Prob_Sick !== undefined
  );

  const probabilityData = animals.map((a) => ({
    Animal: a.Animal,
    Prob_Healthy: Number((a.Mean_Probability_Healthy * 100).toFixed(1)),
    Prob_Sick: Number((a.Mean_Probability_Sick * 100).toFixed(1)),
    Fahlman_Sick:
      a.Mean_Fahlman_2025_Prob_Sick != null
        ? Number((a.Mean_Fahlman_2025_Prob_Sick * 100).toFixed(1))
        : undefined,
  }));

  return (
    <div className="mb-14">
      <h2 className="text-xl font-bold text-slate-900 mb-6 mt-10">
        Analytics &amp; Insights
      </h2>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* 1. Health Distribution */}
        <div className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm">
          <h3 className="text-sm font-bold text-slate-500 mb-4">
            Health Distribution (Dolphins)
          </h3>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Tooltip />
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius="52%"
                  outerRadius="80%"
                  stroke="#ffffff"
                  strokeWidth={2}
                  label={({ name, value }) => `${name}: ${value}`}
                >
                  {pieData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="flex justify-center gap-6 mt-3">
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#10b981]" />
              <span className="text-xs font-medium text-slate-600">Healthy</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#f43f5e]" />
              <span className="text-xs font-medium text-slate-600">Sick</span>
            </div>
          </div>
        </div>

        {/* 2. Breath Predictions per Dolphin */}
        <div className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm">
          <h3 className="text-sm font-bold text-slate-500 mb-4">
            Breath Predictions per Dolphin
          </h3>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breathCountData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="Animal" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="Healthy" stackId="a" fill="#10b981" radius={[0, 0, 0, 0]} />
                <Bar dataKey="Sick" stackId="a" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="flex justify-center gap-6 mt-3">
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#10b981]" />
              <span className="text-xs font-medium text-slate-600">Healthy</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#f43f5e]" />
              <span className="text-xs font-medium text-slate-600">Sick</span>
            </div>
          </div>
        </div>

        {/* 3. Prediction Confidence by Dolphin */}
        <div className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm">
          <h3 className="text-sm font-bold text-slate-500 mb-4">
            Prediction Confidence by Dolphin (%)
          </h3>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confidenceData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="Animal" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip formatter={(val: number) => `${val}%`} />
                <Bar dataKey="Confidence" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 4. Health Probability by Dolphin */}
        <div className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm">
          <h3 className="text-sm font-bold text-slate-500 mb-4">
            Health Probability by Dolphin (%)
          </h3>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={probabilityData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="Animal" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip formatter={(val: number) => `${val}%`} />
                <Bar dataKey="Prob_Healthy" name="Prob Healthy" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Prob_Sick" name="Prob Sick (RF)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                {hasFahlman ? (
                  <Bar
                    dataKey="Fahlman_Sick"
                    name="Fahlman 2025 Sick"
                    fill="#6366f1"
                    radius={[4, 4, 0, 0]}
                  />
                ) : null}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap justify-center gap-5 mt-3">
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#10b981]" />
              <span className="text-xs font-medium text-slate-600">Prob Healthy</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="size-3 rounded-full bg-[#f43f5e]" />
              <span className="text-xs font-medium text-slate-600">Prob Sick (ML)</span>
            </div>
            {hasFahlman ? (
              <div className="flex items-center gap-2">
                <span className="size-3 rounded-full bg-[#6366f1]" />
                <span className="text-xs font-medium text-slate-600">
                  Fahlman 2025 Sick
                </span>
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
