import type { ReactNode } from "react";
import type { HealthLabel } from "../types/api";

export type CardColor = "blue" | "emerald" | "rose" | "teal" | "amber" | "slate";

const COLOR_STYLES: Record<CardColor, { icon: string; bg: string }> = {
  blue: { icon: "text-blue-600", bg: "bg-blue-50" },
  emerald: { icon: "text-emerald-600", bg: "bg-emerald-50" },
  rose: { icon: "text-rose-600", bg: "bg-rose-50" },
  teal: { icon: "text-teal-600", bg: "bg-teal-50" },
  amber: { icon: "text-amber-600", bg: "bg-amber-50" },
  slate: { icon: "text-slate-600", bg: "bg-slate-50" },
};

export function StatusBadge({ status }: { status: HealthLabel | string }) {
  const isHealthy = status === "Healthy";
  return (
    <span
      className={
        isHealthy
          ? "px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-700 w-fit inline-flex items-center"
          : "px-3 py-1 rounded-full text-xs font-bold bg-rose-100 text-rose-700 w-fit inline-flex items-center"
      }
    >
      {status}
    </span>
  );
}

export function QualityBadge({ flag }: { flag?: string | null }) {
  const normalized = (flag || "OK").trim();
  const isOk = normalized === "OK";
  return (
    <span
      className={
        isOk
          ? "px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-50 text-emerald-700 border border-emerald-200 w-fit inline-flex items-center"
          : "px-2.5 py-1 rounded-full text-xs font-bold bg-amber-50 text-amber-700 border border-amber-200 w-fit inline-flex items-center"
      }
    >
      {normalized}
    </span>
  );
}

export interface StatCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  icon: ReactNode;
  color: CardColor;
}

export function StatCard({
  label,
  value,
  subtitle,
  icon,
  color,
}: StatCardProps) {
  const palette = COLOR_STYLES[color] ?? COLOR_STYLES.slate;
  return (
    <div className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm flex-1 min-w-[200px]">
      <div className={`p-3 rounded-xl ${palette.bg} ${palette.icon} mb-4 w-fit`}>
        {icon}
      </div>
      <p className="text-sm font-medium text-slate-500">{label}</p>
      <h3 className="text-2xl font-bold text-slate-900 mt-0.5">{value}</h3>
      {subtitle ? (
        <p className="text-xs text-slate-400 mt-1.5 font-medium">{subtitle}</p>
      ) : null}
    </div>
  );
}

export function formatPct(
  value: number | null | undefined,
  digits = 1
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatNum(
  value: number | null | undefined,
  digits = 2,
  suffix = ""
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${value.toFixed(digits)}${suffix}`;
}
