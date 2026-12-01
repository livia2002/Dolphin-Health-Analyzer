import { useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { CloudUpload, FileSpreadsheet, Loader2, X } from "lucide-react";
import type { RegimeType } from "../types/api";

interface UploadBoxProps {
  regime: RegimeType;
  selectedFile: File | null;
  onSelectFile: (file: File | null) => void;
  onSubmit: () => void;
  isProcessing: boolean;
}

const VALID_EXTENSIONS = [".xlsx", ".xls", ".csv"];

function isSupportedFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return VALID_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function UploadBox({
  regime,
  selectedFile,
  onSelectFile,
  onSubmit,
  isProcessing,
}: UploadBoxProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleFileCandidate = (candidate: File | undefined | null) => {
    if (!candidate) return;
    if (!isSupportedFile(candidate)) {
      setLocalError(
        `Formato no soportado (${candidate.name}). Sube un archivo .xlsx, .xls o .csv.`
      );
      return;
    }
    setLocalError(null);
    onSelectFile(candidate);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (isProcessing) return;
    handleFileCandidate(e.dataTransfer.files?.[0]);
  };

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleFileCandidate(e.target.files?.[0]);
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  const regimeLabel =
    regime === "beached" ? "Varado / En playa" : "En agua / Cautividad";

  return (
    <div className="max-w-xl mx-auto mb-14">
      <div className="flex items-center gap-2 mb-3 px-1">
        <span className="inline-flex items-center justify-center h-6 w-6 rounded-full bg-teal-600 text-white text-xs font-bold">
          2
        </span>
        <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider">
          Paso 2 · Cargar Registro de Espirometría
        </h3>
      </div>

      <div
        role="button"
        tabIndex={0}
        onClick={() => !isProcessing && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isProcessing) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isProcessing) setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragging(false);
        }}
        onDrop={handleDrop}
        className={`w-full border-2 border-dashed rounded-2xl transition-all cursor-pointer ${
          isDragging
            ? "bg-teal-50 border-teal-400 scale-[1.01]"
            : "border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-200"
        } ${isProcessing ? "opacity-60 cursor-not-allowed" : ""}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".xlsx,.xls,.csv"
          onChange={handleChange}
          className="hidden"
        />
        <div className="flex flex-col items-center justify-center py-10 px-6 text-center">
          <CloudUpload className="h-10 w-10 text-teal-500 mb-3" />
          <p className="text-sm font-semibold text-slate-700">
            Spirometry Excel / CSV Data
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Arrastra o selecciona mediciones crudas (hasta 2000 Hz) o pre-segmentadas
            (.xlsx, .xls, .csv)
          </p>
        </div>
      </div>

      {localError ? (
        <p className="mt-2 text-xs font-semibold text-rose-600">{localError}</p>
      ) : null}

      {selectedFile ? (
        <div className="flex flex-wrap gap-2">
          <div className="flex items-center justify-between gap-3 mt-3 px-3 py-2 bg-white border border-teal-100 rounded-lg shadow-sm w-full">
            <div className="flex items-center gap-2 min-w-0">
              <FileSpreadsheet className="h-4 w-4 text-teal-600 shrink-0" />
              <span className="text-xs font-medium text-slate-800 truncate max-w-[320px]">
                {selectedFile.name}
              </span>
              <span className="text-[11px] text-slate-400 shrink-0">
                ({formatBytes(selectedFile.size)})
              </span>
            </div>
            {!isProcessing ? (
              <button
                type="button"
                onClick={() => onSelectFile(null)}
                className="text-slate-400 hover:text-rose-600 transition-colors cursor-pointer"
                title="Quitar archivo"
              >
                <X className="h-4 w-4" />
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      <button
        type="button"
        disabled={!selectedFile || isProcessing}
        onClick={onSubmit}
        className="mt-4 w-full py-2.5 bg-teal-600 text-white rounded-xl font-semibold hover:bg-teal-700 shadow-md hover:shadow-lg transition-all text-sm flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
      >
        {isProcessing ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            Procesando señal y modelos ({regimeLabel})...
          </>
        ) : (
          <>Upload &amp; Process · {regimeLabel}</>
        )}
      </button>

      {isProcessing ? (
        <div className="mt-5 max-w-md mx-auto">
          <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden mb-2">
            <div className="h-2 bg-teal-500 rounded-full w-3/4 animate-pulse" />
          </div>
          <p className="text-xs font-bold text-teal-600 text-center uppercase tracking-wider animate-pulse">
            Segmentando respiraciones, calculando Fahlman y clasificando salud...
          </p>
        </div>
      ) : null}
    </div>
  );
}
