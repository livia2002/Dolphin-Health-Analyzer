"""
Detecta respiraciones en Summary-Mario-zoomarine.xlsx y añade:
  - breath_id  : número de respiración dentro de cada fichero (1, 2, 3...)
                 NaN fuera de respiraciones detectadas
  - time2      : tiempo relativo al inicio de la espiración, en segundos
                 NaN fuera de respiraciones detectadas

Definición de respiración (Fahlman et al.):
  INICIO = primer sample tras zona quieta donde el flujo empieza a bajar
           (cruce por debajo de -START_ABS L/s)
  FIN    = último sample de la zona quieta tras el pico inspiratorio
           (flujo ha vuelto a |flow| < START_ABS durante HOLD_SAMPLES consecutivos)
"""

import os
import tempfile
import shutil

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

# ─────────────────────────── PARÁMETROS ───────────────────────────────────────
START_ABS             = 0.30   # L/s  umbral para zona "quieta"
HOLD_SAMPLES          = 20     # muestras consecutivas quietas para declarar frontera
SMOOTH_WIN            = 5      # muestras para suavizado (solo detección)
MIN_TIME_BETWEEN      = 0.2    # s   separación mínima entre picos respiratorios
BREATH_CUTOFF_VOL     = 0.2    # L   volumen mínimo integrado para aceptar respiración
# ──────────────────────────────────────────────────────────────────────────────


def detect_breath_boundaries(time_s: np.ndarray, flow: np.ndarray):
    """
    Detecta los límites de cada respiración.

    Devuelve lista de tuplas (idx_start, idx_end) donde:
      idx_start = primer sample de la espiración (sale de zona quieta hacia abajo)
      idx_end   = último sample de la inspiración (entra en zona quieta)
    """
    dt = np.median(np.diff(time_s))
    min_dist = max(1, int(np.ceil(MIN_TIME_BETWEEN / dt)))

    # Suavizado solo para detección
    flow_sm = uniform_filter1d(flow.astype(float), size=SMOOTH_WIN)

    # ── 1. Picos inspiratorios ──────────────────────────────────────────────
    from scipy.signal import find_peaks

    pos = flow_sm[flow_sm > 0]
    if len(pos) == 0:
        return []
    min_insp_height = max(START_ABS, 0.05 * pos.max())

    insp_locs, _ = find_peaks(flow_sm, height=min_insp_height, distance=min_dist)

    # ── 2. Valles espiratorios ───────────────────────────────────────────────
    neg = flow_sm[flow_sm < 0]
    if len(neg) == 0:
        return []
    min_exp_height = max(START_ABS, 0.05 * abs(neg.min()))

    exp_locs, _ = find_peaks(-flow_sm, height=min_exp_height, distance=min_dist)

    if len(insp_locs) == 0 or len(exp_locs) == 0:
        return []

    N = len(flow_sm)
    boundaries = []

    for ip in insp_locs:
        # Valle espiratorio más próximo ANTES del pico inspiratorio
        before = exp_locs[exp_locs < ip]
        if len(before) == 0:
            continue
        ep = before[-1]

        # ── Frontera izquierda: zona quieta antes del valle espiratorio ──
        left = 0
        consec = 0
        for i in range(ep, -1, -1):
            if abs(flow_sm[i]) < START_ABS:
                consec += 1
                if consec >= HOLD_SAMPLES:
                    left = i          # último sample de la zona quieta previa
                    break
            else:
                consec = 0

        # ── Frontera derecha: zona quieta después del pico inspiratorio ──
        right = N - 1
        consec = 0
        for i in range(ip, N):
            if abs(flow_sm[i]) < START_ABS:
                consec += 1
                if consec >= HOLD_SAMPLES:
                    right = i - (HOLD_SAMPLES - 1)   # primer sample de zona quieta
                    break
            else:
                consec = 0

        if right > left:
            boundaries.append((left, right))

    if not boundaries:
        return []

    # ── 3. Fusionar intervalos solapados ────────────────────────────────────
    boundaries.sort(key=lambda x: x[0])
    merged = [boundaries[0]]
    for a, b in boundaries[1:]:
        if a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    # ── 4. Filtrar por volumen mínimo ───────────────────────────────────────
    valid = []
    for a, b in merged:
        t_seg = time_s[a:b+1] - time_s[a]
        f_seg = flow[a:b+1]
        v_seg = np.cumsum(f_seg) * dt          # integral trapezoidal approx.
        if abs(v_seg.min()) >= BREATH_CUTOFF_VOL or abs(v_seg.max()) >= BREATH_CUTOFF_VOL:
            valid.append((a, b))

    return valid


def process_file(sub: pd.DataFrame) -> pd.DataFrame:
    """Añade breath_id y time2 a un subgrupo de un único fichero."""
    sub = sub.copy().reset_index(drop=True)

    # Drop embedded header rows (files concatenated with repeated column headers)
    numeric_mask = pd.to_numeric(sub['Time'], errors='coerce').notna()
    sub = sub[numeric_mask].reset_index(drop=True)

    # Tiempo en segundos — auto-detectar unidad:
    # si el paso típico es < 1 ya está en segundos; si es >= 1 está en ms
    time_raw = sub['Time'].values.astype(float)
    dt_raw   = np.nanmedian(np.abs(np.diff(time_raw)))
    time_s   = time_raw / 1000.0 if dt_raw >= 1.0 else time_raw

    # Corrección de baseline por mediana
    flow_raw = sub['flow'].values.astype(float)
    flow_bc  = flow_raw - np.nanmedian(flow_raw)

    boundaries = detect_breath_boundaries(time_s, flow_bc)

    sub['breath_id'] = np.nan
    sub['time2']     = np.nan

    for breath_num, (a, b) in enumerate(boundaries, start=1):
        idx = np.arange(a, b + 1)
        sub.loc[idx, 'breath_id'] = breath_num
        sub.loc[idx, 'time2']     = time_s[idx] - time_s[a]

    return sub


def _identify_phases(flow, time, volume):
    """
    Identifica la fase espiratoria e inspiratoria dentro de un segmento de respiración.
    Misma lógica que All_metrics.py → identificar_fases_respiratorias().
    Devuelve (fase_esp, fase_insp) cada uno es dict {inicio, fin, flujo, tiempo, volumen}
    o None si no se detecta.
    """
    def _longest_run(indices):
        if len(indices) == 0:
            return None
        grupos, cur = [], [indices[0]]
        for i in range(1, len(indices)):
            if indices[i] - indices[i-1] <= 2:
                cur.append(indices[i])
            else:
                if len(cur) > 3:
                    grupos.append(cur)
                cur = [indices[i]]
        if len(cur) > 3:
            grupos.append(cur)
        return grupos

    # umbrales dinámicos
    pos = flow[flow > 0]
    neg = flow[flow < 0]
    thr_insp = np.percentile(pos, 25)  if len(pos) > 0 else  0.5
    thr_esp  = np.percentile(neg, 75)  if len(neg) > 0 else -0.5  # 75th pct = menos negativo

    # fase inspiratoria
    fase_insp = None
    grupos_i = _longest_run(np.where(flow > thr_insp)[0])
    if grupos_i:
        mejor = max(grupos_i, key=lambda g: abs(volume[g[-1]] - volume[g[0]]))
        fase_insp = dict(inicio=mejor[0], fin=mejor[-1],
                         flujo=flow[mejor[0]:mejor[-1]+1],
                         tiempo=time[mejor[0]:mejor[-1]+1],
                         volumen=volume[mejor[0]:mejor[-1]+1])

    # fase espiratoria
    fase_esp = None
    grupos_e = _longest_run(np.where(flow < thr_esp)[0])
    if grupos_e:
        mejor = max(grupos_e, key=lambda g: abs(volume[g[0]] - volume[g[-1]]))
        fase_esp = dict(inicio=mejor[0], fin=mejor[-1],
                        flujo=flow[mejor[0]:mejor[-1]+1],
                        tiempo=time[mejor[0]:mejor[-1]+1],
                        volumen=volume[mejor[0]:mejor[-1]+1])

    return fase_esp, fase_insp


def _calc_metrics(time, flow, volume, fase_esp, fase_insp):
    """
    Calcula las métricas del paper Fahlman et al.
    Misma lógica que All_metrics.py → calcular_metricas_respiracion().
    """
    m = {}
    m['Tb'] = float(time[-1] - time[0])

    # ── INSPIRACIÓN ────────────────────────────────────────────────────────
    if fase_insp is not None:
        fi = fase_insp
        m['Vi']   = float(abs(fi['volumen'][-1] - fi['volumen'][0]))
        m['Ti']   = float(fi['tiempo'][-1] - fi['tiempo'][0])
        m['PIF']  = float(np.max(fi['flujo']))
        idx_pif   = int(np.argmax(fi['flujo']))
        m['Tpif'] = float(fi['tiempo'][idx_pif] - time[0])
        m['Vpif'] = float(fi['volumen'][idx_pif])
        m['Rvi']  = m['Vi'] / m['Ti'] if m['Ti'] > 0 else np.nan
        dt_pif    = fi['tiempo'][idx_pif] - fi['tiempo'][0]
        m['Rinc-if'] = m['PIF'] / dt_pif if (idx_pif > 0 and dt_pif > 0) else np.nan

        # T25-75VI
        if m['Vi'] > 0.5:
            v0 = fi['volumen'][0]
            v25 = v0 + 0.25 * m['Vi'];  v75 = v0 + 0.75 * m['Vi']
            t25 = t75 = None
            for i in range(len(fi['volumen'])-1):
                if t25 is None and fi['volumen'][i] <= v25 <= fi['volumen'][i+1]:
                    t25 = np.interp(v25, fi['volumen'][i:i+2], fi['tiempo'][i:i+2])
                if t75 is None and fi['volumen'][i] <= v75 <= fi['volumen'][i+1]:
                    t75 = np.interp(v75, fi['volumen'][i:i+2], fi['tiempo'][i:i+2])
            m['T25-75VI'] = float(t75 - t25) if (t25 is not None and t75 is not None) else np.nan
        else:
            m['T25-75VI'] = np.nan
    else:
        for k in ['Vi','Ti','PIF','Tpif','Vpif','Rvi','Rinc-if','T25-75VI']:
            m[k] = np.nan

    # ── ESPIRACIÓN ─────────────────────────────────────────────────────────
    if fase_esp is not None:
        fe = fase_esp
        m['VE']  = float(abs(fe['volumen'][0] - fe['volumen'][-1]))
        m['Te']  = float(fe['tiempo'][-1] - fe['tiempo'][0])
        m['PEF'] = float(abs(np.min(fe['flujo'])))
        idx_pef  = int(np.argmin(fe['flujo']))
        m['Tpef'] = float(fe['tiempo'][idx_pef] - time[0])
        m['Vpef'] = float(fe['volumen'][idx_pef])
        m['Rve']  = -m['VE'] / m['Te'] if m['Te'] > 0 else np.nan

        dt_pef_inc = fe['tiempo'][idx_pef] - fe['tiempo'][0]
        m['Rinc-ef'] = m['PEF'] / dt_pef_inc if (idx_pef > 0 and dt_pef_inc > 0) else np.nan
        dt_pef_dec = fe['tiempo'][-1] - fe['tiempo'][idx_pef]
        m['Rdec-ef'] = m['PEF'] / dt_pef_dec if (idx_pef < len(fe['flujo'])-1 and dt_pef_dec > 0) else np.nan

        if m['VE'] > 0:
            vol_at_pef = abs(fe['volumen'][0] - fe['volumen'][idx_pef])
            m['%Vpef'] = vol_at_pef / m['VE'] * 100
        else:
            m['%Vpef'] = np.nan

        # T75-25VE
        if m['VE'] > 0.5:
            v0e = fe['volumen'][0]
            v75e = v0e - 0.25 * m['VE'];  v25e = v0e - 0.75 * m['VE']
            t75e = t25e = None
            for i in range(len(fe['volumen'])-1):
                if t75e is None and fe['volumen'][i] >= v75e >= fe['volumen'][i+1]:
                    t75e = np.interp(v75e, fe['volumen'][i:i+2][::-1], fe['tiempo'][i:i+2][::-1])
                if t25e is None and fe['volumen'][i] >= v25e >= fe['volumen'][i+1]:
                    t25e = np.interp(v25e, fe['volumen'][i:i+2][::-1], fe['tiempo'][i:i+2][::-1])
            if t75e is not None and t25e is not None and t25e > t75e:
                m['T75-25VE'] = float(t25e - t75e)
                m['FEF25-75'] = (0.5 * m['VE']) / m['T75-25VE']
            else:
                m['T75-25VE'] = np.nan;  m['FEF25-75'] = np.nan
        else:
            m['T75-25VE'] = np.nan;  m['FEF25-75'] = np.nan
    else:
        for k in ['VE','Te','PEF','Tpef','Vpef','Rve','Rinc-ef','Rdec-ef',
                  '%Vpef','T75-25VE','FEF25-75']:
            m[k] = np.nan

    return m


# Orden de columnas exacto del fichero datos_de_prueba_mini.xlsx
FAHLMAN_METRIC_COLS = [
    'Herzios', 'VE', 'Vi', 'PEF', 'PIF',
    'Rinc-if', 'Rdec-ef', 'Rinc-ef', 'Rvi', 'Rve',
    'FEF25-75', '%Vpef', 'T25-75VI', 'T75-25VE',
    'Tb', 'Te', 'Ti', 'Vpif', 'Vpef', 'Tpif', 'Tpef',
]


def build_fahlman_sheet(df_breaths: pd.DataFrame) -> pd.DataFrame:
    """
    Construye la hoja con misma estructura que datos_de_prueba_nuevos.xlsx:
    todas las columnas originales + métricas Fahlman repetidas por fila.
    - Time          → time2 (relativo al inicio de cada respiración)
    - Espirometria_ID → entero globalmente único por fichero (1, 2, 3…)
    - Respiracion_ID  → número de respiración dentro del fichero (= breath_id)
    Esto permite usar el fichero directamente con el pkl sin pasos intermedios.
    """
    # Asignar Espirometria_ID globalmente único por fichero
    files_ordenados = list(dict.fromkeys(df_breaths['File']))   # orden de aparición
    file_to_espiro  = {f: i+1 for i, f in enumerate(files_ordenados)}

    results = []

    for (fname, bid), grp in df_breaths.groupby(['File', 'breath_id'], sort=False):
        grp = grp.sort_values('time2').copy()

        time   = grp['time2'].values.astype(float)
        flow   = grp['flow'].values.astype(float)
        volume = grp['Volume'].values.astype(float)

        # Herzios — infiere de la mediana de dt en time2
        dts = np.diff(time)
        dts = dts[dts > 0]
        hz  = round(1.0 / np.median(dts)) if len(dts) > 0 else np.nan

        fase_esp, fase_insp = _identify_phases(flow, time, volume)
        m = _calc_metrics(time, flow, volume, fase_esp, fase_insp)
        m['Herzios'] = hz

        # Añadir métricas como columnas constantes en cada fila del segmento
        for col in FAHLMAN_METRIC_COLS:
            grp[col] = round(m[col], 6) if (col in m and not (isinstance(m[col], float) and np.isnan(m[col]))) else np.nan

        # IDs: Respiracion_ID local por fichero, Espirometria_ID global por fichero
        grp['Respiracion_ID']  = int(bid)
        grp['Espirometria_ID'] = file_to_espiro[fname]

        results.append(grp)

    if not results:
        return pd.DataFrame()

    df_out = pd.concat(results, ignore_index=True)

    # Usar time2 como Time (relativo al inicio de la respiración)
    df_out = df_out.drop(columns=['Time'], errors='ignore')
    df_out = df_out.rename(columns={'time2': 'Time'})

    # Orden de columnas idéntico a datos_de_prueba_nuevos.xlsx
    base_cols   = ['Time', 'Volume', 'flow', 'Animal', 'Health', 'Body mass', 'Sex',
                   'Resp/animal', 'File', 'breath_id']
    metric_cols = FAHLMAN_METRIC_COLS
    id_cols     = ['Respiracion_ID', 'Espirometria_ID']
    extra = [c for c in df_out.columns if c not in base_cols + metric_cols + id_cols]
    df_out = df_out[base_cols + metric_cols + id_cols + extra]

    return df_out


def build_summary(df_breaths: pd.DataFrame) -> pd.DataFrame:
    """
    Construye una fila por respiración con métricas básicas.
    df_breaths: solo las filas con breath_id asignado.
    """
    meta_cols = ['Animal', 'Health', 'Body mass', 'Sex', 'File']
    rows = []

    for (fname, bid), grp in df_breaths.groupby(['File', 'breath_id'], sort=False):
        grp = grp.sort_values('time2')
        t   = grp['time2'].values.astype(float)
        f   = grp['flow'].values.astype(float)
        dt  = t[1] - t[0] if len(t) > 1 else np.nan

        # Volumen integrado (trapezoidal)
        from scipy.integrate import cumulative_trapezoid
        vol = cumulative_trapezoid(f, t, initial=0)

        # Punto de volumen mínimo → divide espiración de inspiración
        i_vmin = int(np.argmin(vol))

        # Flujos pico
        pef = float(f[:i_vmin+1].min()) if i_vmin > 0 else np.nan   # negativo
        pif = float(f[i_vmin:].max())   if i_vmin < len(f)-1 else np.nan

        # Volúmenes
        ve  = float(abs(vol[i_vmin]))             # volumen espiratorio (L)
        vi  = float(vol[-1] - vol[i_vmin])        # volumen inspiratorio (L)

        # Tiempos
        tb   = float(t[-1])                       # duración total
        te   = float(t[i_vmin])                   # tiempo espiración
        ti   = float(tb - te)                     # tiempo inspiración
        tpef = float(t[np.argmin(f)]) if len(f) else np.nan
        tpif = float(t[i_vmin + np.argmax(f[i_vmin:])]) if i_vmin < len(f)-1 else np.nan

        # Metadatos (primera fila del grupo)
        meta = {c: grp[c].iloc[0] for c in meta_cols if c in grp.columns}

        row = {**meta, 'breath_id': int(bid),
               'PEF_Ls':  round(pef, 4) if not np.isnan(pef) else np.nan,
               'PIF_Ls':  round(pif, 4) if not np.isnan(pif) else np.nan,
               'Ve_L':    round(ve,  4),
               'Vi_L':    round(vi,  4),
               'tb_s':    round(tb,  4),
               'te_s':    round(te,  4),
               'ti_s':    round(ti,  4),
               'tPEF_s':  round(tpef,4) if not np.isnan(tpef) else np.nan,
               'tPIF_s':  round(tpif,4) if not np.isnan(tpif) else np.nan,
               'n_samples': len(grp)}
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    archivo_entrada = os.path.join(script_dir, 'Summary-Mario-zoomarine.xlsx')
    archivo_salida  = os.path.join(script_dir, 'Summary-Mario-zoomarine-breaths.xlsx')

    print('Leyendo', archivo_entrada)
    df = pd.read_excel(archivo_entrada)

    print(f'  {len(df):,} filas | {df["File"].nunique()} ficheros únicos')

    grupos = []
    archivos = df['File'].unique()
    for i, fname in enumerate(archivos, 1):
        sub = df[df['File'] == fname]
        result = process_file(sub)
        n_breaths = int(result['breath_id'].max()) if result['breath_id'].notna().any() else 0
        print(f'  [{i:>3}/{len(archivos)}]  {fname}  →  {n_breaths} respiraciones detectadas')
        grupos.append(result)

    df_out = pd.concat(grupos, ignore_index=True)

    # Convertir breath_id a Int64 (nullable integer) para que aparezca sin decimales
    df_out['breath_id'] = df_out['breath_id'].astype('Int64')
    df_out['time2']     = df_out['time2'].round(4)

    # Hoja 2: solo filas con respiración identificada
    df_only = df_out[df_out['breath_id'].notna()].reset_index(drop=True)

    # Hoja 3: estructura Fahlman (misma que datos_de_prueba_mini.xlsx)
    print('\nCalculando métricas Fahlman por respiración...')
    df_fahlman = build_fahlman_sheet(df_only)

    # Hoja 4: resumen por respiración
    print('Calculando resumen por respiración...')
    df_summary = build_summary(df_only)

    # Guardar fichero principal (4 hojas)
    print(f'Guardando → {archivo_salida}')
    with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as tmp:
        tmp_path = tmp.name

    with pd.ExcelWriter(tmp_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='Datos_completos', index=False)
        df_only.to_excel(writer, sheet_name='Solo_respiraciones', index=False)
        df_fahlman.to_excel(writer, sheet_name='Metricas_Fahlman', index=False)
        df_summary.to_excel(writer, sheet_name='Resumen_por_respiracion', index=False)

    shutil.move(tmp_path, archivo_salida)

    # Guardar fichero independiente con solo Metricas_Fahlman
    base = os.path.splitext(archivo_salida)[0]
    archivo_fahlman = base + '_Metricas_Fahlman.xlsx'
    print(f'Guardando → {archivo_fahlman}')
    with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as tmp:
        tmp_path = tmp.name
    df_fahlman.to_excel(tmp_path, index=False)
    shutil.move(tmp_path, archivo_fahlman)

    n_resp = df_fahlman.groupby(['File', 'Respiracion_ID']).ngroups
    print('Listo.')
    print(f'  Hoja "Datos_completos":          {len(df_out):,} filas')
    print(f'  Hoja "Solo_respiraciones":       {len(df_only):,} filas')
    print(f'  Hoja "Metricas_Fahlman":         {len(df_fahlman):,} filas  ({n_resp} respiraciones)')
    print(f'  Hoja "Resumen_por_respiracion":  {len(df_summary):,} respiraciones')
    print(f'  Fichero Fahlman independiente:   {os.path.basename(archivo_fahlman)}')


if __name__ == '__main__':
    main()
