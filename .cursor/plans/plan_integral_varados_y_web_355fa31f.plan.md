---
name: Plan Integral Varados y Web
overview: Completada y validada la Fase 1 en el paquete modular core/, este plan aborda la Fase 2 (detector adaptativo, entrenamiento sin fuga de datos y benchmark cientifico del modelo especifico para delfines varados a partir del nuevo Excel) y la Fase 3 (migracion de la aplicacion web a FastAPI + React/TypeScript con selector clinico Cautividad vs. Varado y visor interactivo de curvas).
todos:
  - id: audit_beached_excel
    content: Inspeccionar y auditar el Excel real de delfines varados (columnas, Hz, formato temporal, etiquetas Healthy/Sick y artefactos de senal)
    status: pending
  - id: build_beached_detector
    content: Implementar core/detectors/beached.py (detrending movil, umbrales para respiracion espontanea en tierra y banderas de calidad/fuga de mascara) + tests unitarios
    status: pending
  - id: train_and_benchmark_beached_model
    content: Construir core/models/training.py y trials/train_and_validate_beached.py (entrenamiento con validacion LOAO sin fuga entre animales, comparativa contra ecuacion de Fahlman 2025 y generacion de assets/dolphin_beached_model_breath.pkl)
    status: pending
  - id: multi_regime_inference
    content: Ampliar core/models/inference.py para soportar enrutado por regimen ('captive' vs 'beached') con ambos modelos .pkl y referencia Fahlman 2025
    status: pending
  - id: build_fastapi_backend
    content: Crear backend FastAPI (backend/) con endpoints /api/models/status, /api/analyze y /api/export conectados a core/ + tests de API
    status: pending
  - id: build_react_frontend
    content: Crear frontend React + Vite + TypeScript (frontend/) con selector Cautividad/Varado, tablas por sesion/delfin/respiracion y visor interactivo Flujo-Tiempo y Bucle Flujo-Volumen
    status: pending
  - id: e2e_verify_and_cleanup
    content: Verificar la aplicacion extremo a extremo con datos reales de ambos regimenes y retirar los archivos obsoletos de Reflex (app/, rxconfig.py)
    status: pending
isProject: false
---

# Plan Maestro: Algoritmo para Delfines Varados y Nueva Web Clinica (FastAPI + React)

## Punto de Partida Verificado (Fase 1 Completada)

Tras auditar los tres codigos heredados (`Dolphin-Health-Analyzer` en Reflex, la version anidada en `Dolphin Livia` y el prototipo Streamlit `pipeline.py` + `All_metrics.py` + `Herzios.py`) y validar contra los datos clinicos reales (`datos_de_prueba.csv` con 904.472 muestras y `Summary-Mario-zoomarine.xlsx`):

- El motor cientifico desacoplado en `[core/](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/__init__.py)` ya esta operativo con **20/20 tests automaticos pasando** (`[tests/test_real_data_ground_truth.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/tests/test_real_data_ground_truth.py)`).
- En test ciego de extremo a extremo, `core/` v2 elevo el *accuracy* del `80.0%` al `93.3%`, la sensibilidad en sesiones `Sick` del `50.0%` al `100.0%` (frente al `0.0%` del prototipo Streamlit) y el conteo exacto de soplos en Zoomarine del `50.9%` al `96.2%`.

---

## Arquitectura Objetivo End-to-End

```mermaid
flowchart LR
    subgraph frontend [Frontend React + Vite + TS]
        UIUpload["Subida Excel/CSV + Selector: Cautividad vs Varado"]
        UIDash["Diagnostico por Sesion, Delfin y Respiracion"]
        UIPlots["Visor Interactivo Flujo-Tiempo y Bucle Flujo-Volumen"]
    end

    subgraph backend [Backend FastAPI]
        Router["POST /api/analyze y GET /api/export"]
    end

    subgraph corePkg [Motor Cientifico Python core/]
        Preproc["core/preprocessing: Hz por archivo + Detrending + Volumen 0-ref"]
        DetCap["core/detectors/captive.py (Soplos en agua)"]
        DetBeach["core/detectors/beached.py (Espontaneas en playa + QC)"]
        Feats["core/features/fahlman.py (20 metricas Fahlman + 88 features ML)"]
        Models["core/models/inference.py"]
        PklCap["assets/dolphin_rf_model_breath.pkl"]
        PklBeach["assets/dolphin_beached_model_breath.pkl"]
    end

    UIUpload -->|"Archivo + regime"| Router
    Router --> Preproc
    Preproc -->|"regime = captive"| DetCap
    Preproc -->|"regime = beached"| DetBeach
    DetCap --> Feats
    DetBeach --> Feats
    Feats --> Models
    PklCap --> Models
    PklBeach --> Models
    Models --> UIDash
    Models --> UIPlots
```

---

## Fase 2: Algoritmo y Modelo ML Especifico para Delfines Varados (Paper)

### 2.1 Auditoria e Ingesta del Excel de Delfines Varados
- Inspeccionar el Excel de delfines varados que nos indiques para verificar columnas (`Time`, `flow`, `Volume`, `Animal`, `Health`, `Body mass`, `Sex`, `File`), frecuencias reales de muestreo (`Hz` calculado por archivo, evitando el fallo de `Herzios.py`), si las respiraciones vienen continuas o pre-cortadas, y el balance de animales `Healthy` vs. `Sick` (incluyendo posibles seguimientos longitudinales).

### 2.2 Detector Adaptativo y Control de Calidad para Playa (`core/detectors/beached.py`)
En tierra, el peso corporal comprime el torax: los flujos pico caen a ~14-21 L/s (frente a 40-60 L/s en *chuffs* en agua), no siempre hay pausas largas de apnea limpia y pueden aparecer fugas en la mascara sobre el espiraculo. Crearemos `[core/detectors/beached.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/detectors/beached.py)` reutilizando `[core/preprocessing/signal.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/preprocessing/signal.py)`:
- **Correccion de linea base movil**: `detrend_flow_baseline(..., method="rolling_median")` para absorber deriva termica o de viento en playa.
- **Umbrales fisiologicos de respiracion espontanea**: deteccion de inicio de fase en `0.05 L/s` (estandar de Fahlman et al., 2025), prominencia relativa adaptada a flujos bajos y `min_vol_for_midflow_l` reducido en `FahlmanMetricsConfig` para no perder `T25-75VI` en respiraciones superficiales.
- **Control de calidad automatico (`quality_flag`) por respiracion**: deteccion de posible fuga de mascara (`abs(Vi - VE) / max(Vi, VE) > 0.35`), respiraciones truncadas o deriva anomala, para mostrar advertencias clinicas al veterinario.

### 2.3 Pipeline Limpio de Entrenamiento y Validacion para el Articulo (`core/models/training.py`)
Crearemos un pipeline de entrenamiento reproducible en `[core/models/training.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/models/training.py)` y el script experimental `[trials/train_and_validate_beached.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/trials/train_and_validate_beached.py)` siguiendo la misma arquitectura de 88 variables de `[core/features/fahlman.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/features/fahlman.py)`, pero corrigiendo las limitaciones del script antiguo `dolphin_rf_all_metrics.py`:
- **Agrupacion estricta sin mezclar sesiones**: agrupar por `(Espirometria_ID, Respiracion_ID)` y dividir entrenamiento/validacion estrictamente por `Animal` (`LeaveOneGroupOut` — protocolo LOAO de Fahlman et al., 2025 — y `StratifiedGroupKFold`), garantizando **cero fuga de datos entre delfines**.
- **Medianas de entrenamiento guardadas en el `.pkl`**: serializar `feature_medians` reales del conjunto de entrenamiento dentro de `[assets/dolphin_beached_model_breath.pkl](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/assets/dolphin_beached_model_breath.pkl)` para que `[core/models/inference.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/models/inference.py)` impute valores faltantes de forma exacta e invariante al lote.
- **Benchmark cientifico directo para tu *paper***: comparar en validacion cruzada LOAO por animal:
  1. La ecuacion logistica publicada por Fahlman et al. (2025) para varados (`PEF`, `T75-25VE`, `Rdec-ef`, `Vpif`, corte `0.480`).
  2. Nuestro `RandomForestClassifier` con seleccion `SelectKBest` sobre las 88 variables (y variante con metricas normalizadas por masa corporal `VE/kg`, `Vi/kg`, `PEF/kg` para evaluar si aporta mejora en animales jovenes vs. adultos).
  - Se exportaran tablas listas para publicacion en `trials/outputs/` con *Accuracy*, *Balanced Accuracy*, *Sensibilidad (`Sick`)*, *Especificidad (`Healthy`)*, *True Skill Statistic (TSS)*, *ROC-AUC*, *Brier Score* e importancia de variables.

### 2.4 Enrutado Multi-Regimen en `core/models/inference.py`
- Ampliar `[core/models/inference.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/core/models/inference.py)` con un registro `ModelRegistry` o parametro `regime: Literal["captive", "beached"]` que seleccione automaticamente el detector y el modelo `.pkl` correspondiente (`dolphin_rf_model_breath.pkl` para cautividad/agua y `dolphin_beached_model_breath.pkl` para varamiento/playa), incluyendo ademas el indice logistico de Fahlman (2025) como referencia clinica complementaria en modo `beached`.

---

## Fase 3: Migracion Web a FastAPI + React (TypeScript)

### 3.1 Backend API Ligero (`backend/`)
Crear una API limpia en FastAPI que delegue toda la logica cientifica en `core/`:
- `[backend/main.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/backend/main.py)` y `[backend/routes/analysis.py](c:/Users/livia/Delfin-Feliz/Dolphin-Health-Analyzer/backend/routes/analysis.py)`:
  - `GET /api/models/status`: verifica que ambos modelos (`captive` y `beached`) estan cargados y devuelve sus metricas de validacion.
  - `POST /api/analyze`: recibe el archivo Excel/CSV (`UploadFile`) y `regime` (`"captive"` o `"beached"`). Detecta automaticamente si el archivo es crudo o ya tiene `Respiracion_ID`, ejecuta segmentacion + metricas de Fahlman + 88 features + prediccion y devuelve JSON estructurado con:
    - Resumen KPI global.
    - Tabla por **Sesion (`session_records` / `Espirometria_ID`)**.
    - Tabla por **Delfin (`animal_records`, incluyendo bandera `Mixed_Sessions`)**.
    - Tabla **Respiracion a Respiracion (`breath_records` + metricas clave `PEF`, `PIF`, `VE`, `Vi`, `T75-25VE`, `Rdec-ef`, `Vpif` + `quality_flag`)**.
    - Curvas Flujo-Tiempo, Volumen-Tiempo y Bucle Flujo-Volumen pre-diezmadas (preservando picos reales) para visualizacion fluida incluso en grabaciones de `2000 Hz`.
  - `GET /api/export/{session_id}`: genera y descarga el Excel completo con todas las hojas de senal procesada, metricas de Fahlman y diagnosticos.

### 3.2 Frontend Clinico en React + Vite + TypeScript (`frontend/`)
Disenar una interfaz rapida, clara y pensada para uso veterinario real:
- **Flujo principal en dos pasos**:
  1. Selector visual del estado del animal: **En agua / Cautividad** vs. **Varado / En playa** (con breve nota clinica del protocolo activo).
  2. Zona de carga drag-and-drop para archivos `.xlsx` / `.csv` (soportando archivos crudos del espirometro o ya segmentados).
- **Panel de resultados clinicos**:
  - Tarjetas resumen (total sesiones, delfines evaluados, sanos vs. enfermos, avisos de calidad de mascara o sesiones mixtas).
  - Pestanas para inspeccionar resultados **Por Sesion (`Espirometria_ID`)**, **Por Delfin** y **Por Respiracion**, con filtros y busqueda instantanea.
- ** Explorador interactivo de curvas respiratorias**:
  - Al seleccionar cualquier sesion o respiracion, visualizacion sincronizada de **Flujo vs. Tiempo (`L/s`)**, **Volumen vs. Tiempo (`L`)** y **Bucle Flujo-Volumen** (como en la practica neumologica y el prototipo Streamlit, pero interactivo), resaltando inicio/fin de respiracion, cambio espiracion-inspiracion y picos `PEF`/`PIF`.
- **Descarga directa de informes Excel** completos para archivo veterinario o investigacion.

### 3.3 Pruebas Integrales y Limpieza de Legacy Reflex
- Tests de integracion de la API FastAPI (`tests/test_api.py` con `TestClient` probando subida tanto en modo `captive` como `beached`).
- Verificacion visual en navegador del flujo completo de un veterinario.
- Retirada limpia de la capa antigua de Reflex (`app/`, `rxconfig.py`) dejando `core/`, `backend/`, `frontend/`, `tests/` y `trials/` perfectamente organizados.