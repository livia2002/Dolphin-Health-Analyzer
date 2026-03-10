# Dolphin Spirometry Analysis Web App

## Phase 1: Refactor to Excel Upload + Pre-loaded Model ✅
- [x] Replace PDF upload with Excel (.xlsx) upload using rx.upload
- [x] Remove ML model upload UI (model is pre-bundled in assets/dolphin_rf_model_breath.pkl)
- [x] Load the bundled model at startup (model, label_encoder, feature_columns, selected_features, selector)
- [x] Implement prepare_breath_data() to process uploaded Excel (group by Respiracion_ID, compute 88 features)
- [x] Run predictions through the model pipeline: feature extraction → feature selection → predict → majority vote per animal

## Phase 2: Results Dashboard & Animal Summary ✅
- [x] Show per-animal summary table
- [x] Show per-breath detail table
- [x] Summary stats cards
- [x] Color-coded status badges and visual indicators

## Phase 3: CSV Export & Polish ✅
- [x] CSV upload and download support
- [x] Loading/processing states and error handling
- [x] Final UI polish

## Phase 4: Pie Chart, EDA Charts & Progress Bar
- [ ] Add a pie chart showing healthy vs sick dolphin distribution (using rx.recharts)
- [ ] Add EDA charts: bar chart of breath counts per dolphin, box/bar chart of average confidence per dolphin, bar chart of probability distributions per animal
- [ ] Add a volume/flow statistics chart per dolphin (mean volume, mean flow as grouped bars)
- [ ] Add animated progress bar during CSV processing/predictions with status text
- [ ] Integrate all charts into a visually cohesive analytics section below the summary stats

## Phase 5: Layout Polish & Responsive Design
- [ ] Organize charts in a clean grid layout with cards
- [ ] Add section headers and chart descriptions
- [ ] Ensure responsive design for all chart sections
- [ ] Final visual refinements and empty state handling for charts
