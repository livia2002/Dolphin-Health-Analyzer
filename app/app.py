import reflex as rx
from app.states.state import AppState
from app.components.ui import status_badge, stat_card, upload_box

def index() -> rx.Component:
    return rx.el.main(
        rx.el.nav(
            rx.el.div(
                rx.el.div(
                    rx.icon("waves", class_name="h-8 w-8 text-teal-600"),
                    rx.el.h1(
                        "Dolphin Spirometry Analyzer",
                        class_name="text-xl font-bold text-slate-900 tracking-tight",
                    ),
                    class_name="flex items-center gap-3",
                ),
                rx.el.div(
                    rx.cond(
                        AppState.is_model_loaded,
                        rx.el.div(
                            rx.el.span(
                                class_name="h-2 w-2 rounded-full bg-emerald-500"
                            ),
                            rx.el.span(
                                "ML Core Active",
                                class_name="text-xs font-bold text-emerald-700",
                            ),
                            class_name="flex items-center gap-2 px-3 py-1 bg-emerald-50 rounded-full",
                        ),
                        rx.el.div(
                            rx.el.span(class_name="h-2 w-2 rounded-full bg-amber-500"),
                            rx.el.span(
                                "Model Offline",
                                class_name="text-xs font-bold text-amber-700",
                            ),
                            class_name="flex items-center gap-2 px-3 py-1 bg-amber-50 rounded-full",
                        ),
                    ),
                    class_name="flex items-center gap-4",
                ),
                class_name="max-w-7xl mx-auto flex justify-between items-center px-6 h-16",
            ),
            class_name="fixed top-0 w-full bg-white/80 backdrop-blur-md border-b border-slate-100 z-50",
        ),
        rx.el.div(
            rx.el.section(
                rx.el.h2(
                    "Marine Mammal Health Diagnostics",
                    class_name="text-4xl font-extrabold text-slate-900 text-center mb-4",
                ),
                rx.el.p(
                    "Upload pulmonary function test (PFT) data in Excel format to analyze dolphin lung health metrics and diagnostic probabilities.",
                    class_name="text-slate-500 text-center max-w-2xl mx-auto mb-12",
                ),
                rx.el.div(
                    upload_box(
                        id="excel_upload",
                        title="Spirometry Excel Data",
                        subtitle="Upload raw or pre-processed dolphin spirometry measurements (.xlsx, .xls)",
                        accept={
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [".xlsx"],
                            "application/vnd.ms-excel": [".xls"],
                        },
                        on_click=AppState.handle_excel_upload(
                            rx.upload_files(upload_id="excel_upload")
                        ),
                    ),
                    class_name="flex flex-col gap-8 justify-center mb-16 max-w-xl mx-auto",
                ),
                rx.cond(
                    AppState.is_processing,
                    rx.el.div(
                        rx.el.div(
                            rx.el.div(
                                class_name="h-2 bg-teal-500 rounded-full transition-all duration-500 ease-out",
                                style={"width": f"{AppState.processing_progress}%"},
                            ),
                            class_name="w-full h-2 bg-slate-100 rounded-full overflow-hidden mb-2",
                        ),
                        rx.el.p(
                            AppState.processing_status,
                            class_name="text-xs font-bold text-teal-600 text-center uppercase tracking-wider",
                        ),
                        class_name="mb-12 max-w-md mx-auto animate-pulse",
                    ),
                ),
                rx.cond(
                    AppState.total_dolphins > 0,
                    rx.el.div(
                        stat_card(
                            "Total Dolphins", AppState.total_dolphins, "users", "blue"
                        ),
                        stat_card(
                            "Healthy Count",
                            AppState.healthy_count,
                            "check-circle",
                            "emerald",
                        ),
                        stat_card(
                            "Sick Count", AppState.sick_count, "alert-circle", "rose"
                        ),
                        stat_card(
                            "Health Rate %", AppState.health_rate, "trending-up", "teal"
                        ),
                        class_name="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-8",
                    ),
                    None,
                ),
                rx.cond(
                    AppState.total_dolphins > 0,
                    rx.el.div(
                        rx.el.h2(
                            "Analytics & Insights",
                            class_name="text-xl font-bold text-slate-900 mb-8 mt-12",
                        ),
                        rx.el.div(
                            rx.el.div(
                                rx.el.h3(
                                    "Health Distribution",
                                    class_name="text-sm font-bold text-slate-500 mb-4",
                                ),
                                rx.recharts.pie_chart(
                                    rx.recharts.graphing_tooltip(separator=": "),
                                    rx.recharts.pie(
                                        data=AppState.pie_chart_data,
                                        data_key="value",
                                        name_key="name",
                                        cx="50%",
                                        cy="50%",
                                        inner_radius="50%",
                                        outer_radius="80%",
                                        label=True,
                                        stroke="#fff",
                                        stroke_width=2,
                                        is_animation_active=True,
                                    ),
                                    width="100%",
                                    height=300,
                                ),
                                rx.el.div(
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#10b981]"
                                        ),
                                        rx.el.span(
                                            "Healthy",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#f43f5e]"
                                        ),
                                        rx.el.span(
                                            "Sick",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    class_name="flex justify-center gap-6 mt-4",
                                ),
                                class_name="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm",
                            ),
                            rx.el.div(
                                rx.el.h3(
                                    "Breath Predictions per Dolphin",
                                    class_name="text-sm font-bold text-slate-500 mb-4",
                                ),
                                rx.recharts.bar_chart(
                                    rx.recharts.graphing_tooltip(),
                                    rx.recharts.x_axis(
                                        data_key="Animal", class_name="text-[10px]"
                                    ),
                                    rx.recharts.y_axis(class_name="text-[10px]"),
                                    rx.recharts.bar(
                                        data_key="Healthy", fill="#10b981", stack_id="a"
                                    ),
                                    rx.recharts.bar(
                                        data_key="Sick", fill="#f43f5e", stack_id="a"
                                    ),
                                    data=AppState.breath_count_chart_data,
                                    width="100%",
                                    height=300,
                                ),
                                rx.el.div(
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#10b981]"
                                        ),
                                        rx.el.span(
                                            "Healthy",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#f43f5e]"
                                        ),
                                        rx.el.span(
                                            "Sick",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    class_name="flex justify-center gap-6 mt-4",
                                ),
                                class_name="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm",
                            ),
                            rx.el.div(
                                rx.el.h3(
                                    "Prediction Confidence by Dolphin",
                                    class_name="text-sm font-bold text-slate-500 mb-4",
                                ),
                                rx.recharts.bar_chart(
                                    rx.recharts.graphing_tooltip(),
                                    rx.recharts.x_axis(
                                        data_key="Animal", class_name="text-[10px]"
                                    ),
                                    rx.recharts.y_axis(class_name="text-[10px]"),
                                    rx.recharts.bar(
                                        data_key="Confidence", fill="#0d9488"
                                    ),
                                    data=AppState.confidence_chart_data,
                                    width="100%",
                                    height=300,
                                ),
                                class_name="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm",
                            ),
                            rx.el.div(
                                rx.el.h3(
                                    "Health Probability by Dolphin",
                                    class_name="text-sm font-bold text-slate-500 mb-4",
                                ),
                                rx.recharts.bar_chart(
                                    rx.recharts.graphing_tooltip(),
                                    rx.recharts.x_axis(
                                        data_key="Animal", class_name="text-[10px]"
                                    ),
                                    rx.recharts.y_axis(class_name="text-[10px]"),
                                    rx.recharts.bar(
                                        data_key="Prob_Healthy", fill="#10b981"
                                    ),
                                    rx.recharts.bar(
                                        data_key="Prob_Sick", fill="#f43f5e"
                                    ),
                                    data=AppState.probability_chart_data,
                                    width="100%",
                                    height=300,
                                ),
                                rx.el.div(
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#10b981]"
                                        ),
                                        rx.el.span(
                                            "Prob Healthy",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    rx.el.div(
                                        rx.el.div(
                                            class_name="size-3 rounded-full bg-[#f43f5e]"
                                        ),
                                        rx.el.span(
                                            "Prob Sick",
                                            class_name="text-xs font-medium text-slate-600",
                                        ),
                                        class_name="flex items-center gap-2",
                                    ),
                                    class_name="flex justify-center gap-6 mt-4",
                                ),
                                class_name="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm",
                            ),
                            class_name="grid grid-cols-1 md:grid-cols-2 gap-6 mb-16",
                        ),
                    ),
                ),
                rx.el.div(
                    rx.el.div(
                        rx.el.h3(
                            "Diagnostic Results",
                            class_name="text-lg font-bold text-slate-900",
                        ),
                        rx.el.div(
                            rx.cond(
                                AppState.show_unprocessed_download,
                                rx.el.button(
                                    rx.icon("file-down", class_name="h-4 w-4"),
                                    "Download Breath Extraction Workbook",
                                    on_click=AppState.download_unprocessed_report,
                                    class_name="flex items-center gap-2 px-4 py-2 bg-indigo-600 text-white rounded-lg text-sm font-semibold hover:bg-indigo-700 transition-colors",
                                ),
                                None,
                            ),
                            rx.el.button(
                                rx.icon("download", class_name="h-4 w-4"),
                                "Export Excel Report",
                                on_click=AppState.download_results,
                                disabled=AppState.total_dolphins == 0,
                                class_name="flex items-center gap-2 px-4 py-2 bg-slate-900 text-white rounded-lg text-sm font-semibold hover:bg-slate-800 transition-colors disabled:opacity-50 disabled:cursor-not-allowed",
                            ),
                            class_name="flex items-center gap-3",
                        ),
                        class_name="flex justify-between items-center mb-6",
                    ),
                    rx.cond(
                        AppState.total_dolphins > 0,
                        rx.el.div(
                            rx.el.div(
                                rx.el.h3(
                                    "Animal Summary",
                                    class_name="text-lg font-bold text-slate-900 mb-4",
                                ),
                                rx.el.div(
                                    rx.el.table(
                                        rx.el.thead(
                                            rx.el.tr(
                                                rx.el.th(
                                                    "Animal",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                                rx.el.th(
                                                    "Sex",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                                rx.el.th(
                                                    "Body Mass",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                                rx.el.th(
                                                    "Breaths (H/S)",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                                rx.el.th(
                                                    "Confidence",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                                rx.el.th(
                                                    "Health",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider",
                                                ),
                                            ),
                                            class_name="bg-slate-50 border-b border-slate-100",
                                        ),
                                        rx.el.tbody(
                                            rx.foreach(
                                                AppState.animal_results,
                                                lambda a: rx.el.tr(
                                                    rx.el.td(
                                                        a["Animal"],
                                                        class_name="px-6 py-4 text-sm font-medium text-slate-900",
                                                    ),
                                                    rx.el.td(
                                                        a["Sex"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        a["Body_mass"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        a["Breaths_Summary"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        a["Confidence"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        status_badge(
                                                            a["Predicted_Health"]
                                                        ),
                                                        class_name="px-6 py-4",
                                                    ),
                                                    class_name="hover:bg-slate-50 transition-colors border-b border-slate-50",
                                                ),
                                            )
                                        ),
                                        class_name="w-full table-auto",
                                    ),
                                    class_name="bg-white rounded-2xl border border-slate-100 overflow-hidden shadow-sm mb-8",
                                ),
                            ),
                            rx.el.div(
                                rx.el.h3(
                                    "Breath-Level Detail",
                                    class_name="text-lg font-bold text-slate-900 mb-4",
                                ),
                                rx.el.div(
                                    rx.el.table(
                                        rx.el.thead(
                                            rx.el.tr(
                                                rx.el.th(
                                                    "Breath ID",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "Animal",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "Recording",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "Health",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "H-Prob",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "S-Prob",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                                rx.el.th(
                                                    "Confidence",
                                                    class_name="px-6 py-4 text-left text-xs font-bold text-slate-400 uppercase tracking-wider sticky top-0 bg-slate-50",
                                                ),
                                            ),
                                            class_name="border-b border-slate-100 z-10",
                                        ),
                                        rx.el.tbody(
                                            rx.foreach(
                                                AppState.breath_results,
                                                lambda b: rx.el.tr(
                                                    rx.el.td(
                                                        b["Breath_UID"],
                                                        class_name="px-6 py-4 text-sm font-medium text-slate-900 whitespace-nowrap",
                                                    ),
                                                    rx.el.td(
                                                        b["Animal"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        b["File"],
                                                        class_name="px-6 py-4 text-xs text-slate-500 max-w-[220px] truncate",
                                                    ),
                                                    rx.el.td(
                                                        status_badge(
                                                            b["Predicted_Health"]
                                                        ),
                                                        class_name="px-6 py-4",
                                                    ),
                                                    rx.el.td(
                                                        b["Probability_Healthy"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        b["Probability_Sick"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    rx.el.td(
                                                        b["Confidence"],
                                                        class_name="px-6 py-4 text-sm text-slate-600",
                                                    ),
                                                    class_name="hover:bg-slate-50 transition-colors border-b border-slate-50",
                                                ),
                                            )
                                        ),
                                        class_name="w-full table-auto relative",
                                    ),
                                    class_name="bg-white rounded-2xl border border-slate-100 shadow-sm max-h-[500px] overflow-y-auto block",
                                ),
                            ),
                            class_name="w-full",
                        ),
                        rx.el.div(
                            rx.icon(
                                "file-search",
                                class_name="h-12 w-12 text-slate-200 mb-4",
                            ),
                            rx.el.p(
                                "No data analyzed yet",
                                class_name="text-slate-400 font-medium",
                            ),
                            rx.el.p(
                                "Upload a spirometry Excel workbook (.xlsx / .xls) to begin the analysis",
                                class_name="text-slate-300 text-sm",
                            ),
                            class_name="flex flex-col items-center justify-center py-20 bg-white border border-dashed border-slate-200 rounded-2xl",
                        ),
                    ),
                    class_name="w-full",
                ),
                class_name="max-w-5xl mx-auto py-32 px-6",
            ),
            class_name="min-h-screen bg-gradient-to-b from-slate-50 to-cyan-50",
        ),
        class_name="font-['Inter']",
    )


app = rx.App(
    theme=rx.theme(appearance="light"),
    head_components=[
        rx.el.link(rel="preconnect", href="https://fonts.googleapis.com"),
        rx.el.link(rel="preconnect", href="https://fonts.gstatic.com", cross_origin=""),
        rx.el.link(
            href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap",
            rel="stylesheet",
        ),
    ],
)
app.add_page(index, route="/", on_load=AppState.check_model_status)