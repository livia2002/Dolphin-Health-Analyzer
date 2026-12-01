import reflex as rx

_COLOR_STYLES: dict[str, tuple[str, str]] = {
    "blue": ("text-blue-600", "bg-blue-50"),
    "emerald": ("text-emerald-600", "bg-emerald-50"),
    "rose": ("text-rose-600", "bg-rose-50"),
    "teal": ("text-teal-600", "bg-teal-50"),
}


def status_badge(status: str) -> rx.Component:
    return rx.el.span(
        status,
        class_name=rx.cond(
            status == "Healthy",
            "px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-700 w-fit",
            "px-3 py-1 rounded-full text-xs font-bold bg-rose-100 text-rose-700 w-fit",
        ),
    )


def stat_card(label: str, value: rx.Var, icon: str, color: str) -> rx.Component:
    icon_cls, bg_cls = _COLOR_STYLES.get(color, ("text-slate-600", "bg-slate-50"))
    return rx.el.div(
        rx.el.div(
            rx.icon(icon, class_name=f"h-6 w-6 {icon_cls}"),
            class_name=f"p-3 rounded-xl {bg_cls} mb-4 w-fit",
        ),
        rx.el.p(label, class_name="text-sm font-medium text-slate-500"),
        rx.el.h3(value, class_name="text-2xl font-bold text-slate-900"),
        class_name="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm flex-1 min-w-[200px]",
    )


def upload_box(
    id: str, title: str, subtitle: str, accept: dict, on_click: rx.event.EventType
) -> rx.Component:
    return rx.el.div(
        rx.upload.root(
            rx.el.div(
                rx.icon("cloud-upload", class_name="h-10 w-10 text-teal-500 mb-3"),
                rx.el.p(title, class_name="text-sm font-semibold text-slate-700"),
                rx.el.p(subtitle, class_name="text-xs text-slate-400 mt-1"),
                class_name="flex flex-col items-center justify-center py-10",
            ),
            id=id,
            accept=accept,
            max_files=1,
            class_name="w-full border-2 border-dashed border-slate-200 rounded-2xl bg-slate-50 hover:bg-teal-50 hover:border-teal-200 transition-all cursor-pointer",
        ),
        rx.el.div(
            rx.foreach(
                rx.selected_files(id),
                lambda file: rx.el.div(
                    rx.icon("file-spreadsheet", class_name="h-4 w-4 text-teal-600"),
                    rx.el.span(
                        file, class_name="text-xs font-medium truncate max-w-[240px]"
                    ),
                    class_name="flex items-center gap-2 mt-3 p-2 bg-white border border-teal-100 rounded-lg shadow-sm",
                ),
            ),
            class_name="flex flex-wrap gap-2",
        ),
        rx.el.button(
            "Upload & Process",
            on_click=on_click,
            class_name="mt-4 w-full py-2.5 bg-teal-600 text-white rounded-xl font-semibold hover:bg-teal-700 shadow-md hover:shadow-lg transition-all text-sm",
        ),
        class_name="flex-1 min-w-[300px]",
    )
