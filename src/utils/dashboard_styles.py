"""
Shared Dash UI styles for Ground-Insight dashboards.

Matches the Statistical Analysis / EVA suite look:
Arial font, #2c3e50 text, #3498db primary accent, light table rows.
"""

FONT_FAMILY = "Arial, sans-serif"

COLORS = {
    "background": "#ffffff",
    "text": "#2c3e50",
    "text_muted": "#34495e",
    "text_hint": "#7f8c8d",
    "primary": "#3498db",
    "primary_dark": "#2980b9",
    "success": "#27ae60",
    "warning": "#e67e22",
    "danger": "#c0392b",
    "light": "#f8f9fa",
    "border": "#dee2e6",
    "shadow": "rgba(0,0,0,0.05)",
    # Extra keys used by EVA / POT (same palette, not a second theme)
    "secondary": "#7f8c8d",
    "info": "#3498db",
    "dark": "#2c3e50",
    "hover": "#eaf2f8",
    "grid": "rgb(222, 226, 230)",
    "confidence": "rgba(52, 152, 219, 0.2)",
}

styles = {
    "container": {
        "margin": "20px auto",
        "padding": "20px",
        "backgroundColor": COLORS["background"],
        "borderRadius": "10px",
        "boxShadow": f"0 2px 4px {COLORS['shadow']}",
        "maxWidth": "1400px",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    },
    "title": {
        "textAlign": "center",
        "color": COLORS["text"],
        "marginBottom": "30px",
        "fontSize": "32px",
        "fontWeight": "bold",
        "fontFamily": FONT_FAMILY,
    },
    "section_heading": {
        "marginBottom": "20px",
        "color": COLORS["text"],
        "fontFamily": FONT_FAMILY,
    },
    "dropdown_label": {
        "fontSize": "16px",
        "fontWeight": "bold",
        "color": COLORS["text"],
        "marginBottom": "5px",
        "fontFamily": FONT_FAMILY,
    },
    "dropdown_container": {
        "marginRight": "20px",
        "flex": "1",
        "minWidth": "200px",
        "fontFamily": FONT_FAMILY,
    },
    "selection_group": {
        "display": "flex",
        "flexDirection": "row",
        "alignItems": "flex-end",
        "marginBottom": "20px",
        "gap": "20px",
        "flexWrap": "wrap",
    },
    "button": {
        "backgroundColor": COLORS["primary"],
        "color": "white",
        "padding": "12px 24px",
        "border": "none",
        "borderRadius": "5px",
        "cursor": "pointer",
        "fontSize": "16px",
        "fontWeight": "bold",
        "marginTop": "20px",
        "marginBottom": "20px",
        "boxShadow": "0 2px 4px rgba(0,0,0,0.1)",
        "transition": "background-color 0.3s ease",
        "fontFamily": FONT_FAMILY,
    },
    "guide_container": {
        "backgroundColor": COLORS["background"],
        "padding": "20px",
        "borderRadius": "10px",
        "marginBottom": "20px",
        "boxShadow": f"0 2px 4px {COLORS['shadow']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    },
    "card": {
        "width": "90%",
        "margin": "20px auto",
        "padding": "20px",
        "backgroundColor": COLORS["background"],
        "borderRadius": "10px",
        "boxShadow": f"0 2px 4px {COLORS['shadow']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    },
    "table_cell": {
        "border": f"1px solid {COLORS['border']}",
        "padding": "12px",
        "verticalAlign": "top",
        "fontSize": "14px",
        "lineHeight": "1.5",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    },
    "table_header": {
        "width": "auto",
        "textAlign": "left",
        "padding": "12px",
        "backgroundColor": COLORS["light"],
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
        "fontWeight": "bold",
    },
    "banner_ok": {
        "backgroundColor": "#eafaf1",
        "color": "#1e8449",
        "padding": "12px 16px",
        "borderRadius": "8px",
        "marginBottom": "16px",
        "fontWeight": "bold",
        "textAlign": "center",
        "fontFamily": FONT_FAMILY,
    },
    "banner_warn": {
        "backgroundColor": "#fef5e7",
        "color": "#9a7b0a",
        "padding": "12px 16px",
        "borderRadius": "8px",
        "marginBottom": "16px",
        "fontWeight": "bold",
        "textAlign": "center",
        "fontFamily": FONT_FAMILY,
    },
}

# Plotly font settings used by figure builders across dashboards.
PLOTLY_FONT = dict(family=FONT_FAMILY, color=COLORS["text"])

TAB_STYLE = {
    "padding": "12px",
    "fontFamily": FONT_FAMILY,
    "color": COLORS["text"],
}
TAB_SELECTED_STYLE = {
    "padding": "12px",
    "fontFamily": FONT_FAMILY,
    "color": COLORS["text"],
    "borderTop": f"3px solid {COLORS['primary']}",
}

DASH_INDEX_STRING = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            html, body {
                height: 100%;
                margin: 0;
                padding: 0;
                background-color: #ffffff;
            }
            #react-entry-point {
                min-height: 100%;
                height: auto;
                margin: 0;
                padding: 0;
                background-color: #ffffff;
            }
            body {
                font-family: Arial, sans-serif;
                color: #2c3e50;
                background-color: #ffffff;
                min-height: 100vh;
            }
            button { font-family: Arial, sans-serif; }
            [data-radix-popper-content-wrapper] {
                z-index: 4000 !important;
            }
            .dash-dropdown-content {
                z-index: 4000 !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""


def apply_dash_theme(app):
    """Attach the suite index HTML (font / colours) to a Dash app."""
    app.index_string = DASH_INDEX_STRING
    try:
        app.server.config["PROPAGATE_EXCEPTIONS"] = False
    except Exception:
        pass
    return app


def dash_bind_host() -> str:
    """Bind address for Dash. Containers set GROUND_INSIGHT_HOST=0.0.0.0."""
    import os

    return os.environ.get("GROUND_INSIGHT_HOST", "127.0.0.1")


def _dash_port_in_use(port: int) -> bool:
    """Return True when something is already listening on the local Dash port."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def find_available_dash_port(preferred: int, attempts: int = 50) -> int:
    """Use the preferred Dash port, or the next free port if it is taken."""
    for port in range(preferred, preferred + attempts):
        if not _dash_port_in_use(port):
            return port
    raise OSError(
        f"No free Dash port found between {preferred} and {preferred + attempts - 1}."
    )


def run_dash_app(app, port: int, debug: bool = False, **kwargs) -> int:
    """Start a Dash app on a free local port and return the port used."""
    chosen = find_available_dash_port(port)
    if chosen != port:
        print(f"Port {port} is in use; using {chosen} instead.")
    app.run(debug=debug, host=dash_bind_host(), port=chosen, **kwargs)
    return chosen


def create_dash_app(name: str):
    """Standard Dash constructor used by Ground-Insight tools."""
    import dash

    app = dash.Dash(
        name,
        suppress_callback_exceptions=True,
        update_title=None,
    )
    return apply_dash_theme(app)


def guide_header_cells(col1="Measure", col2="Description", col3="Interpretation"):
    """Header labels matching Statistical Analysis / EVA interpretation tables."""
    return [
        {**styles["table_header"], "width": "20%"},
        {**styles["table_header"], "width": "40%"},
        {**styles["table_header"], "width": "40%"},
    ], [col1, col2, col3]
