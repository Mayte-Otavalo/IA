"""RetenTel AI: portal de retención de clientes. Punto de entrada.

Ejecutar desde esta carpeta:  streamlit run app.py
"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from urllib.parse import quote

import streamlit as st
from PIL import Image

import components as c
import core

HERE = Path(__file__).resolve().parent
BG_IMAGE = HERE / "imagen de fondo.png"
log = logging.getLogger("retentel")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)


@st.cache_resource(show_spinner=False)
def hero_data_uri() -> str:
    """Carga 'imagen de fondo.png' optimizada en JPEG base64 (o hero.svg como respaldo)."""
    if BG_IMAGE.exists():
        with Image.open(BG_IMAGE) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((1440, 900), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    hero = quote((HERE / "static" / "hero.svg").read_text(encoding="utf-8"))
    return f"data:image/svg+xml;charset=utf-8,{hero}"


for _opt, _val in (
    ("theme.base", "light"),
    ("theme.primaryColor", "#0A72EF"),
    ("theme.backgroundColor", "#FFFFFF"),
    ("theme.secondaryBackgroundColor", "#F6F9FC"),
    ("theme.textColor", "#0B5ED7"),
    ("theme.dataframeHeaderBackgroundColor", "#EEF5FC"),
    ("theme.dataframeHeaderTextColor", "#0B5ED7"),
    ("theme.dataframeBorderColor", "#DCE7F3"),
):
    try:
        st._config.set_option(_opt, _val)
    except Exception:  # noqa: BLE001
        pass

st.set_page_config(
    page_title="RetenTel AI · Retención de clientes",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"About": "RetenTel AI: riesgo de abandono por cliente, con explicación y acciones sugeridas."},
)

css = (HERE / "static" / "style.css").read_text(encoding="utf-8")
st.markdown(
    '<style>\n'
    '@import url("https://fonts.googleapis.com/css2?family=Rethink+Sans:ital,wght@0,400..800;1,400..800&display=swap");\n'
    f':root{{--hero-img:url("{hero_data_uri()}")}}\n'
    f'{css}\n'
    '</style>',
    unsafe_allow_html=True,
)
st.session_state.setdefault("alert", core.ALERT_DEFAULT)

# Comprobación de arranque: sin estos archivos ninguna página puede funcionar.
missing_files = core.missing_assets()
if missing_files:
    log.error("Faltan archivos del portal: %s", missing_files)
    c.fatal_panel(
        "Faltan archivos del portal",
        "No se encontraron: " + ", ".join(missing_files) + ". Vuelva a copiar la carpeta assets/ desde el notebook "
        "(champion_pipeline.joblib y metadata.json) y recargue la página.",
    )
    st.stop()

c.shell()

pages = [
    st.Page("views/inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page("views/analizar.py", title="Analizar cliente", icon=":material/person_search:"),
    st.Page("views/cartera.py", title="Cartera", icon=":material/table_rows:"),
    st.Page("views/campana.py", title="Campaña", icon=":material/campaign:"),
    st.Page("views/calidad.py", title="Calidad del modelo", icon=":material/fact_check:"),
    st.Page("views/sistema.py", title="Sistema", icon=":material/info:"),
]

try:
    st.navigation(pages, position="top").run()
except Exception:  # noqa: BLE001 - los saltos de página y st.stop no son Exception, así que pasan de largo
    log.exception("Error no controlado en una página")
    c.fatal_panel(
        "Algo salió mal en esta página",
        "El problema quedó registrado. Recargue la página; si se repite con el mismo archivo o los mismos datos, "
        "avise al equipo técnico con la hora del error.",
    )
c.footer()
