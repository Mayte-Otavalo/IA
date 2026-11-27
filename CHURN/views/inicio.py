"""Inicio: la promesa sobre la montaña, el producto con datos reales, dos destinos y la verificación del modelo."""
import pandas as pd
import streamlit as st

import components as c
import core
import plans

X, y, p = core.holdout()
alert = c.alert_threshold()
m = core.metrics_at(y, p, alert)
cost = c.costs()


@st.cache_data(show_spinner=False)
def sample_scored(threshold: float) -> pd.DataFrame:
    return core.score_portfolio(pd.read_csv(core.SAMPLE_PATH), threshold)


@st.cache_data(show_spinner=False)
def sample_features() -> pd.DataFrame:
    return core.prepare_portfolio(pd.read_csv(core.SAMPLE_PATH)).reset_index(drop=True)[core.model_features()]


scored = sample_scored(alert)
top = scored.head(5)[["Cliente", "Probabilidad", "Palanca principal"]].rename(columns={"Palanca principal": "palanca"})
n_alto = int((scored["Nivel"] == "Alto").sum())
BUDGET = 1500
campaign = plans.campaign_at(
    plans.campaign_curve(c.cached_portfolio_plans(sample_features(), cost["support"], cost["security"], cost["contact"]), "valor"),
    BUDGET,
)

with st.container(key="hero"):
    copy_col, product_col = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with copy_col:
        st.html(
            '<div class="hero">'
            '<span class="hero-kicker"><i></i>RETENTEL AI · BESPOKE RETENTION INTELLIGENCE</span>'
            '<h1>Proteja su cartera: priorice las retenciones más rentables</h1>'
            "<p>RetenTel AI estima el riesgo de abandono de cada cliente, simula su ciclo de vida y diseña el plan de retención personalizado que mayor valor neto protege.</p>"
            "</div>"
        )
        with st.container(key="hero_cta", horizontal=True):
            with st.container(key="cta_main"):
                st.page_link(c.P_ANALIZAR, label="Analizar un cliente")
            with st.container(key="cta_alt"):
                st.page_link(c.P_CARTERA, label="Revisar la cartera")
        st.html(
            '<div class="hero-pillars">'
            f'<div><b>{c.num(len(core.load_reference()))}</b><span>Clientes en historial base</span></div>'
            f'<div><b>{len(core.model_features())}</b><span>Variables predictivas</span></div>'
            f'<div><b>{c.num(campaign["clientes"])}</b><span>Planes óptimos en campaña</span></div>'
            '</div>'
        )
    with product_col:
        st.html(c.preview_card(top, alert, len(scored)))

st.html('<div style="height:18px"></div>' + c.strip([
    ("Muestra activa", f"{c.num(len(scored))} clientes", "Evaluación instantánea en memoria"),
    ("En riesgo alto", f"{c.num(n_alto)} clientes", f"Superan el umbral de {alert:.0%}", "alto"),
    ("Valor retenido en campaña", c.usd(campaign["valor"]), f"Presupuesto base de {c.usd(BUDGET)}", "bajo"),
    ("Precisión discriminativa", f"AUC {c.num(m['auc'], 3)}", f"Validado en {c.num(len(y))} casos reales"),
]))

st.html(
    '<div class="sec-head">'
    '<div><span class="eyebrow">ARQUITECTURA DE DECISIÓN</span>'
    '<div class="sec-title">De la lista a la decisión ejecutiva</div></div>'
    '<p>Tres módulos integrados para diagnosticar cuentas individuales, priorizar carteras completas y ejecutar campañas automatizadas por correo.</p>'
    '</div>'
)
col_a, left, right = st.columns(3, gap="medium")
with col_a:
    top_risk_pct = float(scored["Probabilidad"].max()) if len(scored) else 0.0
    c.tile(
        "analizar", "Diagnóstico de cliente",
        "Inspeccione el perfil individual, simule su curva de abandono a 72 meses y compare planes óptimos.",
        f'<div class="tile-fig">{top_risk_pct:.0%}<small>riesgo máximo en muestra</small></div>',
        c.P_ANALIZAR, "Analizar un cliente  →",
    )
with left:
    c.tile(
        "cartera", "Cartera de clientes",
        "Cargue un CSV, ordene a sus clientes por riesgo y descargue la lista de contacto priorizada.",
        f'<div class="tile-fig">{n_alto} de {len(scored)}<small>en riesgo alto</small></div>',
        c.P_CARTERA, "Abrir la cartera  →",
    )
with right:
    c.tile(
        "campana", "Campaña y agente",
        "Con un presupuesto dado, elige a quién contactar y envía por correo la propuesta personalizada.",
        f'<div class="tile-fig">{c.usd(campaign["valor"])}<small>con {c.usd(BUDGET)} de presupuesto</small></div>',
        c.P_CAMPANA, "Planificar una campaña  →",
    )

with st.container(key="band"):
    st.html(
        '<div class="band-grid"><div><span class="eyebrow">AUDITORÍA Y CALIBRACIÓN</span>'
        '<h2>Un modelo que se puede verificar</h2>'
        f"<p>Recalculado en vivo sobre {c.num(len(y))} clientes de prueba que nunca se usaron para entrenar.</p></div>"
        f'<div class="band-num"><b>{m["recall"]:.0%}</b><span>de quienes se van, detectados</span></div>'
        f'<div class="band-num"><b>{m["precision"]:.0%}</b><span>de las alertas son reales</span></div>'
        f'<div class="band-num"><b>{c.num(m["auc"], 2)}</b><span>ROC AUC en prueba</span></div></div>'
    )
    st.page_link(c.P_CALIDAD, label="Ver la calidad del modelo  →")

with st.container(key="sistema_link"):
    st.page_link(c.P_SISTEMA, label="Información del sistema y trazabilidad  →")
