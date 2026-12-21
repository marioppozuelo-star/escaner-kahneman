"""
Copiloto anti-pánico · versión educativa (v1)

Lee los archivos de datos de tu repositorio de GitHub (solo lectura) y traduce
cada caso a 4 bloques para principiantes. No modifica ningún script del repo.
"""
from __future__ import annotations

import io
import json
import math
import os

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Copiloto anti-pánico", page_icon="🧭", layout="wide")

# ============================================================
# CONSTANTES
# ============================================================

AVISO_LEGAL = (
    "⚠️ **Herramienta informativa y educativa. No es asesoramiento financiero** ni una "
    "recomendación personalizada de inversión. Los datos proceden de un experimento personal "
    "con muy pocas observaciones y pueden contener errores. La rentabilidad pasada no garantiza "
    "resultados futuros y cualquier inversión conlleva riesgo de pérdida de capital."
)

ARCHIVOS_CSV = ["alertas.csv", "alertas_impulso.csv", "salidas_notificadas.csv"]
ARCHIVOS_JSONL = ["veredictos_ia.jsonl", "veredictos_impulso.jsonl"]

# Los parámetros de disciplina replican los de vigilar_salidas.py.
# Si algún día los cambias allí, actualízalos aquí también.
BOTS = {
    "panico": {
        "corto": "Caída brusca",
        "etiqueta": "Caída brusca (rebote a 5-20 sesiones)",
        "csv": "alertas.csv",
        "jsonl": "veredictos_ia.jsonl",
        "tag": "BOT1_PANICO",
        "nombre_salida": "Bot 1 (Pánico)",
        "tp": 8.0,
        "sl": -5.0,
        "max_sesiones": 10,
        "horizontes": [5, 10, 20],
        "score": "kahneman_score",
        "col_ok": "rebotes_ok_5y",
        "col_tasa": "tasa_rebote_10d",
        "col_ret": "retorno_medio_10d",
        "col_alpha": "alpha_medio_10d",
        "hor_hist": 10,
        "texto_hist": "estaba más alto 10 sesiones después (rebotó)",
    },
    "impulso": {
        "corto": "Impulso rápido",
        "etiqueta": "Impulso rápido (1-5 sesiones)",
        "csv": "alertas_impulso.csv",
        "jsonl": "veredictos_impulso.jsonl",
        "tag": "BOT2_IMPULSO",
        "nombre_salida": "Bot 2 (Impulso)",
        "tp": 6.0,
        "sl": -4.0,
        "max_sesiones": 5,
        "horizontes": [1, 3, 5],
        "score": "impulso_score",
        "col_ok": "cont_ok_5y",
        "col_tasa": "tasa_cont_5d",
        "col_ret": "retorno_medio_5d",
        "col_alpha": "alpha_medio_5d",
        "hor_hist": 5,
        "texto_hist": "seguía más alto 5 sesiones después (continuó)",
    },
}

ESTADOS = {
    "COMPRAR_IA": "✅ Pasó el filtro de la IA",
    "DESCARTADA_IA": "⛔ No pasó el filtro de la IA",
    "ALERTA": "🕓 Sin veredicto de la IA",
}

DECISION_TXT = {
    "COMPRAR": "🟢 Contexto aparentemente favorable",
    "DESCARTAR": "🔴 Contexto de precaución",
}

TIPO_TXT = {
    "TEMPORAL": "Ruido o pánico pasajero",
    "ESTRUCTURAL": "Posible daño real en el negocio",
    "INCIERTO": "No está claro",
    "FUNDAMENTAL_NUEVO": "Hay un hecho nuevo y real detrás",
    "HUMO_O_REBOTE": "Rumor o rebote técnico",
}


# ============================================================
# UTILIDADES
# ============================================================

def num(x):
    """Devuelve float o None (vacíos, NaN y textos raros -> None)."""
    try:
        if x is None:
            return None
        if isinstance(x, str) and x.strip() == "":
            return None
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def es_verdadero(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "1.0", "yes", "si", "sí")


def pct(v, signo=True, dec=2) -> str:
    if v is None:
        return "—"
    return f"{v:+.{dec}f}%" if signo else f"{v:.{dec}f}%"


def grupo_filtro(estado: str) -> str:
    return ESTADOS.get(estado, "🕓 Sin veredicto de la IA")


# ============================================================
# CARGA DE DATOS (GitHub raw o archivos locales) CON CACHÉ
# ============================================================

def leer_config_inicial() -> dict:
    cfg = {"repo": "", "branch": "main", "carpeta": "", "token": ""}
    try:
        cfg["repo"] = str(st.secrets.get("GITHUB_REPO", "")).strip()
        cfg["branch"] = str(st.secrets.get("GITHUB_BRANCH", "main")).strip() or "main"
        cfg["carpeta"] = str(st.secrets.get("GITHUB_FOLDER", "")).strip()
        cfg["token"] = str(st.secrets.get("GITHUB_TOKEN", "")).strip()
    except Exception:
        pass  # sin secrets.toml: se usan los valores por defecto
    return cfg


@st.cache_data(ttl=600, show_spinner=False)
def descargar_texto(repo: str, branch: str, ruta: str, token: str):
    url = f"https://raw.githubusercontent.com/{repo}/{branch}/{ruta}"
    headers = {"Authorization": f"token {token}"} if token else {}
    resp = requests.get(url, headers=headers, timeout=20)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.text


def leer_texto(nombre: str, repo: str, branch: str, carpeta: str, token: str):
    if repo:
        carpeta = carpeta.strip("/")
        ruta = f"{carpeta}/{nombre}" if carpeta else nombre
        return descargar_texto(repo, branch, ruta, token)
    if os.path.exists(nombre):
        with open(nombre, "r", encoding="utf-8") as f:
            return f.read()
    return None


@st.cache_data(ttl=600, show_spinner="Cargando datos del repositorio…")
def cargar_datos(repo: str, branch: str, carpeta: str, token: str):
    datos: dict = {}
    avisos: list[str] = []
    for nombre in ARCHIVOS_CSV + ARCHIVOS_JSONL:
        es_csv = nombre.endswith(".csv")
        vacio = pd.DataFrame() if es_csv else []
        try:
            texto = leer_texto(nombre, repo, branch, carpeta, token)
        except Exception as e:
            avisos.append(f"No pude leer `{nombre}`: {e}")
            datos[nombre] = vacio
            continue

        if texto is None:
            avisos.append(f"`{nombre}` no existe todavía (o no es accesible).")
            datos[nombre] = vacio
            continue

        if es_csv:
            try:
                datos[nombre] = pd.read_csv(io.StringIO(texto))
            except pd.errors.EmptyDataError:
                datos[nombre] = pd.DataFrame()
        else:
            lista = []
            for linea in texto.splitlines():
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    lista.append(json.loads(linea))
                except json.JSONDecodeError:
                    continue
            datos[nombre] = lista
    return datos, avisos


def construir_alertas(datos: dict) -> pd.DataFrame:
    frames = []
    for clave, cfg in BOTS.items():
        df = datos.get(cfg["csv"], pd.DataFrame())
        if df is None or df.empty:
            continue
        df = df.copy()
        df["bot"] = clave
        df["score"] = df[cfg["score"]] if cfg["score"] in df.columns else None
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["fecha_dia"] = df["fecha_dia"].astype(str)
    df["fecha_dt"] = pd.to_datetime(df["fecha_dia"], errors="coerce")
    df = df.dropna(subset=["fecha_dt"])
    df["estado"] = df["estado"].fillna("ALERTA").astype(str)
    df = df.sort_values(["fecha_dt", "score"], ascending=[False, False]).reset_index(drop=True)
    return df


def indexar_veredictos(datos: dict) -> dict:
    idx = {}
    for clave, cfg in BOTS.items():
        for reg in datos.get(cfg["jsonl"], []):
            v = reg.get("veredicto")
            if isinstance(v, dict):
                idx[(clave, str(reg.get("fecha_dia")), str(reg.get("ticker")))] = v
    return idx


def veredicto_del_caso(r: pd.Series, clave: str, idx: dict):
    v = idx.get((clave, str(r["fecha_dia"]), str(r["ticker"])))
    if v:
        return {
            "decision": v.get("decision"),
            "confianza": num(v.get("confianza")),
            "tipo": v.get("tipo_catalizador") or v.get("tipo_impulso"),
            "motivo": v.get("motivo"),
            "recorte_previsiones": bool(v.get("recorte_previsiones", False)),
            "ya_descontado": bool(v.get("ya_descontado", False)),
        }
    dec = r.get("ia_decision")
    if isinstance(dec, str) and dec.strip():
        return {
            "decision": dec,
            "confianza": num(r.get("ia_confianza")),
            "tipo": r.get("ia_catalizador"),
            "motivo": r.get("ia_motivo"),
            "recorte_previsiones": False,
            "ya_descontado": False,
        }
    return None


# ============================================================
# DATOS DE MERCADO (solo para el seguimiento frente al S&P 500)
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def serie_cierres(ticker: str, inicio: str) -> pd.Series:
    try:
        df = yf.Ticker(ticker).history(start=inicio, auto_adjust=True)
    except Exception:
        return pd.Series(dtype=float)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    return df["Close"]


def alinear_spy(spy: pd.Series, indice: pd.Index) -> pd.Series:
    union = spy.index.union(indice)
    return spy.reindex(union).ffill().reindex(indice)


def calcular_seguimiento(df: pd.DataFrame, clave: str) -> pd.DataFrame:
    cfg = BOTS[clave]
    sub = df[df["bot"] == clave]
    if sub.empty:
        return pd.DataFrame()

    inicio = (sub["fecha_dt"].min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    spy = serie_cierres("SPY", inicio)
    if spy.empty:
        return pd.DataFrame()

    filas = []
    for _, r in sub.iterrows():
        cierres = serie_cierres(str(r["ticker"]), inicio)
        if cierres.empty:
            continue
        ventana = cierres[cierres.index >= r["fecha_dt"]]
        if ventana.empty:
            continue
        spy_v = alinear_spy(spy, ventana.index)
        entrada = num(r.get("precio")) or float(ventana.iloc[0])
        spy_ent = float(spy_v.iloc[0])
        if math.isnan(spy_ent) or spy_ent == 0 or entrada == 0:
            continue

        ret_hoy = (float(ventana.iloc[-1]) / entrada - 1) * 100
        spy_hoy = (float(spy_v.iloc[-1]) / spy_ent - 1) * 100
        fila = {
            "Fecha": r["fecha_dia"],
            "Ticker": r["ticker"],
            "Filtro IA": grupo_filtro(r["estado"]),
            "Sesiones": len(ventana) - 1,
            "Entrada": round(entrada, 2),
            "Rend. hasta hoy": round(ret_hoy, 2),
            "S&P 500 hasta hoy": round(spy_hoy, 2),
            "Diferencia vs S&P": round(ret_hoy - spy_hoy, 2),
        }
        for h in cfg["horizontes"]:
            if len(ventana) > h:
                rh = (float(ventana.iloc[h]) / entrada - 1) * 100
                sh = (float(spy_v.iloc[h]) / spy_ent - 1) * 100
                fila[f"Dif. vs S&P a +{h}s"] = round(rh - sh, 2)
            else:
                fila[f"Dif. vs S&P a +{h}s"] = None
        filas.append(fila)
    return pd.DataFrame(filas)


def calcular_salidas_vs_spy(salidas: pd.DataFrame) -> pd.DataFrame:
    if salidas is None or salidas.empty:
        return pd.DataFrame()
    s = salidas.copy()
    s["fecha_entrada"] = pd.to_datetime(s["fecha_entrada"], errors="coerce")
    s["fecha_salida"] = pd.to_datetime(s["fecha_salida"], errors="coerce")
    s = s.dropna(subset=["fecha_entrada", "fecha_salida"])
    if s.empty:
        return pd.DataFrame()

    inicio = (s["fecha_entrada"].min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    spy = serie_cierres("SPY", inicio)
    if spy.empty:
        return pd.DataFrame()

    filas = []
    for _, r in s.iterrows():
        a = spy[spy.index >= r["fecha_entrada"]]
        b = spy[spy.index <= r["fecha_salida"]]
        if a.empty or b.empty:
            continue
        spy_ret = (float(b.iloc[-1]) / float(a.iloc[0]) - 1) * 100
        ret = num(r.get("retorno_pct"))
        if ret is None:
            continue
        filas.append({
            "Estrategia": r["bot"],
            "Ticker": r["ticker"],
            "Entrada": r["fecha_entrada"].strftime("%Y-%m-%d"),
            "Salida": r["fecha_salida"].strftime("%Y-%m-%d"),
            "Sesiones": r.get("sesiones"),
            "Motivo de cierre": r["motivo"],
            "Rend. caso": round(ret, 2),
            "S&P 500 mismo periodo": round(spy_ret, 2),
            "Diferencia vs S&P": round(ret - spy_ret, 2),
        })
    return pd.DataFrame(filas)


# ============================================================
# BLOQUES DE LA FICHA DE CASO
# ============================================================

def cabecera_caso(r: pd.Series, clave: str) -> None:
    cfg = BOTS[clave]
    precio = num(r.get("precio"))
    st.subheader(f"{r['ticker']} · {r['fecha_dia']}")
    st.caption(f"{cfg['etiqueta']} · {grupo_filtro(r['estado'])}")

    if clave == "panico":
        st.markdown(
            f"**{r['ticker']}** cerró a ${precio:.2f} tras moverse {pct(num(r.get('ret_3d_pct')))} en 3 sesiones, "
            f"{pct(num(r.get('exceso_3d_pct')))} puntos frente al S&P 500."
        )
        cols = st.columns(5)
        cols[0].metric("Precio", f"${precio:.2f}")
        cols[1].metric("3 sesiones", pct(num(r.get("ret_3d_pct"))))
        cols[2].metric("6 meses", pct(num(r.get("ret_6m_pct")), dec=1))
        cols[3].metric("RSI (14)", f"{num(r.get('rsi_14')) or 0:.0f}")
        cols[4].metric("Volumen vs media", f"{num(r.get('ratio_volumen')) or 0:.1f}x")
    else:
        st.markdown(
            f"**{r['ticker']}** cerró a ${precio:.2f} tras moverse {pct(num(r.get('ret_2d_pct')))} en 2 sesiones, "
            f"{pct(num(r.get('exceso_2d_pct')))} puntos frente al S&P 500."
        )
        cols = st.columns(5)
        cols[0].metric("Precio", f"${precio:.2f}")
        cols[1].metric("Último día", pct(num(r.get("ret_1d_pct"))))
        cols[2].metric("2 sesiones", pct(num(r.get("ret_2d_pct"))))
        cols[3].metric("RSI (14)", f"{num(r.get('rsi_14')) or 0:.0f}")
        cols[4].metric("Volumen vs media", f"{num(r.get('ratio_volumen')) or 0:.1f}x")


def etiqueta_emocion(s: float) -> str:
    if s <= -0.5:
        return "😱 Miedo intenso"
    if s <= -0.25:
        return "😨 Miedo claro"
    if s <= -0.05:
        return "😟 Cautela"
    if s < 0.05:
        return "😐 Neutral"
    if s < 0.25:
        return "🙂 Optimismo suave"
    if s < 0.5:
        return "😀 Optimismo claro"
    return "🤩 Euforia"


def descripcion_z(z, nombre: str) -> str:
    if z is None:
        return f"{nombre}: aún sin base propia suficiente (necesita ~10 días de historial)."
    if abs(z) < 1:
        return f"{nombre}: dentro de lo habitual para esta empresa (z = {z:+.1f})."
    if abs(z) < 2:
        return f"{nombre}: algo fuera de lo normal (z = {z:+.1f})."
    return f"{nombre}: muy fuera de lo normal para esta empresa (z = {z:+.1f})."


def bloque_termometro(r: pd.Series, clave: str) -> None:
    with st.container(border=True):
        st.markdown("#### 1️⃣ Termómetro emocional (FinBERT)")
        st.caption(
            "FinBERT es un modelo de IA que lee titulares y estima si su tono es negativo o positivo. "
            "Mide el ánimo de las noticias, no el valor real de la empresa."
        )
        sent = num(r.get("sentimiento_medio")) or 0.0
        st.markdown(f"### {etiqueta_emocion(sent)}")
        st.progress(min(1.0, max(0.0, (sent + 1) / 2)), text=f"Sentimiento medio: {sent:+.2f} (de -1 muy negativo a +1 muy positivo)")

        c1, c2, c3 = st.columns(3)
        if clave == "panico":
            c1.metric("Titulares negativos", pct(num(r.get("pct_negativas")), signo=False, dec=0))
        else:
            c1.metric("Titulares positivos", pct(num(r.get("pct_positivas")), signo=False, dec=0))
        c2.metric("Menciones recientes", f"{int(num(r.get('noticias_brutas')) or 0)}")
        c3.metric("Titulares únicos", f"{int(num(r.get('noticias_unicas')) or 0)}")

        st.markdown("- " + descripcion_z(num(r.get("z_sent")), "Tono de las noticias"))
        st.markdown("- " + descripcion_z(num(r.get("z_news")), "Volumen de noticias"))

        titular = r.get("titular_top")
        if isinstance(titular, str) and titular.strip():
            st.markdown(f"**Titular principal:** _{titular}_")


def bloque_historico(r: pd.Series, cfg: dict) -> None:
    with st.container(border=True):
        st.markdown("#### 2️⃣ Histórico de situaciones parecidas (5 años)")
        n = int(num(r.get("eventos_5y")) or 0)
        if n == 0:
            st.info("En 5 años no hubo situaciones con estas mismas condiciones. No hay referencia histórica para este caso.")
            return

        ok = int(num(r.get(cfg["col_ok"])) or 0)
        tasa = num(r.get(cfg["col_tasa"]))
        ret_medio = num(r.get(cfg["col_ret"]))
        alpha = num(r.get(cfg["col_alpha"]))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Situaciones parecidas", n)
        c2.metric("Terminaron a favor", f"{ok}/{n}", pct(tasa, signo=False, dec=0), delta_color="off")
        c3.metric(f"Rend. medio a {cfg['hor_hist']}s", pct(ret_medio))
        c4.metric("Diferencia media vs S&P", pct(alpha))

        grafico = pd.DataFrame({"Casos": [ok, n - ok]}, index=["A favor", "En contra"])
        st.bar_chart(grafico, height=180)

        st.markdown(
            f"En {ok} de {n} ocasiones el precio {cfg['texto_hist']}. "
            f"Eso es un {tasa:.0f}% de las veces." if tasa is not None else ""
        )
        if n < 10:
            st.warning(
                f"Solo hay {n} casos: con tan pocas observaciones un único episodio cambia mucho el porcentaje. "
                "Úsalo como contexto, no como conclusión."
            )
        if tasa is not None and tasa < 50 and n >= 4:
            st.warning("Históricamente, en menos de la mitad de los casos terminó a favor. Es una bandera roja a tener en cuenta.")
        st.caption(
            "El histórico no incluye comisiones ni impuestos y agrupa episodios separados por un periodo mínimo. "
            "El pasado no garantiza el futuro."
        )


def preguntas_incomodas(r: pd.Series, clave: str, cfg: dict, v) -> list[str]:
    p = []
    if clave == "panico":
        r6 = num(r.get("ret_6m_pct"))
        if r6 is not None and r6 <= -20:
            p.append(f"Lleva {r6:.0f}% en 6 meses. ¿Es un tropiezo puntual o una tendencia bajista prolongada?")
    else:
        dist = num(r.get("dist_max_52s_pct"))
        if dist is not None and dist <= -20:
            p.append(f"Sigue un {abs(dist):.0f}% por debajo de su máximo de 52 semanas. ¿Es un cambio real o un rebote desde mínimos?")
        rsi = num(r.get("rsi_14"))
        if rsi is not None and rsi >= 70:
            p.append(f"Con un RSI de {rsi:.0f}, ¿queda recorrido o la subida ya está muy avanzada?")

    fund = str(r.get("fundamental"))
    if fund == "DEBIL":
        p.append("Los datos financieros básicos salen débiles. ¿Puede sostener el negocio un periodo difícil?")
    elif fund == "SIN_DATOS":
        p.append("No hay datos financieros básicos disponibles. ¿Qué no sabemos del negocio?")
    if es_verdadero(r.get("cerca_earnings")):
        p.append("Hay resultados trimestrales muy cerca. Un solo informe puede dar la vuelta a todo.")

    n = int(num(r.get("eventos_5y")) or 0)
    tasa = num(r.get(cfg["col_tasa"]))
    if n < 10:
        p.append(f"El histórico tiene solo {n} casos. ¿Es suficiente para fiarse de él?")
    if tasa is not None and tasa < 50 and n >= 4:
        p.append("Históricamente esta empresa no suele responder bien en situaciones similares.")

    if v:
        if v.get("recorte_previsiones"):
            p.append("Los titulares apuntan a un recorte de previsiones. Eso suele ser un problema de fondo, no de ánimo.")
        if v.get("ya_descontado"):
            p.append("La IA cree que el movimiento ya puede estar descontado por el mercado.")
    p.append("¿Qué tendría que pasar para que mi lectura de este caso estuviera equivocada?")
    return p


def bloque_abogado(r: pd.Series, clave: str, cfg: dict, idx: dict) -> None:
    with st.container(border=True):
        st.markdown("#### 3️⃣ Abogado del diablo (contexto generado por Gemini)")
        st.caption("Su trabajo es buscar motivos para NO fiarse del caso. Es un texto generado por IA: puede equivocarse.")
        v = veredicto_del_caso(r, clave, idx)
        if v:
            c1, c2, c3 = st.columns(3)
            c1.metric("Lectura de la IA", DECISION_TXT.get(str(v["decision"]), str(v["decision"])))
            conf = v.get("confianza")
            c2.metric("Seguridad de la IA", f"{conf:.0f}/100" if conf is not None else "—")
            c3.metric("Naturaleza del movimiento", TIPO_TXT.get(str(v["tipo"]), str(v["tipo"] or "—")))
            if v.get("motivo"):
                st.markdown(f"**Su razonamiento:** {v['motivo']}")
        else:
            st.info("La IA no analizó este caso (solo se consulta cuando una alerta supera los filtros numéricos).")

        st.markdown("**Preguntas incómodas que conviene hacerse:**")
        for q in preguntas_incomodas(r, clave, cfg, v):
            st.markdown(f"- {q}")


def bloque_disciplina(r: pd.Series, clave: str, cfg: dict, salidas: pd.DataFrame, clave_ui: str) -> None:
    with st.container(border=True):
        st.markdown("#### 4️⃣ Reglas de disciplina")
        st.caption("Reglas fijadas de antemano para no decidir con emoción. Son las que usa el experimento.")
        precio = num(r.get("precio")) or 0.0
        tp, sl, ms = cfg["tp"], cfg["sl"], cfg["max_sesiones"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Objetivo (take profit)", f"+{tp:.0f}%", f"≈ ${precio * (1 + tp / 100):.2f}", delta_color="off")
        c2.metric("Protección (stop-loss)", f"{sl:.0f}%", f"≈ ${precio * (1 + sl / 100):.2f}", delta_color="off")
        fecha_limite = (r["fecha_dt"] + pd.offsets.BDay(ms)).strftime("%Y-%m-%d")
        c3.metric("Límite de tiempo", f"{ms} sesiones", f"≈ {fecha_limite}", delta_color="off")
        st.caption("La fecha límite ignora festivos bursátiles. Si el precio salta de golpe (huecos), la salida real puede ser peor que el stop.")

        if salidas is not None and not salidas.empty and "id_alerta" in salidas.columns:
            id_alerta = f"{cfg['tag']}|{r['fecha_dia']}|{r['ticker']}"
            cerrado = salidas[salidas["id_alerta"].astype(str) == id_alerta]
            if not cerrado.empty:
                c = cerrado.iloc[0]
                st.success(
                    f"Este caso ya se cerró el {c['fecha_salida']}: {c['motivo']} · "
                    f"{pct(num(c['retorno_pct']))} en {c['sesiones']} sesiones."
                )

        st.markdown("**Simulador básico de posición (hipotético)**")
        s1, s2, s3, s4 = st.columns(4)
        capital = s1.number_input("Capital total", min_value=100.0, value=10000.0, step=500.0, key=f"cap_{clave_ui}")
        peso = s2.slider("% del capital en esta posición", 1, 100, 10, key=f"peso_{clave_ui}")
        entrada = s3.number_input("Precio de entrada", min_value=0.01, value=max(precio, 0.01), step=0.5, key=f"ent_{clave_ui}")
        comision = s4.number_input("Comisión por operación", min_value=0.0, value=0.0, step=1.0, key=f"com_{clave_ui}")

        importe = capital * peso / 100
        acciones = importe / entrada
        perdida = importe * abs(sl) / 100 + 2 * comision
        ganancia = importe * tp / 100 - 2 * comision
        riesgo_cap = perdida / capital * 100
        ratio = ganancia / perdida if perdida > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Importe en la posición", f"{importe:,.0f}")
        m2.metric("Nº de acciones (aprox.)", f"{acciones:,.2f}")
        m3.metric("Pérdida máxima prevista", f"-{perdida:,.0f}", f"{riesgo_cap:.1f}% del capital", delta_color="off")
        m4.metric("Ganancia si llega al objetivo", f"+{ganancia:,.0f}", f"ratio {ratio:.1f} a 1", delta_color="off")

        if riesgo_cap > 2:
            st.warning(
                f"Esta posición arriesgaría un {riesgo_cap:.1f}% de tu capital. Una pauta orientativa habitual "
                "en gestión del riesgo es no superar el 1-2% por operación."
            )
        st.caption("Simulación simplificada: usa la misma moneda para capital y precio, y no incluye impuestos ni huecos de precio.")


def ficha_caso(r: pd.Series, datos: dict, idx: dict) -> None:
    clave = r["bot"]
    cfg = BOTS[clave]
    clave_ui = f"{clave}_{r['fecha_dia']}_{r['ticker']}"
    cabecera_caso(r, clave)
    bloque_termometro(r, clave)
    bloque_historico(r, cfg)
    bloque_abogado(r, clave, cfg, idx)
    bloque_disciplina(r, clave, cfg, datos.get("salidas_notificadas.csv"), clave_ui)


# ============================================================
# PESTAÑAS
# ============================================================

def pestana_casos(df: pd.DataFrame, datos: dict, idx: dict) -> None:
    with st.sidebar:
        st.header("🔎 Filtros")
        bots_sel = st.multiselect(
            "Tipo de situación",
            options=list(BOTS.keys()),
            default=list(BOTS.keys()),
            format_func=lambda k: BOTS[k]["etiqueta"],
        )
        tickers = sorted(df["ticker"].unique())
        tick_sel = st.multiselect("Ticker", options=tickers, default=[])
        filtros = sorted({grupo_filtro(e) for e in df["estado"].unique()})
        filtro_sel = st.multiselect("Filtro de la IA", options=filtros, default=[])

    d = df[df["bot"].isin(bots_sel)]
    if tick_sel:
        d = d[d["ticker"].isin(tick_sel)]
    if filtro_sel:
        d = d[d["estado"].map(grupo_filtro).isin(filtro_sel)]
    d = d.reset_index(drop=True)

    if d.empty:
        st.info("No hay casos con esos filtros.")
        return

    st.markdown(f"**{len(d)} casos** (el más reciente primero)")
    feed = pd.DataFrame({
        "Fecha": d["fecha_dia"],
        "Ticker": d["ticker"],
        "Situación": d["bot"].map(lambda k: BOTS[k]["corto"]),
        "Filtro IA": d["estado"].map(grupo_filtro),
        "Intensidad (0-100)": d["score"].round(1),
    })
    st.dataframe(feed, hide_index=True, width="stretch", height=min(320, 38 + 35 * len(feed)))

    opciones = list(range(len(d)))
    sel = st.selectbox(
        "Elige un caso para ver su ficha",
        opciones,
        format_func=lambda i: f"{d.loc[i, 'fecha_dia']} · {d.loc[i, 'ticker']} · {BOTS[d.loc[i, 'bot']]['corto']} · {grupo_filtro(d.loc[i, 'estado'])}",
    )
    st.divider()
    ficha_caso(d.loc[sel], datos, idx)


def pestana_seguimiento(df: pd.DataFrame, datos: dict) -> None:
    st.markdown("### 📈 Seguimiento frente al S&P 500")
    st.caption(
        "Compara lo que hizo cada caso desde su fecha de alerta con lo que hizo el S&P 500 (SPY) en el mismo periodo. "
        "Precios de Yahoo Finance; la entrada es el precio guardado en el CSV."
    )
    if df.empty:
        st.info("Todavía no hay alertas que seguir.")
        return

    resultados = []
    for clave, cfg in BOTS.items():
        with st.spinner(f"Calculando {cfg['corto']}…"):
            res = calcular_seguimiento(df, clave)
        if res.empty:
            continue
        res["Situación"] = cfg["corto"]
        resultados.append(res)

        st.markdown(f"#### {cfg['etiqueta']}")
        tabla = res.drop(columns=["Situación"])
        st.dataframe(tabla, hide_index=True, width="stretch")

    if not resultados:
        st.info("Aún no hay sesiones posteriores a las alertas (o no se pudieron descargar precios).")
        return

    todo = pd.concat(resultados, ignore_index=True)
    st.markdown("#### Resumen global")
    n = len(todo)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Casos con datos", n)
    m2.metric("Rend. medio hasta hoy", pct(float(todo["Rend. hasta hoy"].mean())))
    m3.metric("Diferencia media vs S&P", pct(float(todo["Diferencia vs S&P"].mean())))
    m4.metric("Casos que superan al S&P", f"{(todo['Diferencia vs S&P'] > 0).mean() * 100:.0f}%")

    st.markdown("**¿Aporta algo el filtro de la IA?**")
    por_filtro = (
        todo.groupby("Filtro IA")
        .agg(
            Casos=("Ticker", "count"),
            Rend_medio=("Rend. hasta hoy", "mean"),
            Dif_vs_SP=("Diferencia vs S&P", "mean"),
            Supera_SP=("Diferencia vs S&P", lambda s: (s > 0).mean() * 100),
        )
        .round(2)
        .reset_index()
        .rename(columns={"Rend_medio": "Rend. medio %", "Dif_vs_SP": "Dif. media vs S&P %", "Supera_SP": "% que supera al S&P"})
    )
    st.dataframe(por_filtro, hide_index=True, width="stretch")

    graf = todo.assign(Caso=todo["Fecha"] + " " + todo["Ticker"]).set_index("Caso")["Diferencia vs S&P"]
    st.markdown("**Diferencia frente al S&P 500 por caso (puntos porcentuales)**")
    st.bar_chart(graf)

    if n < 30:
        st.warning(
            f"Con {n} casos la muestra es demasiado pequeña para sacar conclusiones estadísticas. "
            "Estos números sirven para aprender y observar, no para validar una estrategia."
        )

    st.markdown("#### Casos ya cerrados con las reglas de disciplina")
    salidas = calcular_salidas_vs_spy(datos.get("salidas_notificadas.csv", pd.DataFrame()))
    if salidas.empty:
        st.info("Todavía no se ha cerrado ningún caso con las reglas de objetivo, protección o límite de tiempo.")
    else:
        st.dataframe(salidas, hide_index=True, width="stretch")


def pestana_glosario() -> None:
    st.markdown("### 📚 Glosario y límites")
    st.markdown(
        """
- **Sobrerreacción**: cuando el precio se mueve más de lo que justifican los hechos, a menudo por emoción (miedo o euforia).
- **Frente al S&P 500**: se resta lo que hizo el mercado para ver si el movimiento fue propio de la empresa o general.
- **RSI (14)**: indicador de 0 a 100. Cerca de 30 suele indicar caída fuerte reciente; por encima de 70, subida fuerte reciente.
- **Take profit / Stop-loss**: nivel de ganancia o de pérdida fijado de antemano para cerrar la posición.
- **FinBERT**: modelo de IA que clasifica el tono de textos financieros. Lee titulares, no entiende el negocio.
- **Z-score**: cuántas desviaciones se aleja un dato de lo habitual para esa misma empresa.
- **Histórico a 5 años**: cuenta situaciones parecidas pasadas; no predice el futuro.
        """
    )
    st.info(
        "Esta app no genera instrucciones de inversión. Su objetivo es ayudarte a pensar con calma, "
        "hacerte preguntas incómodas y comprobar con datos si una emoción merece una acción."
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    st.title("🧭 Copiloto anti-pánico")
    st.caption("Aprende a separar la emoción del mercado de los datos · versión educativa v1")
    st.warning(AVISO_LEGAL)

    ini = leer_config_inicial()
    with st.sidebar:
        st.header("⚙️ Origen de datos")
        repo = st.text_input("Repositorio (usuario/repo)", value=ini["repo"], placeholder="usuario/mi-repo")
        branch = st.text_input("Rama", value=ini["branch"])
        carpeta = st.text_input("Carpeta de datos (opcional)", value=ini["carpeta"])
        token_extra = st.text_input("Token (solo repos privados)", type="password")
        token = token_extra.strip() or ini["token"]
        if st.button("🔄 Recargar datos"):
            st.cache_data.clear()
            st.rerun()
        if not repo:
            st.caption("Sin repositorio configurado: se leen los archivos de la carpeta local.")

    datos, avisos = cargar_datos(repo.strip(), branch.strip() or "main", carpeta.strip(), token)
    for a in avisos:
        st.caption(f"ℹ️ {a}")

    df = construir_alertas(datos)
    idx = indexar_veredictos(datos)

    tab1, tab2, tab3 = st.tabs(["🧠 Casos", "📈 Seguimiento vs S&P 500", "📚 Glosario"])
    with tab1:
        if df.empty:
            st.info(
                "No se encontraron alertas. Revisa el repositorio, la rama y (si es privado) el token en la barra lateral."
            )
        else:
            pestana_casos(df, datos, idx)
    with tab2:
        pestana_seguimiento(df, datos)
    with tab3:
        pestana_glosario()

    st.divider()
    st.caption("Herramienta informativa y educativa. No constituye asesoramiento financiero ni recomendación de inversión.")


if __name__ == "__main__":
    main()
