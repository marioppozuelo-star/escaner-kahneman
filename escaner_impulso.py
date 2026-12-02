import html
import json
import os
import re
import time
import urllib.parse
from datetime import datetime
from enum import Enum

import feedparser
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from transformers import pipeline
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
load_dotenv()

# ============================================================
# CONFIGURACIÓN DEL ESCÁNER DE IMPULSO (1 A 5 DÍAS)
# ============================================================

# Acciones líquidas con mucha prensa y fuerte tendencia a continuar impulsos
WATCHLIST = {
    # Tus 14 originales (mantienen su histórico)
    "NVDA": "Nvidia",
    "AMD": "AMD",
    "META": "Meta Platforms",
    "AMZN": "Amazon",
    "NFLX": "Netflix",
    "UBER": "Uber",
    "PLTR": "Palantir",
    "CRWD": "CrowdStrike",
    "SHOP": "Shopify",
    "SPOT": "Spotify",
    "DIS": "Disney",
    "NKE": "Nike",
    "SBUX": "Starbucks",
    "PYPL": "PayPal",
    # 11 incorporaciones con fuertes movimientos por catalizadores
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "PANW": "Palo Alto Networks",
    "COIN": "Coinbase",
    "HOOD": "Robinhood",
    "DASH": "DoorDash",
    "TSM": "TSMC",
    "NET": "Cloudflare",
    "DDOG": "Datadog",
    "ARM": "Arm Holdings",
    "MRVL": "Marvell Technology",
}

# Reglas cuantitativas de impulso temprano
UMBRAL_SCORE_ALERTA = 65.0
UMBRAL_EXCESO_2D = 2.5        # Debe subir al menos +2.5% MÁS que el S&P 500 en 2 sesiones
UMBRAL_VOLUMEN = 1.5          # Volumen de hoy al menos 1.5x la media de 20 días
RSI_MIN_IMPULSO = 55.0        # Fuerza ya confirmada
RSI_MAX_IMPULSO = 76.0        # Evita entrar tarde cuando ya está recalentada (>76)
UMBRAL_SENTIMIENTO = 0.20     # Media de FinBERT claramente positiva
MIN_NOTICIAS_BRUTAS = 6       # Suficiente cobertura mediática del catalizador
DIAS_MIN_HISTORIA = 10        # Días previos para activar Z-Score propio

# Reglas del histórico de continuación (5 años)
HORIZONTE_CORTO_DIAS = 3
HORIZONTE_OBJETIVO_DIAS = 5
COOLDOWN_EVENTOS_DIAS = 10

# Configuración del Juez IA (reutiliza la misma API key de Gemini)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.8-flash"
UMBRAL_CONFIANZA_IA = 70
MODO_PRUEBA_IA = False

CSV_HISTORICO = "historico_impulso.csv"
CSV_ALERTAS = "alertas_impulso.csv"
JSONL_VEREDICTOS = "veredictos_impulso.jsonl"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ============================================================
# ESQUEMA JSON ESTRICTO PARA GEMINI (IMPULSO 1-5 DÍAS)
# ============================================================

class Decision(str, Enum):
    COMPRAR = "COMPRAR"
    DESCARTAR = "DESCARTAR"


class TipoImpulso(str, Enum):
    FUNDAMENTAL_NUEVO = "FUNDAMENTAL_NUEVO"
    HUMO_O_REBOTE = "HUMO_O_REBOTE"
    INCIERTO = "INCIERTO"


class VeredictoImpulso(BaseModel):
    decision: Decision = Field(description="Veredicto final: COMPRAR o DESCARTAR")
    confianza: int = Field(description="Nivel de confianza entera entre 0 y 100")
    tipo_impulso: TipoImpulso = Field(
        description="FUNDAMENTAL_NUEVO si hay catalizador real (resultados, contrato, mejora de guidance); HUMO_O_REBOTE si es rumor o rebote técnico; INCIERTO si no está claro"
    )
    ya_descontado: bool = Field(
        description="True si la subida parece agotada o basada en un rumor viejo sin continuidad probable"
    )
    motivo: str = Field(
        description="Justificación directa en máximo 2 frases citando los titulares y el histórico de continuación a 5 días"
    )


# ============================================================
# FUNCIONES DE DATOS, CONTINUACIÓN 5 AÑOS Y SENTIMIENTO
# ============================================================

def enviar_telegram_html(texto: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": texto[:4000], "parse_mode": "HTML"},
            timeout=15,
        )
        if not resp.ok:
            print(f"[Aviso] Telegram error ({resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"[Aviso] No se pudo enviar a Telegram: {e}")


def obtener_serie_spy_5y() -> pd.DataFrame:
    df = yf.Ticker("SPY").history(period="5y")
    if df.empty or len(df) < 30:
        raise RuntimeError("No se pudieron descargar los 5 años de datos de SPY.")
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


def calcular_rsi_wilder(cierres: pd.Series, periodo: int = 14) -> pd.Series:
    delta = cierres.diff()
    ganancias = delta.clip(lower=0)
    perdidas = -delta.clip(upper=0)
    media_gan = ganancias.ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    media_per = perdidas.ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    rs = media_gan / media_per.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def verificar_earnings_recientes(tk: yf.Ticker) -> bool:
    try:
        cal = tk.calendar
        fechas = []
        if isinstance(cal, dict) and "Earnings Date" in cal:
            raw = cal["Earnings Date"]
            fechas = raw if isinstance(raw, list) else [raw]
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            fechas = list(cal.loc["Earnings Date"].values)

        hoy = datetime.now().date()
        for f in fechas:
            f_date = f.date() if hasattr(f, "date") else pd.to_datetime(f).date()
            if abs((f_date - hoy).days) <= 4:
                return True
    except Exception:
        return False
    return False


def analizar_continuacion_5y(df_tk: pd.DataFrame, df_spy: pd.DataFrame) -> dict:
    cierre_tk = df_tk["Close"]
    cierre_spy = df_spy["Close"].reindex(df_tk.index).ffill()

    ret_1d_tk = cierre_tk.pct_change(1) * 100
    ret_2d_tk = cierre_tk.pct_change(2) * 100
    ret_2d_spy = cierre_spy.pct_change(2) * 100
    exceso_2d = ret_2d_tk - ret_2d_spy

    rsi = calcular_rsi_wilder(cierre_tk, 14)
    sma_20 = cierre_tk.rolling(20).mean()
    vol_media_20 = df_tk["Volume"].shift(1).rolling(20).mean()
    ratio_vol = df_tk["Volume"] / vol_media_20.replace(0, 1)

    fut_3d_tk = ((cierre_tk.shift(-HORIZONTE_CORTO_DIAS) / cierre_tk) - 1) * 100
    fut_5d_tk = ((cierre_tk.shift(-HORIZONTE_OBJETIVO_DIAS) / cierre_tk) - 1) * 100
    fut_5d_spy = ((cierre_spy.shift(-HORIZONTE_OBJETIVO_DIAS) / cierre_spy) - 1) * 100

    cont_ok_5d = 0
    retornos_3d = []
    retornos_5d = []
    alphas_5d = []
    ultimo_idx = -COOLDOWN_EVENTOS_DIAS

    limite = len(df_tk) - HORIZONTE_OBJETIVO_DIAS - 1
    for i in range(25, limite):
        ex = exceso_2d.iloc[i]
        r1 = ret_1d_tk.iloc[i]
        r_val = rsi.iloc[i]
        rv = ratio_vol.iloc[i]
        c_val = cierre_tk.iloc[i]
        s_val = sma_20.iloc[i]
        f3 = fut_3d_tk.iloc[i]
        f5 = fut_5d_tk.iloc[i]
        f5_spy = fut_5d_spy.iloc[i]

        if any(pd.isna(x) for x in (ex, r1, r_val, rv, s_val, f3, f5, f5_spy)):
            continue

        if (
            ex >= UMBRAL_EXCESO_2D
            and r1 > 0
            and rv >= UMBRAL_VOLUMEN
            and RSI_MIN_IMPULSO <= r_val <= RSI_MAX_IMPULSO
            and c_val > s_val
        ):
            if (i - ultimo_idx) >= COOLDOWN_EVENTOS_DIAS:
                retornos_3d.append(float(f3))
                retornos_5d.append(float(f5))
                alphas_5d.append(float(f5 - f5_spy))
                if f5 > 0:
                    cont_ok_5d += 1
                ultimo_idx = i

    total = len(retornos_5d)
    if total == 0:
        return {
            "eventos_5y": 0,
            "cont_ok_5y": 0,
            "tasa_cont_5d": None,
            "retorno_medio_3d": None,
            "retorno_medio_5d": None,
            "alpha_medio_5d": None,
        }

    return {
        "eventos_5y": total,
        "cont_ok_5y": cont_ok_5d,
        "tasa_cont_5d": round((cont_ok_5d / total) * 100, 1),
        "retorno_medio_3d": round(sum(retornos_3d) / total, 2),
        "retorno_medio_5d": round(sum(retornos_5d) / total, 2),
        "alpha_medio_5d": round(sum(alphas_5d) / total, 2),
    }


def calcular_metricas_mercado(ticker: str, spy_df: pd.DataFrame, spy_ret_2d: float) -> dict | None:
    tk = yf.Ticker(ticker)
    df = tk.history(period="5y")
    if df.empty or len(df) < 30:
        return None
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    cierre = float(df["Close"].iloc[-1])
    ret_1d = ((cierre / float(df["Close"].iloc[-2])) - 1) * 100
    ret_2d = ((cierre / float(df["Close"].iloc[-3])) - 1) * 100
    exceso_2d = ret_2d - spy_ret_2d

    rsi_14 = float(calcular_rsi_wilder(df["Close"], 14).iloc[-1])
    sma_20 = float(df["Close"].rolling(20).mean().iloc[-1])
    sobre_sma20 = cierre > sma_20

    vol_actual = float(df["Volume"].iloc[-1])
    vol_media_20d = float(df["Volume"].iloc[-21:-1].mean())
    ratio_vol = vol_actual / vol_media_20d if vol_media_20d > 0 else 1.0

    # Posición frente al máximo de 52 semanas (cerca de máximos favorece momentum)
    max_52s = float(df["Close"].tail(252).max())
    dist_max_52s = ((cierre / max_52s) - 1) * 100

    fundamental_estado = "SIN_DATOS"
    try:
        info = tk.info or {}
        mcap = info.get("marketCap") or 0
        rev_growth = info.get("revenueGrowth")
        if mcap >= 5_000_000_000:
            fundamental_estado = "OK" if (rev_growth is None or rev_growth > -0.05) else "DEBIL"
        elif mcap > 0:
            fundamental_estado = "DEBIL"
    except Exception:
        fundamental_estado = "SIN_DATOS"

    hist_5y = analizar_continuacion_5y(df, spy_df)

    return {
        "precio": round(cierre, 2),
        "ret_1d_pct": round(ret_1d, 2),
        "ret_2d_pct": round(ret_2d, 2),
        "exceso_2d_pct": round(exceso_2d, 2),
        "rsi_14": round(rsi_14, 1),
        "sobre_sma20": sobre_sma20,
        "ratio_volumen": round(ratio_vol, 2),
        "dist_max_52s_pct": round(dist_max_52s, 1),
        "fundamental": fundamental_estado,
        "cerca_earnings": verificar_earnings_recientes(tk),
        **hist_5y,
    }


def obtener_titulares(ticker: str, nombre: str, dias: int = 2, max_unicos: int = 20) -> tuple[int, list[str]]:
    # En impulso rápido solo interesan titulares de las últimas 48h
    consulta = urllib.parse.quote_plus(f'"{nombre}" OR {ticker} stock when:{dias}d')
    url = f"https://news.google.com/rss/search?q={consulta}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)

    entradas = [e.title for e in feed.entries if hasattr(e, "title")]
    total_bruto = len(entradas)

    vistos = set()
    unicos = []
    for raw_title in entradas:
        limpio = raw_title.rsplit(" - ", 1)[0].strip()
        clave = re.sub(r"[^a-z0-9]+", " ", limpio.lower()).strip()
        if clave and clave not in vistos:
            vistos.add(clave)
            unicos.append(limpio[:300])
        if len(unicos) >= max_unicos:
            break

    return total_bruto, unicos


def analizar_sentimiento(finbert, titulares: list[str]) -> dict:
    if not titulares:
        return {"noticias_unicas": 0, "sentimiento_medio": 0.0, "pct_positivas": 0.0}

    resultados = finbert(titulares, truncation=True, max_length=512)
    puntuaciones = []
    positivas = 0

    for res in resultados:
        etiqueta = res["label"].lower()
        confianza = float(res["score"])
        if etiqueta == "positive":
            puntuaciones.append(confianza)
            positivas += 1
        elif etiqueta == "negative":
            puntuaciones.append(-confianza)
        else:
            puntuaciones.append(0.0)

    return {
        "noticias_unicas": len(titulares),
        "sentimiento_medio": round(sum(puntuaciones) / len(puntuaciones), 3),
        "pct_positivas": round((positivas / len(titulares)) * 100, 1),
    }


def calcular_zscores(ticker: str, hoy_str: str, sent_actual: float, news_actual: int) -> tuple[float | None, float | None, int]:
    if not os.path.exists(CSV_HISTORICO):
        return None, None, 0

    df_hist = pd.read_csv(CSV_HISTORICO)
    prev = df_hist[(df_hist["ticker"] == ticker) & (df_hist["fecha_dia"] != hoy_str)]
    n_dias = len(prev)

    if n_dias < DIAS_MIN_HISTORIA:
        return None, None, n_dias

    std_sent = float(prev["sentimiento_medio"].std())
    z_sent = (sent_actual - float(prev["sentimiento_medio"].mean())) / std_sent if std_sent > 0.01 else 0.0

    std_news = float(prev["noticias_brutas"].std())
    z_news = (news_actual - float(prev["noticias_brutas"].mean())) / std_news if std_news > 0.5 else 0.0

    return round(z_sent, 2), round(z_news, 2), n_dias


def calcular_impulso_score(
    exceso_2d: float,
    rsi_14: float,
    ratio_vol: float,
    sentimiento: float,
    noticias_brutas: int,
    z_sent: float | None,
    z_news: float | None,
) -> float:
    # 1. Fuerza relativa en 2 días frente al S&P 500 (hasta 30 pts)
    pts_fuerza = min(30.0, max(0.0, (exceso_2d / 6.0) * 30.0))

    # 2. Explosión de volumen institucional (hasta 25 pts)
    pts_vol = min(25.0, max(0.0, ((ratio_vol - 1.0) / 1.5) * 25.0))

    # 3. RSI en zona dulce de arranque 58-72 (hasta 15 pts; penaliza si está sobrecomprado)
    if 58.0 <= rsi_14 <= 72.0:
        pts_rsi = 15.0
    elif 52.0 <= rsi_14 < 58.0:
        pts_rsi = ((rsi_14 - 52.0) / 6.0) * 15.0
    elif 72.0 < rsi_14 <= 80.0:
        pts_rsi = ((80.0 - rsi_14) / 8.0) * 15.0
    else:
        pts_rsi = 0.0

    # 4. Sentimiento positivo en FinBERT (hasta 20 pts)
    if z_sent is not None:
        pts_sent = min(12.0, max(0.0, (sentimiento / 0.5) * 12.0)) + min(8.0, max(0.0, (z_sent / 2.0) * 8.0))
    else:
        pts_sent = min(20.0, max(0.0, (sentimiento / 0.5) * 20.0))

    # 5. Atención mediática del catalizador (hasta 10 pts)
    if z_news is not None:
        pts_news = min(10.0, max(0.0, (z_news / 2.0) * 10.0))
    else:
        pts_news = min(10.0, (noticias_brutas / 20.0) * 10.0)

    return round(pts_fuerza + pts_vol + pts_rsi + pts_sent + pts_news, 1)


# ============================================================
# JUEZ AUTOMÁTICO GEMINI (IMPULSO 1-5 DÍAS)
# ============================================================

def consultar_juez_gemini(fila: dict, titulares: list[str]) -> dict | None:
    if not GEMINI_API_KEY:
        print(f"[{fila['ticker']}] Sin GEMINI_API_KEY; se omite el veredicto IA.")
        return None

    client = genai.Client(api_key=GEMINI_API_KEY)

    if fila["eventos_5y"] > 0:
        resumen_5y = (
            f"En los últimos 5 años tuvo {fila['eventos_5y']} arranques de impulso comparables: "
            f"siguió subiendo a 5 sesiones en el {fila['tasa_cont_5d']}% de los casos ({fila['cont_ok_5y']}/{fila['eventos_5y']}), "
            f"con retorno medio de {fila['retorno_medio_3d']:+.2f}% a 3d, {fila['retorno_medio_5d']:+.2f}% a 5d "
            f"y Alpha medio vs S&P 500 de {fila['alpha_medio_5d']:+.2f}%."
        )
    else:
        resumen_5y = "No hubo arranques con esta combinación de subida y volumen en los últimos 5 años."

    lista_titulares = "\n".join(f"- {t}" for t in titulares[:15]) or "- Sin titulares disponibles"
    nota_earnings = "Sí (posible Post-Earnings Drift)" if fila["cerca_earnings"] else "No"

    prompt = f"""
Actúa como un gestor cuantitativo especializado en momentum a muy corto plazo (1 a 5 sesiones) y finanzas conductuales (subreacción inicial del mercado ante noticias fundamentales positivas).
Evalúa si esta ruptura tiene combustible para seguir subiendo en los próximos 1 a 5 días o si es una trampa/rebote efímero que debes descartar.

REGLAS ESTRICTAS DE DECISIÓN:
- Elige COMPRAR solo si existe un catalizador fundamental claro y reciente (resultados trimestrales mejores de lo esperado, mejora de previsiones/guidance, contrato importante, lanzamiento clave, aprobación regulatoria o mejora fuerte de analistas por datos nuevos) y el movimiento no parece agotado.
- Elige DESCARTAR si la subida es solo un rebote técnico tras una caída grande, un rumor sin confirmar, puro ruido especulativo, o si los titulares no explican por qué sube hoy.
- Elige DESCARTAR si el histórico de 5 años muestra que esta empresa suele desinflarse tras impulsos parecidos (tasa de continuación a 5d inferior al 50% con al menos 4 casos).

DATOS DE {fila['ticker']}:
- Precio actual: ${fila['precio']} | Subida hoy (1d): {fila['ret_1d_pct']:+.2f}% | Subida 2d: {fila['ret_2d_pct']:+.2f}% | Exceso vs SPY 2d: {fila['exceso_2d_pct']:+.2f}%
- RSI (14): {fila['rsi_14']} | Ratio Volumen: {fila['ratio_volumen']}x | Distancia a máximo 52 semanas: {fila['dist_max_52s_pct']:+.1f}%
- Resultados trimestrales recientes: {nota_earnings}
- Sentimiento FinBERT: {fila['sentimiento_medio']:+.3f} ({fila['pct_positivas']}% positivos de {fila['noticias_brutas']} menciones en 48h)
- Histórico 5 años: {resumen_5y}

TITULARES ÚLTIMAS 48H:
{lista_titulares}
""".strip()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=VeredictoImpulso,
            ),
        )
        veredicto = VeredictoImpulso.model_validate_json(response.text)
        datos_json = veredicto.model_dump(mode="json")

        registro_log = {
            "fecha_dia": fila["fecha_dia"],
            "ticker": fila["ticker"],
            "impulso_score": fila["impulso_score"],
            "eventos_5y": fila["eventos_5y"],
            "tasa_cont_5d": fila["tasa_cont_5d"],
            "veredicto": datos_json,
        }
        with open(JSONL_VEREDICTOS, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro_log, ensure_ascii=False) + "\n")

        return datos_json
    except Exception as e:
        print(f"[{fila['ticker']}] Error llamando a Gemini API: {e}")
        return None


def guardar_fila_sin_duplicar(path: str, fila: dict) -> None:
    df_nueva = pd.DataFrame([fila])
    if os.path.exists(path):
        df_actual = pd.read_csv(path)
        mascara = ~((df_actual["fecha_dia"] == fila["fecha_dia"]) & (df_actual["ticker"] == fila["ticker"]))
        df_final = pd.concat([df_actual[mascara], df_nueva], ignore_index=True)
    else:
        df_final = df_nueva
    df_final.to_csv(path, index=False)


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def ejecutar_escaner_impulso() -> None:
    ahora = datetime.now()
    fecha_dia = ahora.strftime("%Y-%m-%d")
    hora = ahora.strftime("%H:%M")

    print(f"\n[IMPULSO 1-5D] Cargando FinBERT y 5 años de SPY ({fecha_dia} {hora})...")
    spy_df = obtener_serie_spy_5y()
    spy_ret_2d = ((float(spy_df["Close"].iloc[-1]) / float(spy_df["Close"].iloc[-3])) - 1) * 100
    finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    print(f"Referencia S&P 500 (SPY) últimos 2 días: {spy_ret_2d:+.2f}%\n")
    resultados_dia = []

    for ticker, nombre in WATCHLIST.items():
        try:
            mkt = calcular_metricas_mercado(ticker, spy_df, spy_ret_2d)
            if not mkt:
                print(f"[{ticker}] Datos insuficientes.")
                continue

            noticias_brutas, titulares_unicos = obtener_titulares(ticker, nombre)
            sent = analizar_sentimiento(finbert, titulares_unicos)
            z_sent, z_news, dias_hist = calcular_zscores(
                ticker, fecha_dia, sent["sentimiento_medio"], noticias_brutas
            )

            score = calcular_impulso_score(
                mkt["exceso_2d_pct"],
                mkt["rsi_14"],
                mkt["ratio_volumen"],
                sent["sentimiento_medio"],
                noticias_brutas,
                z_sent,
                z_news,
            )

            cumple_filtros = (
                score >= UMBRAL_SCORE_ALERTA
                and mkt["exceso_2d_pct"] >= UMBRAL_EXCESO_2D
                and mkt["ret_1d_pct"] > 0.0
                and mkt["ratio_volumen"] >= UMBRAL_VOLUMEN
                and RSI_MIN_IMPULSO <= mkt["rsi_14"] <= RSI_MAX_IMPULSO
                and mkt["sobre_sma20"]
                and sent["sentimiento_medio"] >= UMBRAL_SENTIMIENTO
                and noticias_brutas >= MIN_NOTICIAS_BRUTAS
                and mkt["fundamental"] != "DEBIL"
            )

            if cumple_filtros:
                estado = "ALERTA"
            elif mkt["rsi_14"] > RSI_MAX_IMPULSO and mkt["exceso_2d_pct"] >= UMBRAL_EXCESO_2D:
                estado = "SOBRECOMPRADA"
            else:
                estado = "Normal"

            fila = {
                "fecha_dia": fecha_dia,
                "hora": hora,
                "ticker": ticker,
                "precio": mkt["precio"],
                "ret_1d_pct": mkt["ret_1d_pct"],
                "ret_2d_pct": mkt["ret_2d_pct"],
                "exceso_2d_pct": mkt["exceso_2d_pct"],
                "rsi_14": mkt["rsi_14"],
                "sobre_sma20": mkt["sobre_sma20"],
                "ratio_volumen": mkt["ratio_volumen"],
                "dist_max_52s_pct": mkt["dist_max_52s_pct"],
                "eventos_5y": mkt["eventos_5y"],
                "cont_ok_5y": mkt["cont_ok_5y"],
                "tasa_cont_5d": mkt["tasa_cont_5d"],
                "retorno_medio_3d": mkt["retorno_medio_3d"],
                "retorno_medio_5d": mkt["retorno_medio_5d"],
                "alpha_medio_5d": mkt["alpha_medio_5d"],
                "noticias_brutas": noticias_brutas,
                "noticias_unicas": sent["noticias_unicas"],
                "sentimiento_medio": sent["sentimiento_medio"],
                "pct_positivas": sent["pct_positivas"],
                "z_sent": z_sent if z_sent is not None else "",
                "z_news": z_news if z_news is not None else "",
                "fundamental": mkt["fundamental"],
                "cerca_earnings": mkt["cerca_earnings"],
                "impulso_score": score,
                "estado": estado,
                "ia_decision": "",
                "ia_confianza": "",
                "ia_catalizador": "",
                "ia_motivo": "",
                "titular_top": titulares_unicos[0] if titulares_unicos else "",
            }

            resultados_dia.append((fila, dias_hist, titulares_unicos))
            time.sleep(0.4)

        except Exception as e:
            print(f"[{ticker}] Error procesando activo: {e}")

    resultados_dia.sort(key=lambda item: item[0]["impulso_score"], reverse=True)

    candidatos_ia = [item for item in resultados_dia if item[0]["estado"] == "ALERTA"]
    es_simulacion_prueba = False

    if not candidatos_ia and MODO_PRUEBA_IA and resultados_dia:
        candidatos_ia = [resultados_dia[0]]
        es_simulacion_prueba = True

    veredictos_mostrados = []
    for fila, _, titulares_unicos in candidatos_ia:
        veredicto = consultar_juez_gemini(fila, titulares_unicos)
        if veredicto:
            fila["ia_decision"] = veredicto["decision"]
            fila["ia_confianza"] = veredicto["confianza"]
            fila["ia_catalizador"] = veredicto["tipo_impulso"]
            fila["ia_motivo"] = veredicto["motivo"]

            if not es_simulacion_prueba:
                if veredicto["decision"] == "COMPRAR" and veredicto["confianza"] >= UMBRAL_CONFIANZA_IA:
                    fila["estado"] = "COMPRAR_IA"
                else:
                    fila["estado"] = "DESCARTADA_IA"

            veredictos_mostrados.append((fila, veredicto))
            time.sleep(1.0)

    cabecera = (
        f"{'TICKER':6} | {'SCORE':5} | {'PRECIO':8} | {'vs SPY 2d':9} | "
        f"{'RSI':5} | {'VOL':5} | {'CONT 5Y':13} | {'SENT':6} | {'ESTADO'}"
    )
    print(cabecera)
    print("-" * len(cabecera))

    for fila, _, _ in resultados_dia:
        guardar_fila_sin_duplicar(CSV_HISTORICO, fila)
        if fila["estado"] in ("ALERTA", "COMPRAR_IA", "DESCARTADA_IA"):
            guardar_fila_sin_duplicar(CSV_ALERTAS, fila)

        if fila["eventos_5y"] > 0:
            cont_str = f"{fila['tasa_cont_5d']:4.0f}% ({fila['cont_ok_5y']}/{fila['eventos_5y']})"
        else:
            cont_str = "Sin casos"

        print(
            f"{fila['ticker']:6} | {fila['impulso_score']:5.1f} | "
            f"${fila['precio']:7.2f} | {fila['exceso_2d_pct']:+8.2f}% | "
            f"{fila['rsi_14']:5.1f} | {fila['ratio_volumen']:4.2f}x | "
            f"{cont_str:13} | {fila['sentimiento_medio']:+6.2f} | {fila['estado']}"
        )

    if veredictos_mostrados:
        print("\n=== VEREDICTOS IMPULSO 1-5D (GEMINI JSON) ===")
        lineas_tg = [f"<b>Bot Impulso 1-5d ({fecha_dia})</b>"]

        for fila, v in veredictos_mostrados:
            print(f"\n[{fila['ticker']}] Veredicto JSON:")
            print(json.dumps(v, indent=2, ensure_ascii=False))
            motivo_seguro = html.escape(v["motivo"])
            lineas_tg.append(
                f"• <b>{fila['ticker']}</b> → <b>{v['decision']}</b> "
                f"({v['confianza']}% | {v['tipo_impulso']})\n"
                f"  2d vs SPY: {fila['exceso_2d_pct']:+.2f}% | Vol: {fila['ratio_volumen']}x | "
                f"Cont 5y: {fila['cont_ok_5y']}/{fila['eventos_5y']}\n"
                f"  <i>{motivo_seguro}</i>"
            )

        if not es_simulacion_prueba:
            enviar_telegram_html("\n".join(lineas_tg))
    else:
        print("\nSin alertas de impulso rápido hoy. Histórico actualizado.")
        enviar_telegram_html(f"<b>Bot Impulso 1-5d ({fecha_dia})</b>: ejecutado sin alertas hoy.")


if __name__ == "__main__":
    ejecutar_escaner_impulso()
