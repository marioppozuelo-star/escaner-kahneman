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

# Silencia avisos innecesarios de HuggingFace y carga el archivo .env
hf_logging.set_verbosity_error()
load_dotenv()

# ============================================================
# CONFIGURACIÓN PRINCIPAL
# ============================================================

WATCHLIST = {
    # Tus 12 originales (mantienen su histórico)
    "PYPL": "PayPal",
    "NKE": "Nike",
    "SBUX": "Starbucks",
    "LULU": "Lululemon",
    "CRWD": "CrowdStrike",
    "DIS": "Disney",
    "UBER": "Uber",
    "NFLX": "Netflix",
    "UNH": "UnitedHealth",
    "MCD": "McDonald's",
    "BA": "Boeing",
    "NVDA": "Nvidia",
    # 13 incorporaciones líquidas con alta cobertura mediática
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Google",
    "AMZN": "Amazon",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AMD": "AMD",
    "CRM": "Salesforce",
    "ADBE": "Adobe",
    "COST": "Costco",
    "TGT": "Target",
    "JPM": "JPMorgan",
    "V": "Visa",
}

# Reglas de alerta cuantitativa
UMBRAL_SCORE_ALERTA = 65.0
UMBRAL_EXCESO_3D = -3.5       # Caída mínima vs S&P 500 en 3 sesiones
UMBRAL_SENTIMIENTO = -0.25    # Sentimiento medio de FinBERT claramente negativo
MIN_NOTICIAS_BRUTAS = 8       # Mínimo de menciones recientes
DIAS_MIN_HISTORIA = 10        # Días previos para activar Z-Score propio
DIAS_BLOQUEO_EARNINGS = 3     # Bloquea +/- 3 días alrededor de resultados

# Reglas del histórico de rebotes (5 años)
UMBRAL_RSI_HIST = 38.0        # RSI máximo para considerar una caída pasada similar
HORIZONTE_REBOTE_DIAS = 10    # Sesiones posteriores para medir si rebotó
COOLDOWN_EVENTOS_DIAS = 15    # Separación mínima entre caídas pasadas para no repetir episodios

# Configuración del Juez IA (Gemini API gratuita)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.8-flash"  # Modelo gratuito en AI Studio (alternativa: "gemini-3.5-flash-lite")
UMBRAL_CONFIANZA_IA = 70           # Confianza mínima (0-100) para aprobar compra automática

# Ponlo en True SOLO la primera vez si hoy no hay alertas y quieres probar
# cómo responde Gemini en JSON con la acción más castigada de la lista.
MODO_PRUEBA_IA = False

CSV_HISTORICO = "historico_diario.csv"
CSV_ALERTAS = "alertas.csv"
JSONL_VEREDICTOS = "veredictos_ia.jsonl"

# Opcional: notificaciones a Telegram
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ============================================================
# ESQUEMA JSON ESTRICTO PARA GEMINI
# ============================================================

class Decision(str, Enum):
    COMPRAR = "COMPRAR"
    DESCARTAR = "DESCARTAR"


class TipoCatalizador(str, Enum):
    TEMPORAL = "TEMPORAL"
    ESTRUCTURAL = "ESTRUCTURAL"
    INCIERTO = "INCIERTO"


class VeredictoIA(BaseModel):
    decision: Decision = Field(description="Veredicto final: COMPRAR o DESCARTAR")
    confianza: int = Field(description="Nivel de confianza entera entre 0 y 100")
    tipo_catalizador: TipoCatalizador = Field(
        description="TEMPORAL si es pánico o ruido pasajero; ESTRUCTURAL si daña el negocio; INCIERTO si falta información"
    )
    recorte_previsiones: bool = Field(
        description="True si los titulares indican recorte de guidance, beneficios futuros o fraude"
    )
    motivo: str = Field(
        description="Justificación directa en máximo 2 frases citando los titulares y el histórico de rebotes"
    )


# ============================================================
# FUNCIONES DE DATOS, HISTÓRICO 5 AÑOS Y SENTIMIENTO
# ============================================================

def enviar_telegram(texto: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": texto, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as e:
        print(f"[Aviso] No se pudo enviar a Telegram: {e}")


def obtener_serie_spy_5y() -> pd.DataFrame:
    df = yf.Ticker("SPY").history(period="5y")
    if df.empty or len(df) < 30:
        raise RuntimeError("No se pudieron descargar los 5 años de datos del S&P 500 (SPY).")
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


def analizar_rebotes_5y(df_tk: pd.DataFrame, df_spy: pd.DataFrame) -> dict:
    cierre_tk = df_tk["Close"]
    cierre_spy = df_spy["Close"].reindex(df_tk.index).ffill()

    ret_3d_tk = cierre_tk.pct_change(3) * 100
    ret_3d_spy = cierre_spy.pct_change(3) * 100
    exceso_3d = ret_3d_tk - ret_3d_spy
    rsi = calcular_rsi_wilder(cierre_tk, 14)

    # Rendimiento futuro exacto a HORIZONTE_REBOTE_DIAS sesiones
    fut_tk = ((cierre_tk.shift(-HORIZONTE_REBOTE_DIAS) / cierre_tk) - 1) * 100
    fut_spy = ((cierre_spy.shift(-HORIZONTE_REBOTE_DIAS) / cierre_spy) - 1) * 100

    rebotes_positivos = 0
    retornos_10d = []
    alphas_10d = []
    ultimo_idx = -COOLDOWN_EVENTOS_DIAS

    # Recorre el histórico excluyendo las últimas sesiones que aún no tienen futuro completo
    limite = len(df_tk) - HORIZONTE_REBOTE_DIAS - 1
    for i in range(20, limite):
        ex = exceso_3d.iloc[i]
        r_val = rsi.iloc[i]
        f_tk = fut_tk.iloc[i]
        f_spy = fut_spy.iloc[i]

        if pd.isna(ex) or pd.isna(r_val) or pd.isna(f_tk) or pd.isna(f_spy):
            continue

        if ex <= UMBRAL_EXCESO_3D and r_val <= UMBRAL_RSI_HIST:
            if (i - ultimo_idx) >= COOLDOWN_EVENTOS_DIAS:
                retornos_10d.append(float(f_tk))
                alphas_10d.append(float(f_tk - f_spy))
                if f_tk > 0:
                    rebotes_positivos += 1
                ultimo_idx = i

    total = len(retornos_10d)
    if total == 0:
        return {
            "eventos_5y": 0,
            "rebotes_ok_5y": 0,
            "tasa_rebote_10d": None,
            "retorno_medio_10d": None,
            "alpha_medio_10d": None,
        }

    return {
        "eventos_5y": total,
        "rebotes_ok_5y": rebotes_positivos,
        "tasa_rebote_10d": round((rebotes_positivos / total) * 100, 1),
        "retorno_medio_10d": round(sum(retornos_10d) / total, 2),
        "alpha_medio_10d": round(sum(alphas_10d) / total, 2),
    }


def verificar_earnings_cercanos(tk: yf.Ticker) -> bool:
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
            if abs((f_date - hoy).days) <= DIAS_BLOQUEO_EARNINGS:
                return True
    except Exception:
        return False
    return False


def calcular_metricas_mercado(ticker: str, spy_df: pd.DataFrame, spy_ret_3d: float) -> dict | None:
    tk = yf.Ticker(ticker)
    df = tk.history(period="5y")
    if df.empty or len(df) < 30:
        return None
    df.index = df.index.tz_localize(None)

    cierre = float(df["Close"].iloc[-1])
    ret_3d = ((cierre / float(df["Close"].iloc[-4])) - 1) * 100
    exceso_3d = ret_3d - spy_ret_3d

    rsi_14 = float(calcular_rsi_wilder(df["Close"], 14).iloc[-1])

    vol_actual = float(df["Volume"].iloc[-1])
    vol_media_20d = float(df["Volume"].iloc[-21:-1].mean())
    ratio_vol = vol_actual / vol_media_20d if vol_media_20d > 0 else 1.0

    # Tendencia de 6 meses para avisar a la IA si está en caída libre prolongada
    idx_6m = max(0, len(df) - 126)
    ret_6m = ((cierre / float(df["Close"].iloc[idx_6m])) - 1) * 100

    fundamental_estado = "SIN_DATOS"
    try:
        info = tk.info or {}
        fcf = info.get("freeCashflow")
        ocf = info.get("operatingCashflow")
        mcap = info.get("marketCap") or 0
        if fcf is not None or ocf is not None:
            caja_ok = (fcf is not None and fcf > 0) or (fcf is None and ocf is not None and ocf > 0)
            tamano_ok = mcap == 0 or mcap >= 5_000_000_000
            fundamental_estado = "OK" if (caja_ok and tamano_ok) else "DEBIL"
    except Exception:
        fundamental_estado = "SIN_DATOS"

    hist_5y = analizar_rebotes_5y(df, spy_df)

    return {
        "precio": round(cierre, 2),
        "ret_3d_pct": round(ret_3d, 2),
        "ret_6m_pct": round(ret_6m, 2),
        "exceso_3d_pct": round(exceso_3d, 2),
        "rsi_14": round(rsi_14, 1),
        "ratio_volumen": round(ratio_vol, 2),
        "fundamental": fundamental_estado,
        "cerca_earnings": verificar_earnings_cercanos(tk),
        **hist_5y,
    }


def obtener_titulares(ticker: str, nombre: str, dias: int = 3, max_unicos: int = 20) -> tuple[int, list[str]]:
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
        return {"noticias_unicas": 0, "sentimiento_medio": 0.0, "pct_negativas": 0.0}

    resultados = finbert(titulares, truncation=True, max_length=512)
    puntuaciones = []
    negativas = 0

    for res in resultados:
        etiqueta = res["label"].lower()
        confianza = float(res["score"])
        if etiqueta == "positive":
            puntuaciones.append(confianza)
        elif etiqueta == "negative":
            puntuaciones.append(-confianza)
            negativas += 1
        else:
            puntuaciones.append(0.0)

    return {
        "noticias_unicas": len(titulares),
        "sentimiento_medio": round(sum(puntuaciones) / len(puntuaciones), 3),
        "pct_negativas": round((negativas / len(titulares)) * 100, 1),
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


def calcular_kahneman_score(
    exceso_3d: float,
    rsi_14: float,
    ratio_vol: float,
    sentimiento: float,
    noticias_brutas: int,
    z_sent: float | None,
    z_news: float | None,
) -> float:
    pts_caida = min(30.0, max(0.0, (-exceso_3d / 8.0) * 30.0))
    pts_rsi = min(15.0, max(0.0, ((45.0 - rsi_14) / 20.0) * 15.0))
    pts_vol = min(10.0, max(0.0, ((ratio_vol - 1.0) / 1.0) * 10.0))

    if z_sent is not None:
        pts_sent = min(15.0, max(0.0, (-sentimiento / 0.6) * 15.0)) + min(10.0, max(0.0, (-z_sent / 2.0) * 10.0))
    else:
        pts_sent = min(25.0, max(0.0, (-sentimiento / 0.6) * 25.0))

    if z_news is not None:
        pts_news = min(20.0, max(0.0, (z_news / 2.0) * 20.0))
    else:
        pts_news = min(20.0, (noticias_brutas / 25.0) * 20.0)

    return round(pts_caida + pts_rsi + pts_vol + pts_sent + pts_news, 1)


# ============================================================
# JUEZ AUTOMÁTICO GEMINI (SALIDA JSON ESTRUCTURADA)
# ============================================================

def consultar_juez_gemini(fila: dict, titulares: list[str]) -> dict | None:
    if not GEMINI_API_KEY:
        print(f"[{fila['ticker']}] Sin GEMINI_API_KEY en .env; se omite el veredicto IA.")
        return None

    client = genai.Client(api_key=GEMINI_API_KEY)

    if fila["eventos_5y"] > 0:
        resumen_5y = (
            f"En los últimos 5 años sufrió {fila['eventos_5y']} caídas comparables: "
            f"rebotó en positivo el {fila['tasa_rebote_10d']}% de las veces ({fila['rebotes_ok_5y']}/{fila['eventos_5y']}) "
            f"a {HORIZONTE_REBOTE_DIAS} sesiones, con retorno medio de {fila['retorno_medio_10d']:+.2f}% "
            f"y Alpha medio frente al S&P 500 de {fila['alpha_medio_10d']:+.2f}%."
        )
    else:
        resumen_5y = "No hubo caídas pasadas de esta magnitud con RSI bajo en los últimos 5 años."

    lista_titulares = "\n".join(f"- {t}" for t in titulares[:15]) or "- Sin titulares disponibles"

    prompt = f"""
Actúa como un gestor cuantitativo conservador especializado en finanzas conductuales (reversión a la media tras sobrerreacciones emocionales).
Evalúa si esta caída representa una oportunidad temporal de compra a {HORIZONTE_REBOTE_DIAS}-20 sesiones o una trampa de valor que debes descartar.

REGLAS ESTRICTAS DE DECISIÓN:
- Elige DESCARTAR si los titulares muestran daño estructural: recorte oficial de previsiones (guidance), fraude contable, pérdida de un cliente/contrato vital, problemas graves de liquidez o caída prolongada de varios meses sin catalizador claro.
- Elige DESCARTAR si los titulares no explican el motivo de la caída o si el histórico de 5 años muestra que la acción suele seguir cayendo tras desplomes similares (tasa de rebote menor al 50% con al menos 4 casos).
- Elige COMPRAR solo si el castigo parece una sobrerreacción temporal del mercado (polémica puntual, multa menor, arrastre sectorial, rebaja aislada de analista) apoyada por un negocio sano y un histórico favorable o neutro.

DATOS DE {fila['ticker']}:
- Precio actual: ${fila['precio']} | Caída 3d: {fila['ret_3d_pct']:+.2f}% | Exceso vs SPY 3d: {fila['exceso_3d_pct']:+.2f}%
- Tendencia últimos 6 meses: {fila['ret_6m_pct']:+.2f}%
- RSI (14): {fila['rsi_14']} | Ratio Volumen: {fila['ratio_volumen']}x | Salud financiera: {fila['fundamental']}
- Sentimiento FinBERT: {fila['sentimiento_medio']:+.3f} ({fila['pct_negativas']}% titulares negativos de {fila['noticias_brutas']} menciones)
- Histórico 5 años: {resumen_5y}

TITULARES RECIENTES:
{lista_titulares}
""".strip()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=VeredictoIA,
            ),
        )
        veredicto = VeredictoIA.model_validate_json(response.text)
        datos_json = veredicto.model_dump(mode="json")

        # Registra el JSON crudo en un log histórico para auditar el criterio de la IA
        registro_log = {
            "fecha_dia": fila["fecha_dia"],
            "ticker": fila["ticker"],
            "kahneman_score": fila["kahneman_score"],
            "eventos_5y": fila["eventos_5y"],
            "tasa_rebote_10d": fila["tasa_rebote_10d"],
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

def ejecutar_escaner() -> None:
    ahora = datetime.now()
    fecha_dia = ahora.strftime("%Y-%m-%d")
    hora = ahora.strftime("%H:%M")

    print(f"\nCargando FinBERT y 5 años de histórico SPY ({fecha_dia} {hora})...")
    spy_df = obtener_serie_spy_5y()
    spy_ret_3d = ((float(spy_df["Close"].iloc[-1]) / float(spy_df["Close"].iloc[-4])) - 1) * 100
    finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    print(f"Referencia S&P 500 (SPY) últimos 3 días: {spy_ret_3d:+.2f}%\n")
    resultados_dia = []

    for ticker, nombre in WATCHLIST.items():
        try:
            mkt = calcular_metricas_mercado(ticker, spy_df, spy_ret_3d)
            if not mkt:
                print(f"[{ticker}] Datos insuficientes.")
                continue

            noticias_brutas, titulares_unicos = obtener_titulares(ticker, nombre)
            sent = analizar_sentimiento(finbert, titulares_unicos)
            z_sent, z_news, dias_hist = calcular_zscores(
                ticker, fecha_dia, sent["sentimiento_medio"], noticias_brutas
            )

            score = calcular_kahneman_score(
                mkt["exceso_3d_pct"],
                mkt["rsi_14"],
                mkt["ratio_volumen"],
                sent["sentimiento_medio"],
                noticias_brutas,
                z_sent,
                z_news,
            )

            cumple_filtros = (
                score >= UMBRAL_SCORE_ALERTA
                and mkt["exceso_3d_pct"] <= UMBRAL_EXCESO_3D
                and sent["sentimiento_medio"] <= UMBRAL_SENTIMIENTO
                and noticias_brutas >= MIN_NOTICIAS_BRUTAS
                and mkt["fundamental"] != "DEBIL"
                and not mkt["cerca_earnings"]
            )

            if cumple_filtros:
                estado = "ALERTA"
            elif mkt["cerca_earnings"] and score >= UMBRAL_SCORE_ALERTA:
                estado = "BLOQ_EARNINGS"
            elif mkt["fundamental"] == "DEBIL" and score >= UMBRAL_SCORE_ALERTA:
                estado = "BLOQ_CAJA"
            else:
                estado = "Normal"

            fila = {
                "fecha_dia": fecha_dia,
                "hora": hora,
                "ticker": ticker,
                "precio": mkt["precio"],
                "ret_3d_pct": mkt["ret_3d_pct"],
                "ret_6m_pct": mkt["ret_6m_pct"],
                "exceso_3d_pct": mkt["exceso_3d_pct"],
                "rsi_14": mkt["rsi_14"],
                "ratio_volumen": mkt["ratio_volumen"],
                "eventos_5y": mkt["eventos_5y"],
                "rebotes_ok_5y": mkt["rebotes_ok_5y"],
                "tasa_rebote_10d": mkt["tasa_rebote_10d"],
                "retorno_medio_10d": mkt["retorno_medio_10d"],
                "alpha_medio_10d": mkt["alpha_medio_10d"],
                "noticias_brutas": noticias_brutas,
                "noticias_unicas": sent["noticias_unicas"],
                "sentimiento_medio": sent["sentimiento_medio"],
                "pct_negativas": sent["pct_negativas"],
                "z_sent": z_sent if z_sent is not None else "",
                "z_news": z_news if z_news is not None else "",
                "fundamental": mkt["fundamental"],
                "cerca_earnings": mkt["cerca_earnings"],
                "kahneman_score": score,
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

    resultados_dia.sort(key=lambda item: item[0]["kahneman_score"], reverse=True)

    # Identifica candidatos para el Juez Gemini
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
            fila["ia_catalizador"] = veredicto["tipo_catalizador"]
            fila["ia_motivo"] = veredicto["motivo"]

            if not es_simulacion_prueba:
                if veredicto["decision"] == "COMPRAR" and veredicto["confianza"] >= UMBRAL_CONFIANZA_IA:
                    fila["estado"] = "COMPRAR_IA"
                else:
                    fila["estado"] = "DESCARTADA_IA"

            veredictos_mostrados.append((fila, veredicto))
            time.sleep(1.0)  # Respeta el límite de peticiones por minuto del nivel gratuito

    # Guarda todo en historico_diario.csv e imprime tabla
    cabecera = (
        f"{'TICKER':6} | {'SCORE':5} | {'PRECIO':8} | {'vs SPY':7} | "
        f"{'RSI':5} | {'REBOTE 5Y':13} | {'SENT':6} | {'MODO':11} | {'ESTADO'}"
    )
    print(cabecera)
    print("-" * len(cabecera))

    for fila, dias_hist, _ in resultados_dia:
        guardar_fila_sin_duplicar(CSV_HISTORICO, fila)
        if fila["estado"] in ("ALERTA", "COMPRAR_IA", "DESCARTADA_IA"):
            guardar_fila_sin_duplicar(CSV_ALERTAS, fila)

        modo = "Z-Score" if dias_hist >= DIAS_MIN_HISTORIA else f"Base {dias_hist}/{DIAS_MIN_HISTORIA}"
        if fila["eventos_5y"] > 0:
            rebote_str = f"{fila['tasa_rebote_10d']:4.0f}% ({fila['rebotes_ok_5y']}/{fila['eventos_5y']})"
        else:
            rebote_str = "Sin casos"

        print(
            f"{fila['ticker']:6} | {fila['kahneman_score']:5.1f} | "
            f"${fila['precio']:7.2f} | {fila['exceso_3d_pct']:+6.2f}% | "
            f"{fila['rsi_14']:5.1f} | {rebote_str:13} | "
            f"{fila['sentimiento_medio']:+6.2f} | {modo:11} | {fila['estado']}"
        )

    if veredictos_mostrados:
        titulo_bloque = (
            "\n=== PRUEBA DEL JUEZ GEMINI (MODO_PRUEBA_IA = True) ==="
            if es_simulacion_prueba
            else "\n=== VEREDICTOS AUTOMÁTICOS DE GEMINI (JSON) ==="
        )
        print(titulo_bloque)
        resumen_tg = [f"*Veredictos IA Kahneman ({fecha_dia})*"]

        for fila, veredicto in veredictos_mostrados:
            print(f"\n[{fila['ticker']}] Veredicto JSON:")
            print(json.dumps(veredicto, indent=2, ensure_ascii=False))
            resumen_tg.append(
                f"- *{fila['ticker']}* -> *{veredicto['decision']}* ({veredicto['confianza']}% | {veredicto['tipo_catalizador']})\n"
                f"  Rebotes 5y: {fila['rebotes_ok_5y']}/{fila['eventos_5y']} | _{veredicto['motivo']}_"
            )

        if not es_simulacion_prueba:
            enviar_telegram("\n".join(resumen_tg))
    else:
        print("\nSin alertas de sobrerreacción hoy. Histórico actualizado.")
        enviar_telegram(f"Escáner Kahneman ({fecha_dia}): ejecutado sin alertas hoy.")


if __name__ == "__main__":
    ejecutar_escaner()
