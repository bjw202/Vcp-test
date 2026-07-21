# -*- coding: utf-8 -*-
"""vcp_detector.py — 3층 구조 VCP(Volatility Contraction Pattern) 탐지기.

주기성이 불규칙하고 peak/valley가 들쭉날쭉한 실제 일봉 차트에서도 동작하도록
세 개의 독립적인 층으로 구성한다.

    Layer A (필수) : 주기 무관 수축 코어
        log(close)를 EMA(20)로 detrend한 잔차(osc)의 진폭 포락선
        (rolling 사분위 범위 q90-q10, 병행으로 rolling ATR)에 대해
        log(진폭) ~ 시간 Theil-Sen 회귀 기울기 λ를 구하고,
        신뢰구간 상한 < 0 이면 유의한 수축으로 판정한다.
        거래량도 동일 절차로 λ_volume을 산출해 수축 동반을 확인한다.

    Layer B (필수) : ATR 적응형 ZigZag 스윙 검출
        반전 임계값 = 현재 ATR × k (동적)로 피벗을 찾고,
        고점→저점 낙폭 시퀀스 d1, d2, ... 에서
        연속 낙폭 비율 d(i+1)/d(i) < 0.8 인 수축이 2회 이상이면 통과.
        k=1.5 / k=2.0 두 값의 판정이 일치할 때만 통과하는 앙상블 옵션 제공.

    Layer C (소프트) : 스펙트럼 피처 (가중 점수만 기여, 판정에는 불참)
        ACF 첫 유의 피크로 지배 주기 추정,
        전/후반부 스펙트럼 엔트로피 비교(후반 감소 시 가점),
        Hanning 윈도우 FFT의 8~30일 대역 집중도.

최종 판정: Layer A AND Layer B (필수) / Layer C는 soft score로 가중 합산.
결과는 VCPResult dataclass로 반환한다.

의존성: numpy, pandas, scipy, matplotlib
실행:   python vcp_detector.py   → 합성 데이터 3종(4케이스) 검증 표 출력 + PNG 저장
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal, stats

import matplotlib

if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 색상 (Okabe-Ito 색약 안전 팔레트)
# ---------------------------------------------------------------------------
C_PRICE = "#6b7280"   # 가격선: 중립 회색
C_BLUE = "#0072B2"    # 저점 피벗 / 진폭 포락선 / 전반부 스펙트럼
C_ORANGE = "#E69F00"  # Theil-Sen 회귀선
C_VERM = "#D55E00"    # 고점 피벗 / 후반부 스펙트럼
C_GREEN = "#009E73"   # ZigZag 연결선
C_VOL = "#c3c8d0"     # 거래량 막대


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
@dataclass
class VCPConfig:
    """탐지기 하이퍼파라미터 모음."""

    # Layer A
    ema_span: int = 20            # detrend용 EMA 기간
    amp_window: int = 12          # 진폭 프록시 rolling 윈도우 (일)
    q_hi: float = 0.90            # 사분위 범위 상단
    q_lo: float = 0.10            # 사분위 범위 하단
    atr_window: int = 14          # ATR 기간
    ci_alpha: float = 0.95        # Theil-Sen 신뢰구간 수준
    min_obs: int = 40             # 회귀 최소 표본 수

    # Layer B
    zigzag_k: float = 1.8         # 기본 반전 임계 배수 (× ATR)
    ensemble_ks: tuple = (1.5, 2.0)
    contraction_ratio: float = 0.8  # d(i+1)/d(i) 상한
    min_contractions: int = 2       # 필요한 수축 횟수
    sig_atr_mult: float = 3.0       # 유의 낙폭 하한 = 이 배수 × median(ATR/close)
    reexpansion_tol: float = 1.25   # 허용되는 최대 재확장 비율 (노이즈 허용치)
    final_shrink: float = 0.6       # 마지막 낙폭 ≤ 첫 낙폭 × 이 값

    # Layer C
    acf_max_lag: int = 60         # ACF 탐색 최대 lag
    band: tuple = (8.0, 30.0)     # FFT 관심 주기 대역 (일)

    # 스코어 가중치
    w_hard: float = 0.6           # A∧B 통과 시 기본 점수
    w_soft: float = 0.4           # Layer C soft score 가중
    w_entropy: float = 0.35
    w_band: float = 0.35
    w_period: float = 0.30


# ---------------------------------------------------------------------------
# 결과 컨테이너
# ---------------------------------------------------------------------------
@dataclass
class VCPResult:
    """VCP 탐지 결과.

    Attributes:
        lambda_price:    가격 진폭(log q-range)의 Theil-Sen 기울기 λ_price
        lambda_price_ci: λ_price 신뢰구간 (하한, 상한)
        lambda_atr:      ATR 기반 진폭의 보조 기울기 (진단용)
        lambda_volume:   거래량(log rolling median)의 기울기 λ_volume
        lambda_volume_ci: λ_volume 신뢰구간
        drawdowns:       ZigZag 고점→저점 낙폭 시퀀스 d1, d2, ... (비율)
        contraction_ratios: 연속 낙폭 비율 d(i+1)/d(i)
        n_contractions:  기준(<0.8)을 만족한 연속 수축 횟수
        dominant_period: ACF 첫 유의 피크로 추정한 지배 주기 (일, 없으면 None)
        entropy_first:   전반부 정규화 스펙트럼 엔트로피
        entropy_second:  후반부 정규화 스펙트럼 엔트로피
        entropy_delta:   전반부 − 후반부 (양수 = 후반 질서화 → 가점)
        band_concentration: 8~30일 대역 파워 집중도 (0~1)
        soft_score:      Layer C 가중 soft score (0~1)
        score:           최종 점수 = w_hard·(A∧B) + w_soft·soft
        layer_a_pass:    Layer A 통과 여부
        layer_b_pass:    Layer B 통과 여부 (기본 k)
        layer_b_ensemble_pass: k=1.5와 k=2.0 판정 일치(둘 다 통과) 여부
        detected:        최종 판정 (A AND B)
        diagnostics:     시각화용 중간 산출물 (osc, 포락선, 피벗 등)
    """

    lambda_price: float
    lambda_price_ci: tuple
    lambda_atr: float
    lambda_volume: float
    lambda_volume_ci: tuple
    drawdowns: list
    contraction_ratios: list
    n_contractions: int
    dominant_period: Optional[float]
    entropy_first: float
    entropy_second: float
    entropy_delta: float
    band_concentration: float
    soft_score: float
    score: float
    layer_a_pass: bool
    layer_b_pass: bool
    layer_b_ensemble_pass: bool
    detected: bool
    diagnostics: dict = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------
def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """True Range의 rolling 평균으로 ATR(가격 단위)을 계산한다."""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=1).mean()


def detrend_osc(close: pd.Series, span: int = 20) -> pd.Series:
    """log(close)에서 EMA(span)를 뺀 잔차(osc)를 반환한다 (detrend)."""
    lc = np.log(close)
    ema = lc.ewm(span=span, adjust=False).mean()
    return lc - ema


def theil_sen_log_slope(values: np.ndarray, alpha: float = 0.95,
                        min_obs: int = 40) -> Optional[dict]:
    """log(values)를 시간 인덱스에 대해 Theil-Sen 회귀한다.

    비양수/NaN은 제외하며, 유효 표본이 min_obs 미만이면 None.
    반환 dict: slope(λ), lo/hi(신뢰구간), intercept, t(사용한 시점), logy.
    """
    y = np.asarray(values, dtype=float)
    t = np.arange(len(y), dtype=float)
    mask = np.isfinite(y) & (y > 0)
    if mask.sum() < min_obs:
        return None
    logy, tt = np.log(y[mask]), t[mask]
    res = stats.theilslopes(logy, tt, alpha=alpha)
    return {"slope": float(res.slope), "lo": float(res.low_slope),
            "hi": float(res.high_slope), "intercept": float(res.intercept),
            "t": tt, "logy": logy}


# ---------------------------------------------------------------------------
# Layer A — 주기 무관 수축 코어
# ---------------------------------------------------------------------------
def layer_a(df: pd.DataFrame, cfg: VCPConfig) -> dict:
    """진폭 포락선의 로그-기울기(λ)로 변동성 수축을 판정한다.

    - osc = log(close) − EMA(20)  (주기를 가정하지 않는 detrend)
    - 진폭 프록시 1: osc의 rolling(12일) q90 − q10
    - 진폭 프록시 2: rolling ATR / close (보조 진단)
    - log(진폭) ~ t Theil-Sen 기울기 λ_price, 신뢰구간 상한 < 0 → 유의한 수축
    - 거래량: log(rolling median) 기울기 λ_volume < 0 → 수축 동반 확인
    """
    osc = detrend_osc(df["close"], cfg.ema_span)
    q_hi = osc.rolling(cfg.amp_window).quantile(cfg.q_hi)
    q_lo = osc.rolling(cfg.amp_window).quantile(cfg.q_lo)
    amp = (q_hi - q_lo).clip(lower=1e-6)

    atr_rel = (compute_atr(df, cfg.atr_window) / df["close"]).clip(lower=1e-8)
    vol_med = df["volume"].rolling(cfg.amp_window).median()

    fit_amp = theil_sen_log_slope(amp.values, cfg.ci_alpha, cfg.min_obs)
    fit_atr = theil_sen_log_slope(atr_rel.values, cfg.ci_alpha, cfg.min_obs)
    fit_vol = theil_sen_log_slope(vol_med.values, cfg.ci_alpha, cfg.min_obs)

    lam_p = fit_amp["slope"] if fit_amp else np.nan
    ci_p = (fit_amp["lo"], fit_amp["hi"]) if fit_amp else (np.nan, np.nan)
    lam_a = fit_atr["slope"] if fit_atr else np.nan
    lam_v = fit_vol["slope"] if fit_vol else np.nan
    ci_v = (fit_vol["lo"], fit_vol["hi"]) if fit_vol else (np.nan, np.nan)

    # 판정: 가격 진폭 수축이 통계적으로 유의(CI 상한 < 0)하고
    #        거래량 기울기도 음수(수축 동반)여야 통과.
    passed = bool(fit_amp is not None and ci_p[1] < 0.0
                  and np.isfinite(lam_v) and lam_v < 0.0)

    return {"passed": passed, "lambda_price": lam_p, "ci_price": ci_p,
            "lambda_atr": lam_a, "lambda_volume": lam_v, "ci_volume": ci_v,
            "osc": osc, "amp": amp, "atr_rel": atr_rel, "vol_med": vol_med,
            "fit_amp": fit_amp, "fit_vol": fit_vol}


# ---------------------------------------------------------------------------
# Layer B — ATR 적응형 ZigZag
# ---------------------------------------------------------------------------
def zigzag_atr(df: pd.DataFrame, atr: pd.Series, k: float) -> list:
    """반전 임계값을 '현재 ATR × k'로 두는 적응형 ZigZag 피벗 검출.

    고정 % 임계값과 달리 변동성이 줄면 임계값도 줄어들어,
    수축 후반의 작은 스윙도 놓치지 않고 초반의 노이즈는 걸러진다.

    Returns:
        [(index_pos, price, 'H' or 'L'), ...] 시간순 피벗 리스트.
    """
    high, low = df["high"].values, df["low"].values
    thr_arr = (k * atr).values
    n = len(df)
    pivots = []
    trend = 0                      # 0: 미정, +1: 상승 추적, -1: 하락 추적
    max_i, max_p = 0, high[0]
    min_i, min_p = 0, low[0]

    for i in range(1, n):
        thr = thr_arr[i]
        if trend == 0:
            if high[i] > max_p:
                max_i, max_p = i, high[i]
            if low[i] < min_p:
                min_i, min_p = i, low[i]
            if max_p - low[i] >= thr:
                pivots.append((max_i, max_p, "H"))
                trend, min_i, min_p = -1, i, low[i]
            elif high[i] - min_p >= thr:
                pivots.append((min_i, min_p, "L"))
                trend, max_i, max_p = 1, i, high[i]
        elif trend == 1:           # 고점 갱신 중
            if high[i] > max_p:
                max_i, max_p = i, high[i]
            elif max_p - low[i] >= thr:
                pivots.append((max_i, max_p, "H"))
                trend, min_i, min_p = -1, i, low[i]
        else:                      # 저점 갱신 중
            if low[i] < min_p:
                min_i, min_p = i, low[i]
            elif high[i] - min_p >= thr:
                pivots.append((min_i, min_p, "L"))
                trend, max_i, max_p = 1, i, high[i]

    # 마지막 잠정 극값을 닫아준다 (미확정이지만 시각화/시퀀스 연속성용)
    if trend == 1:
        pivots.append((max_i, max_p, "H"))
    elif trend == -1:
        pivots.append((min_i, min_p, "L"))
    return pivots


def drawdown_sequence(pivots: list) -> list:
    """피벗 리스트에서 고점→저점 낙폭 d = (H−L)/H 시퀀스를 추출한다.

    Returns:
        [(h_idx, l_idx, d), ...] 시간순.
    """
    out = []
    for (i1, p1, t1), (i2, p2, t2) in zip(pivots[:-1], pivots[1:]):
        if t1 == "H" and t2 == "L" and p1 > 0:
            d = (p1 - p2) / p1
            if d > 0:
                out.append((i1, i2, d))
    return out


def contraction_stats(drawdowns: list, cfg: VCPConfig,
                      atr_floor: float) -> tuple:
    """유의 낙폭만 남긴 뒤 수축 횟수와 비율 시퀀스를 계산한다.

    ATR 적응형 ZigZag는 수축 후반에 임계값 자체가 작아져 노이즈 수준
    (d ≈ k·ATR)의 스윙을 계속 피벗으로 잡는다. 이런 노이즈 플로어 스윙끼리의
    낙폭 비율은 1 근처로 포화되므로, 먼저 d ≥ atr_floor 인 '유의 낙폭'만
    남기고 그 위에서 수축을 판정한다.

    통과 조건 (모두 만족):
        1) d(i+1)/d(i) < contraction_ratio 인 수축 스텝 ≥ min_contractions
        2) 재확장 없음: 모든 비율 ≤ reexpansion_tol (노이즈 허용치)
        3) 마지막 낙폭 ≤ 첫 낙폭 × final_shrink (전체적으로 좁아졌는가)

    Returns:
        (significant_drawdowns, ratios, n_contractions, passed)
    """
    sig = [(i1, i2, d) for i1, i2, d in drawdowns if d >= atr_floor]
    ds = [d for _, _, d in sig]
    ratios = [ds[i + 1] / ds[i] for i in range(len(ds) - 1)]
    n_contr = sum(r < cfg.contraction_ratio for r in ratios)
    passed = bool(ratios
                  and n_contr >= cfg.min_contractions
                  and max(ratios) <= cfg.reexpansion_tol
                  and ds[-1] <= cfg.final_shrink * ds[0])
    return sig, ratios, n_contr, passed


def layer_b(df: pd.DataFrame, cfg: VCPConfig, k: Optional[float] = None) -> dict:
    """ATR 적응형 ZigZag로 낙폭 수축 시퀀스를 판정한다.

    통과 조건: 유의 낙폭 기준 수축 횟수 ≥ min_contractions,
    연속 낙폭 비율 < 0.8, 재확장 없음 (contraction_stats 참조).
    """
    k = cfg.zigzag_k if k is None else k
    atr = compute_atr(df, cfg.atr_window)
    pivots = zigzag_atr(df, atr, k)
    dds = drawdown_sequence(pivots)
    atr_floor = cfg.sig_atr_mult * float((atr / df["close"]).median())
    sig, ratios, n_contr, passed = contraction_stats(dds, cfg, atr_floor)
    return {"passed": passed, "pivots": pivots, "drawdowns": sig,
            "all_drawdowns": dds, "ratios": ratios,
            "n_contractions": n_contr, "atr_floor": atr_floor, "k": k}


def layer_b_ensemble(df: pd.DataFrame, cfg: VCPConfig) -> dict:
    """k=1.5, k=2.0 두 임계값의 판정이 모두 통과일 때만 통과하는 앙상블."""
    results = {k: layer_b(df, cfg, k=k) for k in cfg.ensemble_ks}
    passed = all(r["passed"] for r in results.values())
    return {"passed": passed, "results": results}


# ---------------------------------------------------------------------------
# Layer C — 스펙트럼 소프트 피처
# ---------------------------------------------------------------------------
def acf_dominant_period(x: np.ndarray, max_lag: int = 60) -> Optional[float]:
    """ACF의 첫 번째 유의 피크(lag ≥ 2, |acf| > 1.96/√N)로 지배 주기를 추정.

    FFT 단일 최대 피크 방식보다 주기 지터에 강건하다.
    유의 피크가 없으면 None (뚜렷한 주기 없음).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return None
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[n - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    conf = 1.96 / np.sqrt(n)
    seg = ac[: min(max_lag, n // 2) + 1]
    peaks, _ = signal.find_peaks(seg)
    for p in peaks:
        if p >= 2 and seg[p] > conf:
            return float(p)
    return None


def spectral_entropy(x: np.ndarray) -> float:
    """Hanning 윈도우 periodogram 기반 정규화 스펙트럼 엔트로피 (0~1).

    1에 가까울수록 백색잡음(무질서), 낮을수록 소수 주파수에 집중(질서).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 16:
        return 1.0
    _, p = signal.periodogram(x - x.mean(), window="hann")
    p = p[1:]
    total = p.sum()
    if total <= 0:
        return 1.0
    p = p / total
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def band_concentration(x: np.ndarray, band: tuple = (8.0, 30.0)) -> float:
    """Hanning 윈도우 FFT 파워 중 주기 band(일) 대역이 차지하는 비율 (0~1)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 32:
        return 0.0
    f, p = signal.periodogram(x - x.mean(), window="hann")
    f, p = f[1:], p[1:]
    total = p.sum()
    if total <= 0:
        return 0.0
    periods = 1.0 / f
    mask = (periods >= band[0]) & (periods <= band[1])
    return float(p[mask].sum() / total)


def layer_c(osc: pd.Series, cfg: VCPConfig) -> dict:
    """스펙트럼 소프트 피처를 계산해 0~1 가중 점수를 만든다.

    - 지배 주기: ACF 첫 유의 피크. 관심 대역(8~30일) 안이면 만점.
    - 엔트로피: 전반부 대비 후반부 감소(질서화)량에 비례해 가점.
    - 대역 집중도: 8~30일 대역 파워 비율 그대로 사용.
    """
    x = osc.values[np.isfinite(osc.values)]
    half = len(x) // 2
    ent1 = spectral_entropy(x[:half])
    ent2 = spectral_entropy(x[half:])
    delta = ent1 - ent2

    period = acf_dominant_period(x, cfg.acf_max_lag)
    conc = band_concentration(x, cfg.band)

    if period is None:
        s_period = 0.0
    elif cfg.band[0] <= period <= cfg.band[1]:
        s_period = 1.0
    else:
        s_period = 0.3
    s_entropy = float(np.clip(delta * 10.0, 0.0, 1.0))  # Δ0.1이면 만점
    s_band = float(np.clip(conc, 0.0, 1.0))

    soft = (cfg.w_entropy * s_entropy + cfg.w_band * s_band
            + cfg.w_period * s_period)
    return {"dominant_period": period, "entropy_first": ent1,
            "entropy_second": ent2, "entropy_delta": delta,
            "band_concentration": conc, "soft_score": soft}


# ---------------------------------------------------------------------------
# 최종 탐지기
# ---------------------------------------------------------------------------
def detect_vcp(df: pd.DataFrame, cfg: Optional[VCPConfig] = None,
               use_ensemble: bool = False) -> VCPResult:
    """3층 구조 VCP 탐지를 수행한다.

    Args:
        df: 컬럼 open/high/low/close/volume 을 가진 일봉 DataFrame.
        cfg: 하이퍼파라미터 (기본 VCPConfig()).
        use_ensemble: True면 Layer B에 k=1.5/2.0 일치 조건을 추가로 요구.

    Returns:
        VCPResult. detected = Layer A ∧ Layer B (+옵션 앙상블),
        score = w_hard·hard + w_soft·soft_score.
    """
    cfg = cfg or VCPConfig()
    a = layer_a(df, cfg)
    b = layer_b(df, cfg)
    b_ens = layer_b_ensemble(df, cfg)
    c = layer_c(a["osc"], cfg)

    b_pass = b["passed"] and (b_ens["passed"] if use_ensemble else True)
    hard = a["passed"] and b_pass
    hard_partial = 1.0 if hard else (0.3 if (a["passed"] or b_pass) else 0.0)
    score = cfg.w_hard * hard_partial + cfg.w_soft * c["soft_score"]

    return VCPResult(
        lambda_price=a["lambda_price"],
        lambda_price_ci=a["ci_price"],
        lambda_atr=a["lambda_atr"],
        lambda_volume=a["lambda_volume"],
        lambda_volume_ci=a["ci_volume"],
        drawdowns=[round(d, 4) for _, _, d in b["drawdowns"]],
        contraction_ratios=[round(r, 3) for r in b["ratios"]],
        n_contractions=b["n_contractions"],
        dominant_period=c["dominant_period"],
        entropy_first=c["entropy_first"],
        entropy_second=c["entropy_second"],
        entropy_delta=c["entropy_delta"],
        band_concentration=c["band_concentration"],
        soft_score=c["soft_score"],
        score=score,
        layer_a_pass=a["passed"],
        layer_b_pass=b["passed"],
        layer_b_ensemble_pass=b_ens["passed"],
        detected=bool(hard),
        diagnostics={"layer_a": a, "layer_b": b, "layer_b_ensemble": b_ens,
                     "layer_c": c},
    )


# ---------------------------------------------------------------------------
# 합성 데이터 생성
# ---------------------------------------------------------------------------
def _to_ohlcv(log_close: np.ndarray, volume: np.ndarray, seed: int,
              start: str = "2025-01-02") -> pd.DataFrame:
    """log(close) 경로와 거래량으로부터 그럴듯한 OHLCV DataFrame을 만든다."""
    rng = np.random.default_rng(seed + 1000)
    close = np.exp(log_close)
    n = len(close)
    up = np.abs(rng.normal(0, 0.006, n)) + 0.002
    dn = np.abs(rng.normal(0, 0.006, n)) + 0.002
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * np.exp(rng.normal(0, 0.003, n - 1))
    high = np.maximum.reduce([close * np.exp(up), open_, close])
    low = np.minimum.reduce([close * np.exp(-dn), open_, close])
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": volume}, index=idx)


def make_ideal_vcp(n: int = 180, seed: int = 42) -> pd.DataFrame:
    """케이스 1 — 이상적 VCP: 감쇠 진동 + 감소 거래량 + 소량의 노이즈."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    period, tau = 20.0, 60.0
    amp = 0.10 * np.exp(-t / tau)
    osc = amp * np.sin(2 * np.pi * t / period + 0.4)
    lp = np.log(100.0) + 0.0004 * t + osc + rng.normal(0, 0.003, n)
    vol = (1.2e6 * np.exp(-t / 150.0)
           * (1.0 + 3.0 * amp * np.abs(np.sin(2 * np.pi * t / period)))
           * rng.lognormal(0.0, 0.25, n))
    return _to_ohlcv(lp, vol, seed)


def make_irregular_vcp(n: int = 180, seed: int = 7) -> pd.DataFrame:
    """케이스 2 — 불규칙 VCP (핵심 테스트).

    - 반주기마다 주기 지터 ±40%
    - 스윙별 진폭 지터 (감쇠 × 0.88~1.18 난수)
    - 갭 이벤트 2개 (±3% 수준의 레벨 점프 + 거래량 스파이크)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    base_period, a0, decay = 22.0, 0.12, 0.80

    phi = np.zeros(n)
    amp = np.zeros(n)
    cur_p = base_period * (1 + rng.uniform(-0.4, 0.4))
    cur_a = a0 * rng.uniform(0.9, 1.1)
    amp[0] = cur_a
    swing, next_flip = 0, np.pi
    for i in range(1, n):
        phi[i] = phi[i - 1] + 2 * np.pi / cur_p
        if phi[i] >= next_flip:                      # 반주기 경계마다 재추첨
            swing += 1
            next_flip += np.pi
            cur_p = base_period * (1 + rng.uniform(-0.4, 0.4))
            cur_a = max(a0 * (decay ** swing) * rng.uniform(0.88, 1.18), 0.004)
        amp[i] = cur_a
    osc = amp * np.sin(phi)

    lp = np.log(95.0) + 0.0006 * t + osc + rng.normal(0, 0.004, n)

    gap_days = rng.choice(np.arange(50, 140), size=2, replace=False)
    gap_sizes = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.025, 0.035, 2)
    for g, s in zip(gap_days, gap_sizes):
        lp[g:] += s                                   # 지속되는 레벨 점프(갭)

    vol = 1.5e6 * np.exp(-t / 130.0) * rng.lognormal(0.0, 0.35, n)
    for g in gap_days:
        vol[g] *= 3.0                                 # 갭 당일 거래량 스파이크
    return _to_ohlcv(lp, vol, seed)


def make_random_walk(n: int = 180, seed: int = 3) -> pd.DataFrame:
    """케이스 3a — 비-VCP: 평균회귀형 랜덤워크 횡보 + 일정한 거래량."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.985 * x[i - 1] + rng.normal(0, 0.011)
    lp = np.log(100.0) + x
    vol = 1.0e6 * rng.lognormal(0.0, 0.30, n)
    return _to_ohlcv(lp, vol, seed)


def make_expanding(n: int = 180, seed: int = 11) -> pd.DataFrame:
    """케이스 3b — 비-VCP: 확산(진폭 증가) 패턴 + 증가하는 거래량."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    amp = 0.02 * np.exp(t / 110.0)
    osc = amp * np.sin(2 * np.pi * t / 18.0)
    lp = np.log(100.0) + osc + rng.normal(0, 0.003, n)
    vol = 8.0e5 * np.exp(t / 220.0) * rng.lognormal(0.0, 0.30, n)
    return _to_ohlcv(lp, vol, seed)


# ---------------------------------------------------------------------------
# 시각화
# ---------------------------------------------------------------------------
def plot_vcp(df: pd.DataFrame, result: VCPResult, title: str,
             path: Optional[str] = None) -> plt.Figure:
    """탐지 결과를 2×2 subplot으로 시각화한다.

    (1) 가격 + ZigZag 피벗 + 낙폭 어노테이션
    (2) 진폭 포락선(q90−q10) + Theil-Sen 회귀선 (log scale)
    (3) 거래량 + 감쇠 추세선
    (4) 전/후반부 파워 스펙트럼 비교 (Hanning periodogram)
    """
    a = result.diagnostics["layer_a"]
    b = result.diagnostics["layer_b"]
    dates = df.index
    t_all = np.arange(len(df), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    verdict = "DETECTED" if result.detected else "not detected"
    fig.suptitle(f"{title}  —  VCP {verdict}  (score={result.score:.2f})",
                 fontsize=13)

    # (1) 가격 + ZigZag
    ax = axes[0, 0]
    ax.plot(dates, df["close"], color=C_PRICE, lw=1.0, label="close")
    if b["pivots"]:
        pi = [p[0] for p in b["pivots"]]
        pp = [p[1] for p in b["pivots"]]
        ax.plot(dates[pi], pp, color=C_GREEN, lw=1.6, alpha=0.9,
                label=f"ZigZag (k={b['k']})")
        for idx, price, kind in b["pivots"]:
            ax.plot(dates[idx], price, "o", ms=6,
                    color=C_VERM if kind == "H" else C_BLUE,
                    mec="white", mew=1.0)
    for i1, i2, d in b["drawdowns"]:
        mid = (i1 + i2) // 2
        y = (df["close"].iloc[i1] + df["close"].iloc[i2]) / 2
        ax.annotate(f"-{d * 100:.1f}%", (dates[mid], y), fontsize=8,
                    color=C_VERM, ha="center",
                    xytext=(0, 6), textcoords="offset points")
    ax.set_title("Price + adaptive ZigZag pivots (Layer B)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # (2) 진폭 포락선 + Theil-Sen (log scale)
    ax = axes[0, 1]
    ax.plot(dates, a["amp"], color=C_BLUE, lw=1.2, label="q90−q10 (12d)")
    ax.plot(dates, a["atr_rel"], color=C_PRICE, lw=1.0, alpha=0.6,
            label="ATR / close")
    if a["fit_amp"]:
        f = a["fit_amp"]
        ax.plot(dates, np.exp(f["intercept"] + f["slope"] * t_all),
                color=C_ORANGE, lw=2.0,
                label=(f"Theil-Sen λ={f['slope']:.4f} "
                       f"[{f['lo']:.4f}, {f['hi']:.4f}]"))
    ax.set_yscale("log")
    ax.set_title("Amplitude envelope + Theil-Sen fit (Layer A)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # (3) 거래량 + 추세선
    ax = axes[1, 0]
    ax.bar(dates, df["volume"], width=1.0, color=C_VOL, label="volume")
    if a["fit_vol"]:
        f = a["fit_vol"]
        ax.plot(dates, np.exp(f["intercept"] + f["slope"] * t_all),
                color=C_ORANGE, lw=2.0,
                label=f"Theil-Sen λ_vol={f['slope']:.4f}")
    ax.set_title("Volume + decay trend (Layer A)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # (4) 전/후반부 파워 스펙트럼
    ax = axes[1, 1]
    x = a["osc"].values[np.isfinite(a["osc"].values)]
    half = len(x) // 2
    for seg, color, label in ((x[:half], C_BLUE, "first half"),
                              (x[half:], C_VERM, "second half")):
        fr, pw = signal.periodogram(seg - seg.mean(), window="hann")
        m = fr > 0
        ax.semilogy(1.0 / fr[m], pw[m], color=color, lw=1.4, label=label)
    ax.axvspan(8, 30, color=C_ORANGE, alpha=0.10, lw=0)
    ax.set_xlim(2, 64)
    ax.set_xlabel("period (days)")
    ax.set_title(
        f"Power spectrum halves (Layer C)  "
        f"H1={result.entropy_first:.3f} → H2={result.entropy_second:.3f}, "
        f"band={result.band_concentration:.2f}", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    for ax in axes.flat:
        ax.grid(True, alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if path:
        fig.savefig(path, dpi=110)
    return fig


# ---------------------------------------------------------------------------
# 검증 엔트리포인트
# ---------------------------------------------------------------------------
def _fmt(v, spec=".4f"):
    return format(v, spec) if v is not None and np.isfinite(v) else "  n/a"


if __name__ == "__main__":
    cases = [
        ("ideal_vcp", make_ideal_vcp(), True),
        ("irregular_vcp", make_irregular_vcp(), True),
        ("random_walk", make_random_walk(), False),
        ("expanding", make_expanding(), False),
    ]

    rows = []
    for name, df, expected in cases:
        res = detect_vcp(df)
        plot_vcp(df, res, title=name, path=f"vcp_{name}.png")
        plt.close("all")
        rows.append((name, res, expected))

    header = (f"{'case':<14} {'λ_price':>8} {'CI_hi':>8} {'λ_vol':>8} "
              f"{'A':>2} {'B':>2} {'B_ens':>5} {'#contr':>6} "
              f"{'period':>6} {'ΔH':>6} {'band':>5} {'score':>5} "
              f"{'detect':>6} {'expect':>6} {'ok':>3}")
    print("\n=== VCP detector validation (synthetic data) ===")
    print(header)
    print("-" * len(header))
    all_ok = True
    for name, r, expected in rows:
        ok = r.detected == expected
        all_ok &= ok
        period = f"{r.dominant_period:.0f}d" if r.dominant_period else "none"
        print(f"{name:<14} {_fmt(r.lambda_price):>8} "
              f"{_fmt(r.lambda_price_ci[1]):>8} {_fmt(r.lambda_volume):>8} "
              f"{'O' if r.layer_a_pass else 'X':>2} "
              f"{'O' if r.layer_b_pass else 'X':>2} "
              f"{'O' if r.layer_b_ensemble_pass else 'X':>5} "
              f"{r.n_contractions:>6d} {period:>6} "
              f"{r.entropy_delta:>6.3f} {r.band_concentration:>5.2f} "
              f"{r.score:>5.2f} "
              f"{'YES' if r.detected else 'no':>6} "
              f"{'YES' if expected else 'no':>6} "
              f"{'✓' if ok else '✗':>3}")

    print("\ndrawdown sequences (Layer B, k=1.8):")
    for name, r, _ in rows:
        dd = ", ".join(f"{d * 100:.1f}%" for d in r.drawdowns) or "(none)"
        rt = ", ".join(f"{x:.2f}" for x in r.contraction_ratios) or "-"
        print(f"  {name:<14} d = [{dd}]  |  ratios = [{rt}]")

    print(f"\nfigures saved: " + ", ".join(f"vcp_{n}.png" for n, _, _ in rows))
    print("RESULT:", "ALL PASS ✓" if all_ok else "SOME CASES FAILED ✗")
    raise SystemExit(0 if all_ok else 1)
