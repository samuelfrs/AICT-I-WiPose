"""
Análise complementar de ablação (Tarefas d e e do tema.pdf) no protocolo S2.

Este script preenche as lacunas experimentais apontadas na auditoria do projeto
sem alterar nem sobrescrever os resultados versionados anteriores:

1. **Ablação de pré-processamento (Tarefa d)** — Random Forest no S2 (seeds 0, 1, 2):
   - ``so_amplitude``: média e desvio apenas da amplitude (684 atributos)
   - ``amp_fase_crua``: amplitude + fase crua sem ``sanitizar_fase`` (1.368 atributos)
   - ``base_sanitizada``: amplitude + fase sanitizada por bloco de 20 MHz (1.368 atributos)
   - ``base_doppler``: ``base_sanitizada`` + ``dop_amp`` + ``dop_cm`` (1.821 atributos)

2. **Ablação válida de subportadoras OFDM (Tarefa e)** — Random Forest + Doppler no S2
   (seeds 0, 1, 2), **retreinando do zero** com apenas as subportadoras de cada cenário
   (sem vazamento e sem entrada fora da distribuição):
   - ``todas_114``: subportadoras 0..113 (114)
   - ``sem_bordas``: remove 5 subportadoras de cada ponta dos 2 blocos de 20 MHz (94)
   - ``bloco_a_0_56``: apenas o 1º bloco de 20 MHz, subportadoras 0..56 (57)
   - ``bloco_b_57_113``: apenas o 2º bloco de 20 MHz, subportadoras 57..113 (57)
   - ``decimado_1_2``: amostragem alternada, subportadoras pares 0, 2, ..., 112 (57)

3. **Análise P1 vs P2 e confusões contralaterais (Tarefa e)** — sobre os arquivos
   ``.npz`` já gravados em ``artifacts/resultados/probabilidades/`` (``RF + Doppler``
   e ``Rede temporal``, seed 0):
   - Acurácia em P1 (14 ações diárias) vs P2 (13 ações de reabilitação)
   - Taxas de confusão entre os 9 pares contralaterais (ex.: A20<->A21, A22<->A23)
     e principais pares confundidos fora da diagonal.

Saídas:
    artifacts/resultados/ablacao_ofdm.json
    artifacts/figuras/resultado_5_ablacao_ofdm.png

Uso:
    python scripts/analise_ablacao_ofdm.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.atributos import janelas_de_sequencia  # noqa: E402
from src.avaliacao import (  # noqa: E402
    agregar_por_sequencia,
    avaliar,
    carregar_probabilidades,
)
from src.doppler import FS, NPERSEG, PARES, _espectro_normalizado, _recortes  # noqa: E402
from src.mmfi import (  # noqa: E402
    ACOES,
    FRONTEIRA_20MHZ,
    N_ANTENAS,
    N_QUADROS,
    N_SUBPORTADORAS,
    PROTOCOLO_1,
    PROTOCOLO_2,
    PROTOCOLO_3,
    caminho_dataset,
    carregar_csi_sequencia,
    sanitizar_fase_lote,
)
from src.protocolos import dividir_s2, listar_sequencias  # noqa: E402

SEEDS_PADRAO = (0, 1, 2)
JANELA_PADRAO = 30
PASSO_PADRAO = 30

PARES_CONTRALATERAIS: Tuple[Tuple[str, str, str], ...] = (
    ("A04", "A05", "torção (esq. / dir.)"),
    ("A07", "A08", "extensão de membro (esq. / dir.)"),
    ("A09", "A10", "afundo frente (esq. / dir.)"),
    ("A13", "A14", "levantar mão (esq. / dir.)"),
    ("A15", "A16", "afundo lateral (esq. / dir.)"),
    ("A17", "A18", "acenar mão (esq. / dir.)"),
    ("A20", "A21", "arremessar (esq. / dir.)"),
    ("A22", "A23", "chutar (esq. / dir.)"),
    ("A24", "A25", "extensão do corpo (esq. / dir.)"),
)

# Paleta alinhada a scripts/gerar_figuras_resultados.py
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_2, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def indices_subportadoras(
    n_subportadoras: int = N_SUBPORTADORAS,
    fronteira: int = FRONTEIRA_20MHZ,
    borda_bloco: int = 5,
) -> Dict[str, np.ndarray]:
    """Define os subconjuntos de subportadoras OFDM para a ablação espectral (Tarefa e)."""
    todas = np.arange(n_subportadoras, dtype=np.int64)
    bloco_a = np.arange(0, fronteira, dtype=np.int64)
    bloco_b = np.arange(fronteira, n_subportadoras, dtype=np.int64)
    sem_bordas = np.concatenate([
        np.arange(borda_bloco, fronteira - borda_bloco, dtype=np.int64),
        np.arange(fronteira + borda_bloco, n_subportadoras - borda_bloco, dtype=np.int64),
    ])
    decimado = np.arange(0, n_subportadoras, 2, dtype=np.int64)
    return {
        "todas_114": todas,
        "sem_bordas": sem_bordas,
        "bloco_a_0_56": bloco_a,
        "bloco_b_57_113": bloco_b,
        "decimado_1_2": decimado,
    }


def _stats_janelas(tensor: np.ndarray, intervalos: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula média e desvio padrão por antena × subportadora em cada janela."""
    blocos = np.stack([tensor[i:f] for i, f in intervalos]).astype(np.float64)
    media = blocos.mean(axis=(1, 4)).astype(np.float32)
    desvio = blocos.std(axis=(1, 4)).astype(np.float32)
    return media, desvio


def _extrair_uma_sequencia(args: Tuple[int, str, str, str, int, int]) -> Tuple:
    """Extrai estatísticas base e espectros Welch por subportadora para uma sequência."""
    idx_seq, sujeito, acao, raiz_str, janela, passo = args
    raiz = Path(raiz_str)
    intervalos = janelas_de_sequencia(N_QUADROS, janela, passo)
    amp, fase_crua = carregar_csi_sequencia(sujeito, acao, raiz)
    fase_san = sanitizar_fase_lote(fase_crua)

    amp_m, amp_s = _stats_janelas(amp, intervalos)
    fc_m, fc_s = _stats_janelas(fase_crua, intervalos)
    fs_m, fs_s = _stats_janelas(fase_san, intervalos)

    # Espectros de Welch por subportadora (calculados uma só vez e reduzidos por cenário)
    A = _recortes(amp, intervalos)
    P = _recortes(fase_crua, intervalos)
    linear = 10.0 ** (A / 20.0)
    lin_cent = linear - linear.mean(axis=-1, keepdims=True)
    _, pot_amp = welch(lin_cent, fs=FS, nperseg=NPERSEG, axis=-1)  # (n_j, 3, 114, 51)

    H = linear * np.exp(1j * P)
    pots_cm = []
    for p, q in PARES:
        z = H[:, p] * np.conj(H[:, q])
        z = z - z.mean(axis=-1, keepdims=True)
        _, pot_pq = welch(z, fs=FS, nperseg=NPERSEG, axis=-1, return_onesided=False)
        pots_cm.append(pot_pq)
    pot_cm = np.stack(pots_cm, axis=1)  # (n_j, 3 pares, 114, 100)

    cenarios = indices_subportadoras()
    dop_amp_cen = {}
    dop_cm_cen = {}
    for nome, sub_idx in cenarios.items():
        da = _espectro_normalizado(pot_amp[:, :, sub_idx, :].mean(axis=2))
        dc = _espectro_normalizado(pot_cm[:, :, sub_idx, :].mean(axis=2))
        dop_amp_cen[nome] = da.reshape(len(intervalos), -1).astype(np.float32)
        dop_cm_cen[nome] = dc.reshape(len(intervalos), -1).astype(np.float32)

    return idx_seq, amp_m, amp_s, fc_m, fc_s, fs_m, fs_s, dop_amp_cen, dop_cm_cen


def extrair_banco_sequencias(
    sequencias: Sequence[Tuple[str, str]],
    raiz: Optional[Path] = None,
    janela: int = JANELA_PADRAO,
    passo: int = PASSO_PADRAO,
    n_workers: Optional[int] = None,
) -> Dict:
    """Carrega e pré-agrega todas as sequências uma única vez em memória (~170 MB)."""
    raiz = caminho_dataset(raiz)
    n_seq = len(sequencias)
    n_jan = len(janelas_de_sequencia(N_QUADROS, janela, passo))
    cenarios = indices_subportadoras()

    forma_base = (n_seq, n_jan, N_ANTENAS, N_SUBPORTADORAS)
    banco = {
        "sequencias": list(sequencias),
        "linhas": {tuple(s): i for i, s in enumerate(sequencias)},
        "n_janelas": n_jan,
        "amp_mean": np.empty(forma_base, dtype=np.float32),
        "amp_std": np.empty(forma_base, dtype=np.float32),
        "fc_mean": np.empty(forma_base, dtype=np.float32),
        "fc_std": np.empty(forma_base, dtype=np.float32),
        "fs_mean": np.empty(forma_base, dtype=np.float32),
        "fs_std": np.empty(forma_base, dtype=np.float32),
        "dop_amp": {
            nome: np.empty((n_seq, n_jan, N_ANTENAS * (NPERSEG // 2 + 1)), dtype=np.float32)
            for nome in cenarios
        },
        "dop_cm": {
            nome: np.empty((n_seq, n_jan, len(PARES) * NPERSEG), dtype=np.float32)
            for nome in cenarios
        },
    }

    tarefas = [
        (i, s, a, str(raiz), janela, passo)
        for i, (s, a) in enumerate(sequencias)
    ]
    workers = n_workers or min(8, max(1, (os.cpu_count() or 2) - 2))
    inicio = time.time()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for feitos, res in enumerate(pool.map(_extrair_uma_sequencia, tarefas, chunksize=8), start=1):
            idx, am, as_, fcm, fcs, fsm, fss, da_c, dc_c = res
            banco["amp_mean"][idx] = am
            banco["amp_std"][idx] = as_
            banco["fc_mean"][idx] = fcm
            banco["fc_std"][idx] = fcs
            banco["fs_mean"][idx] = fsm
            banco["fs_std"][idx] = fss
            for nome in cenarios:
                banco["dop_amp"][nome][idx] = da_c[nome]
                banco["dop_cm"][nome][idx] = dc_c[nome]
            if feitos % 180 == 0 or feitos == n_seq:
                print(
                    f"    extração em lote: {feitos}/{n_seq} sequências ({time.time() - inicio:.1f} s)",
                    flush=True,
                )

    return banco


def montar_matriz_banco(
    banco: Dict,
    sequencias: Sequence[Tuple[str, str]],
    acoes: Sequence[str],
    modo: str,
    cenario_ofdm: str = "todas_114",
    sub_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monta ``(X, y, grupos)`` a partir do banco em memória sem reler disco.

    ``modo``: ``so_amplitude``, ``amp_fase_crua``, ``base_sanitizada``, ``base_doppler``.
    """
    modos_validos = ("so_amplitude", "amp_fase_crua", "base_sanitizada", "base_doppler")
    if modo not in modos_validos:
        raise ValueError(f"Modo inválido: {modo!r}. Esperado: {modos_validos}")

    if sub_idx is None:
        sub_idx = indices_subportadoras()[cenario_ofdm]
    sub_idx = np.asarray(sub_idx, dtype=np.int64)

    linhas_idx = np.array([banco["linhas"][tuple(s)] for s in sequencias], dtype=np.int64)
    n_seq = len(sequencias)
    m = banco["n_janelas"]
    codigo = {a: i for i, a in enumerate(acoes)}
    y = np.repeat(np.array([codigo[a] for _, a in sequencias], dtype=np.int64), m)
    grupos = np.repeat(np.arange(n_seq, dtype=np.int64), m)

    def _achatar(arr: np.ndarray) -> np.ndarray:
        return arr[linhas_idx][:, :, :, sub_idx].reshape(n_seq * m, -1)

    partes = [_achatar(banco["amp_mean"]), _achatar(banco["amp_std"])]
    if modo == "amp_fase_crua":
        partes += [_achatar(banco["fc_mean"]), _achatar(banco["fc_std"])]
    elif modo in ("base_sanitizada", "base_doppler"):
        partes += [_achatar(banco["fs_mean"]), _achatar(banco["fs_std"])]

    if modo == "base_doppler":
        partes += [
            banco["dop_amp"][cenario_ofdm][linhas_idx].reshape(n_seq * m, -1),
            banco["dop_cm"][cenario_ofdm][linhas_idx].reshape(n_seq * m, -1),
        ]

    X = np.concatenate(partes, axis=1).astype(np.float32)
    return X, y, grupos


def resumir_execucoes(execucoes: Sequence[Dict]) -> Dict:
    """Calcula média e desvio amostral (ddof=1) por janela e por sequência."""
    resumo = {}
    for visao in ("por_janela", "por_sequencia"):
        accs = np.array([e[visao]["acuracia"] for e in execucoes], dtype=np.float64)
        f1s = np.array([e[visao]["f1_macro"] for e in execucoes], dtype=np.float64)
        resumo[visao] = {
            "media": float(accs.mean()),
            "desvio": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            "f1_media": float(f1s.mean()),
            "f1_desvio": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        }
    return resumo


def avaliar_cenario_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    g_te: np.ndarray,
    n_classes: int,
    seeds: Sequence[int] = SEEDS_PADRAO,
) -> Dict:
    """Treina Random Forest (300 árvores) nas seeds dadas e avalia no teste S2."""
    execucoes: List[Dict] = []
    for seed in seeds:
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=int(seed))
        clf.fit(X_tr, y_tr)
        proba = np.zeros((len(X_te), n_classes), dtype=np.float64)
        proba[:, clf.classes_] = clf.predict_proba(X_te)
        met = avaliar(proba, y_te, g_te, n_classes, seed=int(seed))
        execucoes.append({
            "seed": int(seed),
            **{
                visao: {
                    k: met[visao][k]
                    for k in ("n", "acuracia", "ic95", "f1_macro")
                }
                for visao in ("por_janela", "por_sequencia")
            },
        })
    return {
        "n_atributos": int(X_tr.shape[1]),
        "execucoes": execucoes,
        "resumo": resumir_execucoes(execucoes),
    }


def analisar_p1_p2(dados_npz: Dict[str, np.ndarray]) -> Dict:
    """Avalia acurácia separada em P1 (14 ações diárias) e P2 (13 reabilitação).

    Nota: as predições continuam sendo feitas sobre o problema completo de 27 classes
    (P3); a métrica mede o acerto (recall) nos subconjuntos P1 e P2.
    """
    proba = dados_npz["probabilidades"].astype(np.float64)
    y = dados_npz["y"].astype(np.int64)
    grupos = dados_npz["grupos"].astype(np.int64)
    acoes = [str(a) for a in dados_npz["acoes"]]
    pred = proba.argmax(axis=1)

    y_seq, pred_seq, _ = agregar_por_sequencia(proba, y, grupos)
    p1_set, p2_set = set(PROTOCOLO_1), set(PROTOCOLO_2)

    saida = {}
    for nome_prot, conjunto in (("P1_diarias", p1_set), ("P2_reabilitacao", p2_set)):
        indices_classe = {i for i, a in enumerate(acoes) if a in conjunto}
        m_jan = np.isin(y, list(indices_classe))
        m_seq = np.isin(y_seq, list(indices_classe))
        saida[nome_prot] = {
            "n_acoes": len(indices_classe),
            "acoes": sorted(conjunto),
            "por_janela": {
                "n": int(m_jan.sum()),
                "acuracia": float((pred[m_jan] == y[m_jan]).mean()) if m_jan.any() else 0.0,
            },
            "por_sequencia": {
                "n": int(m_seq.sum()),
                "acuracia": float((pred_seq[m_seq] == y_seq[m_seq]).mean()) if m_seq.any() else 0.0,
            },
        }
    return saida


def analisar_confusoes_contralaterais(dados_npz: Dict[str, np.ndarray]) -> Dict:
    """Calcula acertos e taxas de confusão cruzada nos 9 pares esquerdo/direito."""
    proba = dados_npz["probabilidades"].astype(np.float64)
    y = dados_npz["y"].astype(np.int64)
    grupos = dados_npz["grupos"].astype(np.int64)
    acoes = [str(a) for a in dados_npz["acoes"]]
    idx_acao = {a: i for i, a in enumerate(acoes)}
    pred = proba.argmax(axis=1)
    y_seq, pred_seq, _ = agregar_por_sequencia(proba, y, grupos)

    def _medir_par(y_arr, pred_arr, ia: int, ib: int) -> Dict:
        ma, mb = y_arr == ia, y_arr == ib
        na, nb = int(ma.sum()), int(mb.sum())
        acerto_a = float((pred_arr[ma] == ia).mean()) if na else 0.0
        acerto_b = float((pred_arr[mb] == ib).mean()) if nb else 0.0
        a_como_b = float((pred_arr[ma] == ib).mean()) if na else 0.0
        b_como_a = float((pred_arr[mb] == ia).mean()) if nb else 0.0
        troca = float(((pred_arr[ma] == ib).sum() + (pred_arr[mb] == ia).sum()) / (na + nb)) if (na + nb) else 0.0
        return {
            "acerto_a": acerto_a,
            "acerto_b": acerto_b,
            "a_como_b": a_como_b,
            "b_como_a": b_como_a,
            "taxa_troca_contralateral": troca,
        }

    pares = []
    for a, b, desc in PARES_CONTRALATERAIS:
        ia, ib = idx_acao[a], idx_acao[b]
        pares.append({
            "par": f"{a}<->{b}",
            "acao_a": a,
            "acao_b": b,
            "descricao": desc,
            "por_janela": _medir_par(y, pred, ia, ib),
            "por_sequencia": _medir_par(y_seq, pred_seq, ia, ib),
        })

    return {
        "pares": pares,
        "media_troca_janela": float(np.mean([p["por_janela"]["taxa_troca_contralateral"] for p in pares])),
        "media_troca_sequencia": float(np.mean([p["por_sequencia"]["taxa_troca_contralateral"] for p in pares])),
    }


def principais_confusoes(dados_npz: Dict[str, np.ndarray], top_k: int = 10) -> List[Dict]:
    """Lista os top-K pares (real -> predita) mais confundidos fora da diagonal (por janela)."""
    proba = dados_npz["probabilidades"].astype(np.float64)
    y = dados_npz["y"].astype(np.int64)
    acoes = [str(a) for a in dados_npz["acoes"]]
    pred = proba.argmax(axis=1)

    pares = []
    for i, a_real in enumerate(acoes):
        m = y == i
        n_real = int(m.sum())
        if n_real == 0:
            continue
        for j, a_pred in enumerate(acoes):
            if i == j:
                continue
            cnt = int((pred[m] == j).sum())
            if cnt > 0:
                pares.append({
                    "real": a_real,
                    "real_nome": ACOES.get(a_real, a_real),
                    "predita": a_pred,
                    "predita_nome": ACOES.get(a_pred, a_pred),
                    "contagem_janelas": cnt,
                    "fracao_da_real": float(cnt / n_real),
                })
    pares.sort(key=lambda x: (-x["contagem_janelas"], -x["fracao_da_real"]))
    return pares[:top_k]


def gerar_figura_ablacao(resultados: Dict, destino: Path) -> Path:
    """Gera figura comparativa limpa com 3 painéis para Tarefas (d) e (e)."""
    plt.rcParams.update({
        "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "text.color": TINTA, "axes.labelcolor": TINTA_2,
        "xtick.color": TINTA_2, "ytick.color": TINTA_2,
        "axes.edgecolor": GRADE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.2, 1.0]})
    acaso = 100.0 / 27.0

    # --- Painel 1: Ablação de Pré-processamento (Tarefa d) ---
    ordem_d = [
        ("so_amplitude", "Só amplitude\n(684)"),
        ("amp_fase_crua", "Amp + fase crua\n(1.368)"),
        ("base_sanitizada", "Base sanitizada\n(1.368)"),
        ("base_doppler", "Base + Doppler\n(1.821)"),
    ]
    pre = resultados["ablacao_preprocessamento"]
    x1 = np.arange(len(ordem_d))
    w = 0.36
    j_m = [100 * pre[k]["resumo"]["por_janela"]["media"] for k, _ in ordem_d]
    j_s = [100 * pre[k]["resumo"]["por_janela"]["desvio"] for k, _ in ordem_d]
    q_m = [100 * pre[k]["resumo"]["por_sequencia"]["media"] for k, _ in ordem_d]
    q_s = [100 * pre[k]["resumo"]["por_sequencia"]["desvio"] for k, _ in ordem_d]

    ax1.bar(x1 - w / 2, j_m, width=w - 0.03, yerr=j_s, capsize=2.5, color=AZUL, label="por janela (3 s)", zorder=2)
    ax1.bar(x1 + w / 2, q_m, width=w - 0.03, yerr=q_s, capsize=2.5, color=LARANJA, label="por sequência", zorder=2)
    for xi, jm, js, qm, qs in zip(x1, j_m, j_s, q_m, q_s):
        ax1.text(xi - w / 2, jm + js + 0.4, f"{jm:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax1.text(xi + w / 2, qm + qs + 0.4, f"{qm:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.axhline(acaso, color=TINTA_2, lw=1.1, ls=(0, (4, 3)), zorder=1, label=f"chute: {acaso:.1f}%")
    ax1.set_xticks(x1, [rot for _, rot in ordem_d], fontsize=8)
    ax1.set_ylim(0, max(q_m) + 6.5)
    ax1.set_ylabel("acurácia no teste S2 (%)")
    ax1.set_title("A. Pré-processamento (Tarefa d)")
    ax1.grid(axis="y", color=GRADE, lw=0.8, zorder=0)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")

    # --- Painel 2: Ablação Válida de Subportadoras OFDM (Tarefa e) ---
    ordem_e = [
        ("todas_114", "Todas\n(114)"),
        ("sem_bordas", "Sem bordas\n(94)"),
        ("bloco_a_0_56", "Bloco A 0–56\n(57)"),
        ("bloco_b_57_113", "Bloco B 57–113\n(57)"),
        ("decimado_1_2", "Decimado 1:2\n(57)"),
    ]
    sub = resultados["ablacao_subportadoras"]
    x2 = np.arange(len(ordem_e))
    j2_m = [100 * sub[k]["resumo"]["por_janela"]["media"] for k, _ in ordem_e]
    j2_s = [100 * sub[k]["resumo"]["por_janela"]["desvio"] for k, _ in ordem_e]
    q2_m = [100 * sub[k]["resumo"]["por_sequencia"]["media"] for k, _ in ordem_e]
    q2_s = [100 * sub[k]["resumo"]["por_sequencia"]["desvio"] for k, _ in ordem_e]

    ax2.bar(x2 - w / 2, j2_m, width=w - 0.03, yerr=j2_s, capsize=2.5, color=AZUL, zorder=2)
    ax2.bar(x2 + w / 2, q2_m, width=w - 0.03, yerr=q2_s, capsize=2.5, color=LARANJA, zorder=2)
    for xi, jm, js, qm, qs in zip(x2, j2_m, j2_s, q2_m, q2_s):
        ax2.text(xi - w / 2, jm + js + 0.4, f"{jm:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi + w / 2, qm + qs + 0.4, f"{qm:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.axhline(acaso, color=TINTA_2, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax2.set_xticks(x2, [rot for _, rot in ordem_e], fontsize=8)
    ax2.set_ylim(0, max(q2_m) + 6.5)
    ax2.set_title("B. Subportadoras OFDM c/ retreino (Tarefa e)")
    ax2.grid(axis="y", color=GRADE, lw=0.8, zorder=0)

    # --- Painel 3: P1 (Diárias) vs P2 (Reabilitação) — Tarefa (e) ---
    p1p2 = resultados["analise_p1_p2"]
    modelos_p12 = [("rf_doppler", "RF + Doppler\n(seed 0)"), ("rede_temporal", "Rede temporal\n(seed 0)")]
    x3 = np.arange(len(modelos_p12))
    p1_vals = [100 * p1p2[m]["P1_diarias"]["por_sequencia"]["acuracia"] for m, _ in modelos_p12 if m in p1p2]
    p2_vals = [100 * p1p2[m]["P2_reabilitacao"]["por_sequencia"]["acuracia"] for m, _ in modelos_p12 if m in p1p2]
    if len(p1_vals) == len(modelos_p12):
        ax3.bar(x3 - w / 2, p1_vals, width=w - 0.03, color=AQUA, label="P1 diárias (14 ações)", zorder=2)
        ax3.bar(x3 + w / 2, p2_vals, width=w - 0.03, color="#6d597a", label="P2 reabilitação (13 ações)", zorder=2)
        for xi, v1, v2 in zip(x3, p1_vals, p2_vals):
            ax3.text(xi - w / 2, v1 + 0.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8)
            ax3.text(xi + w / 2, v2 + 0.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8)
        ax3.set_xticks(x3, [rot for _, rot in modelos_p12], fontsize=8.5)
        ax3.set_ylim(0, max(p1_vals + p2_vals) + 7.5)
    ax3.axhline(acaso, color=TINTA_2, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax3.set_ylabel("acurácia por sequência (%)")
    ax3.set_title("C. Protocolos P1 vs P2 (seed 0)")
    ax3.grid(axis="y", color=GRADE, lw=0.8, zorder=0)
    ax3.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Ablação de Pré-processamento, Subportadoras OFDM e Protocolos P1/P2 (Teste S2 — Pessoas Novas)",
        x=0.01, ha="left", fontweight="bold", fontsize=12.5, y=1.02,
    )
    fig.text(
        0.01, -0.02,
        "Painéis A e B: Random Forest (300 árvores), média ± desvio entre seeds 0, 1 e 2 no S2 (216 seqs / 1.944 janelas). "
        "Painel B retreina do zero com apenas as subportadoras do cenário.\n"
        "Painel C: desempenho por subconjunto de ações no classificador de 27 classes (seed 0). Fonte: artifacts/resultados/ablacao_ofdm.json",
        fontsize=7.5, color=TINTA_2, ha="left", va="top",
    )
    fig.tight_layout()
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Figura salva em: {destino}")
    return destino


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ablação de pré-processamento e subportadoras OFDM (Tarefas d e e)")
    parser.add_argument("--raiz", default=None, help="Caminho do MM-Fi (padrão: MMFI_DATASET ou dataset/MMFi_leve)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_PADRAO))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--saida-json",
        default=str(RAIZ / "artifacts" / "resultados" / "ablacao_ofdm.json"),
    )
    parser.add_argument(
        "--saida-figura",
        default=str(RAIZ / "artifacts" / "figuras" / "resultado_5_ablacao_ofdm.png"),
    )
    args = parser.parse_args(argv)

    t0_total = time.time()
    acoes = tuple(sorted(PROTOCOLO_3))
    todas_seqs = listar_sequencias(acoes)
    treino_seqs, teste_seqs = dividir_s2(acoes)
    print(f"--> Protocolo S2 / P3: {len(treino_seqs)} sequências de treino, {len(teste_seqs)} de teste; seeds={args.seeds}")

    print("--> Passo 1/4: Extraindo atributos base e espectros Welch das 1.080 sequências...")
    banco = extrair_banco_sequencias(todas_seqs, raiz=Path(args.raiz) if args.raiz else None, n_workers=args.workers)

    codigo = {a: i for i, a in enumerate(acoes)}
    y_tr = np.repeat(np.array([codigo[a] for _, a in treino_seqs], dtype=np.int64), banco["n_janelas"])
    y_te = np.repeat(np.array([codigo[a] for _, a in teste_seqs], dtype=np.int64), banco["n_janelas"])
    g_te = np.repeat(np.arange(len(teste_seqs), dtype=np.int64), banco["n_janelas"])

    print("--> Passo 2/4: Ablação de pré-processamento (Tarefa d)...")
    ablacao_pre = {}
    for modo in ("so_amplitude", "amp_fase_crua", "base_sanitizada", "base_doppler"):
        X_tr, _, _ = montar_matriz_banco(banco, treino_seqs, acoes, modo=modo, cenario_ofdm="todas_114")
        X_te, _, _ = montar_matriz_banco(banco, teste_seqs, acoes, modo=modo, cenario_ofdm="todas_114")
        res = avaliar_cenario_rf(X_tr, y_tr, X_te, y_te, g_te, len(acoes), seeds=args.seeds)
        ablacao_pre[modo] = res
        r = res["resumo"]
        print(
            f"    {modo:<18} d={res['n_atributos']:4d} | "
            f"jan {100 * r['por_janela']['media']:5.1f} ± {100 * r['por_janela']['desvio']:3.1f}% | "
            f"seq {100 * r['por_sequencia']['media']:5.1f} ± {100 * r['por_sequencia']['desvio']:3.1f}%",
            flush=True,
        )

    print("--> Passo 3/4: Ablação válida de subportadoras OFDM (Tarefa e, retreinando com RF + Doppler)...")
    cenarios = indices_subportadoras()
    ablacao_sub = {}
    for nome_cen, sub_idx in cenarios.items():
        if nome_cen == "todas_114":
            res = dict(ablacao_pre["base_doppler"])
            res["n_subportadoras"] = int(len(sub_idx))
            res["indices_subportadoras"] = sub_idx.tolist()
        else:
            X_tr, _, _ = montar_matriz_banco(
                banco, treino_seqs, acoes, modo="base_doppler", cenario_ofdm=nome_cen, sub_idx=sub_idx
            )
            X_te, _, _ = montar_matriz_banco(
                banco, teste_seqs, acoes, modo="base_doppler", cenario_ofdm=nome_cen, sub_idx=sub_idx
            )
            res = avaliar_cenario_rf(X_tr, y_tr, X_te, y_te, g_te, len(acoes), seeds=args.seeds)
            res["n_subportadoras"] = int(len(sub_idx))
            res["indices_subportadoras"] = sub_idx.tolist()
        ablacao_sub[nome_cen] = res
        r = res["resumo"]
        print(
            f"    {nome_cen:<18} subs={len(sub_idx):3d} d={res['n_atributos']:4d} | "
            f"jan {100 * r['por_janela']['media']:5.1f} ± {100 * r['por_janela']['desvio']:3.1f}% | "
            f"seq {100 * r['por_sequencia']['media']:5.1f} ± {100 * r['por_sequencia']['desvio']:3.1f}%",
            flush=True,
        )

    print("--> Passo 4/4: Análise P1/P2 e confusões contralaterais nos .npz de probabilidade...")
    pasta_prob = RAIZ / "artifacts" / "resultados" / "probabilidades"
    fontes_prob = {
        "rf_doppler": pasta_prob / "probabilidades_baseline_s2_rf_j30_p30_seed0_abase-dop_amp-dop_cm.npz",
        "rede_temporal": pasta_prob / "probabilidades_rede_temporal_s2_seed0.npz",
    }
    analise_p12 = {}
    analise_contra = {}
    top_conf = {}
    for chave, arq in fontes_prob.items():
        if arq.is_file():
            npz = carregar_probabilidades(arq)
            analise_p12[chave] = analisar_p1_p2(npz)
            analise_contra[chave] = analisar_confusoes_contralaterais(npz)
            top_conf[chave] = principais_confusoes(npz, top_k=10)
            p1_s = 100 * analise_p12[chave]["P1_diarias"]["por_sequencia"]["acuracia"]
            p2_s = 100 * analise_p12[chave]["P2_reabilitacao"]["por_sequencia"]["acuracia"]
            tr_j = 100 * analise_contra[chave]["media_troca_janela"]
            print(f"    {chave:<15}: P1 seq {p1_s:5.1f}% | P2 seq {p2_s:5.1f}% | troca contralateral média (jan) {tr_j:4.1f}%")

    import scipy
    import sklearn

    saida = {
        "protocolo": "s2",
        "modelo": "rf (n_estimators=300)",
        "seeds": list(args.seeds),
        "janela": JANELA_PADRAO,
        "passo": PASSO_PADRAO,
        "acaso": 1.0 / len(acoes),
        "n_sequencias": {"treino": len(treino_seqs), "teste": len(teste_seqs)},
        "ablacao_preprocessamento": ablacao_pre,
        "ablacao_subportadoras": ablacao_sub,
        "analise_p1_p2": analise_p12,
        "confusoes_contralaterais": analise_contra,
        "top_confusoes_janela": top_conf,
        "versoes": {
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "tempo_total_s": round(time.time() - t0_total, 1),
        "data": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    caminho_json = Path(args.saida_json)
    caminho_json.parent.mkdir(parents=True, exist_ok=True)
    caminho_json.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"--> JSON salvo em: {caminho_json}")

    gerar_figura_ablacao(saida, Path(args.saida_figura))
    print(f"--> Concluído em {saida['tempo_total_s']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
