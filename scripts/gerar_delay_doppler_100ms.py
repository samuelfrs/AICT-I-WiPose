"""Gera gráficos da resposta ao impulso Delay × Doppler (janela de 100 ms)
para as quatro classes solicitadas do dataset MM-Fi:

- A14: levantar mão direita
- A13: levantar mão esquerda
- A12: agachamento
- A26: salto

Para cada classe, lê todas as sequências disponíveis (40 sujeitos × 297 quadros
de 100 ms × 3 antenas RX = 35.640 realizações de janela), aplica tratamento de
valores não-finitos na amplitude em dB e sanitização de fase por bloco de 20 MHz,
reconstrói o tensor CSI complexo H(f_k, t_n) e calcula a transformada 2D
Delay–Doppler (IFFT ao longo das 114 subportadoras, FFT ao longo das 10 amostras
temporais da janela de 100 ms).

Saída em ``artifacts/figuras/``:
- ``delay_doppler_100ms_A14_levantar_mao_direita.png``
- ``delay_doppler_100ms_A13_levantar_mao_esquerda.png``
- ``delay_doppler_100ms_A12_agachamento.png``
- ``delay_doppler_100ms_A26_salto.png``

Uso::

    python scripts/gerar_delay_doppler_100ms.py
    python scripts/gerar_delay_doppler_100ms.py --resumo caminho/resumo.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

# Parâmetros físicos do MM-Fi (conforme src/mmfi.py)
N_ANTENAS = 3
N_SUBPORTADORAS = 114
N_TEMPO = 10
FRONTEIRA_20MHZ = 57
LARGURA_BANDA_HZ = 40e6
FS_HZ = 100.0  # 10 amostras em 100 ms -> Δt = 10 ms

CLASSES = (
    ("A14", "Levantar mão direita", "delay_doppler_100ms_A14_levantar_mao_direita.png"),
    ("A13", "Levantar mão esquerda", "delay_doppler_100ms_A13_levantar_mao_esquerda.png"),
    ("A12", "Agachar (agachamento)", "delay_doppler_100ms_A12_agachamento.png"),
    ("A26", "Saltar (salto)", "delay_doppler_100ms_A26_salto.png"),
)

PARES_DIFERENCIAIS = (
    ("A14", "Levantar mão direita", "A13", "Levantar mão esquerda",
     "delay_doppler_100ms_diff_A14_vs_A13_maos.png"),
    ("A26", "Saltar", "A12", "Agachar",
     "delay_doppler_100ms_diff_A26_vs_A12_salto_agachar.png"),
)

# Paleta coerente com scripts/gerar_figuras_resultados.py
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_2, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": FUNDO,
    "axes.facecolor": FUNDO,
    "savefig.facecolor": FUNDO,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": TINTA,
    "axes.labelcolor": TINTA_2,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "axes.edgecolor": GRADE,
    "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
})


def localizar_dataset(raiz_arg: str | None = None) -> Path:
    """Encontra a raiz contendo E01..E04 (aceita também MMFi_leve aninhado)."""
    candidatos = []
    if raiz_arg:
        candidatos.append(Path(raiz_arg).expanduser())
    if env := os.environ.get("MMFI_DATASET"):
        candidatos.append(Path(env).expanduser())
    candidatos.extend([
        RAIZ / "dataset" / "MMFi_leve",
        RAIZ / "dataset" / "MMFi_leve" / "MMFi_leve",
        Path.home() / "Downloads" / "datas" / "MMFi_Dataset",
    ])
    for cand in candidatos:
        if (cand / "E01").is_dir():
            return cand
        if (cand / "MMFi_leve" / "E01").is_dir():
            return cand / "MMFi_leve"
    raise FileNotFoundError(
        "Dataset MM-Fi não encontrado. Esperado E01..E04 em dataset/MMFi_leve/ "
        "ou MMFI_DATASET."
    )


def tratar_nao_finitos(amp: np.ndarray) -> np.ndarray:
    """Imputa valores não-finitos (-inf em dB) pela média da fatia temporal."""
    if np.isfinite(amp).all():
        return amp
    amp = amp.copy()
    for q in range(amp.shape[0]):
        for t in range(amp.shape[3]):
            fatia = amp[q, :, :, t]
            ruins = ~np.isfinite(fatia)
            if ruins.any():
                bons = fatia[~ruins]
                fatia[ruins] = bons.mean() if bons.size else 0.0
    return amp


def sanitizar_fase_lote(fase: np.ndarray) -> np.ndarray:
    """Remove o offset linear (PDD/CFO/SFO) separadamente por bloco de 20 MHz."""
    fase = np.asarray(fase, dtype=np.float64)
    saneada = np.empty_like(fase)
    blocos = ((0, FRONTEIRA_20MHZ), (FRONTEIRA_20MHZ, fase.shape[-2]))
    for inicio, fim in blocos:
        traco = np.unwrap(fase[..., inicio:fim, :], axis=-2)
        k = np.arange(fim - inicio, dtype=np.float64)
        k_c = (k - k.mean())[:, None]
        media_y = traco.mean(axis=-2, keepdims=True)
        inclinacao = (
            (k_c * (traco - media_y)).sum(axis=-2, keepdims=True)
            / (k_c ** 2).sum()
        )
        intercepto = media_y - inclinacao * k.mean()
        saneada[..., inicio:fim, :] = traco - (intercepto + inclinacao * k[:, None])
    return saneada


def calcular_resumo_delay_doppler(raiz: Path) -> Dict[str, np.ndarray]:
    """Calcula a média de potência Delay × Doppler em janelas de 100 ms."""
    escala_unitaria = np.sqrt(N_SUBPORTADORAS / N_TEMPO)
    res: Dict[str, np.ndarray] = {
        "taus_ns": np.fft.fftshift(
            np.fft.fftfreq(N_SUBPORTADORAS, d=LARGURA_BANDA_HZ / N_SUBPORTADORAS)
        ) * 1e9,
        "fd_hz": np.fft.fftshift(np.fft.fftfreq(N_TEMPO, d=1.0 / FS_HZ)),
    }

    for acao, nome, _ in CLASSES:
        arquivos = sorted(raiz.glob(f"E*/S*/{acao}.npz"))
        if not arquivos:
            raise FileNotFoundError(f"Nenhuma sequência {acao}.npz encontrada em {raiz}.")

        soma_pow = np.zeros((N_SUBPORTADORAS, N_TEMPO), dtype=np.float64)
        soma_dyn_pow = np.zeros((N_SUBPORTADORAS, N_TEMPO), dtype=np.float64)
        n_seq = 0
        n_janelas = 0
        n_realizacoes = 0

        for arq in arquivos:
            with np.load(arq) as dados:
                amp = tratar_nao_finitos(dados["csi_amp"].astype(np.float64))
                fase = sanitizar_fase_lote(dados["csi_fase"])

            H = (10.0 ** (amp / 20.0)) * np.exp(1j * fase)  # (297, 3, 114, 10)
            H_dyn = H - H.mean(axis=-1, keepdims=True)

            DD = np.fft.fftshift(
                np.fft.fft(np.fft.ifft(H, axis=-2), axis=-1),
                axes=(-2, -1),
            ) * escala_unitaria
            DD_dyn = np.fft.fftshift(
                np.fft.fft(np.fft.ifft(H_dyn, axis=-2), axis=-1),
                axes=(-2, -1),
            ) * escala_unitaria

            soma_pow += (np.abs(DD) ** 2).mean(axis=(0, 1))
            soma_dyn_pow += (np.abs(DD_dyn) ** 2).mean(axis=(0, 1))
            n_seq += 1
            n_janelas += H.shape[0]
            n_realizacoes += H.shape[0] * H.shape[1]

        res[f"{acao}_pow"] = soma_pow / n_seq
        res[f"{acao}_dyn_pow"] = soma_dyn_pow / n_seq
        res[f"{acao}_meta"] = np.array([n_seq, n_janelas, n_realizacoes], dtype=np.int64)
        print(f"  {acao} ({nome}): {n_seq} seqs, {n_janelas} janelas de 100 ms "
              f"({n_realizacoes} realizações antena×quadro)")

    return res


def _bordas_grade(centros: np.ndarray) -> np.ndarray:
    """Bordas para pcolormesh centrado exatamente nos bins discretos."""
    passo = float(centros[1] - centros[0])
    return np.concatenate([[centros[0] - passo / 2.0], centros + passo / 2.0])


def plotar_classe(
    acao: str,
    titulo_acao: str,
    destino: Path,
    res: Dict[str, np.ndarray],
    limites: Tuple[float, float, float],
) -> None:
    """Gera o gráfico individual Delay × Doppler (100 ms) para uma classe."""
    ref_global, max_dyn_perfil, max_pdp_dyn = limites
    taus = res["taus_ns"]
    fd = res["fd_hz"]

    # Recorte físico ao redor do pico de multipercurso [-250, +250] ns
    mask_tau = (taus >= -250.0) & (taus <= 250.0)
    taus_rec = taus[mask_tau]

    pow_tot = res[f"{acao}_pow"]
    pow_dyn = res[f"{acao}_dyn_pow"]
    pow_tot_rec = pow_tot[mask_tau]
    pow_dyn_rec = pow_dyn[mask_tau]

    # Energia dinâmica como fração da energia total da janela
    frac_din = 100.0 * float(pow_dyn.sum() / pow_tot.sum())

    # Mapas em dB relativos ao pico global entre as 4 classes (mesma escala!)
    db_tot = 10.0 * np.log10(pow_tot_rec / ref_global + 1e-12)
    db_dyn = 10.0 * np.log10(pow_dyn_rec / ref_global + 1e-12)
    # Mascara o bin 0 Hz no painel dinâmico (zerado pela remoção de média)
    db_dyn_plot = np.ma.masked_where(np.broadcast_to(fd == 0, db_dyn.shape), db_dyn)

    # Perfis marginais
    pdp_tot_db = 10.0 * np.log10(pow_tot_rec.sum(axis=1) / pow_tot.sum(axis=1).max() + 1e-12)
    pdp_dyn_db = 10.0 * np.log10(pow_dyn_rec.sum(axis=1) / pow_tot.sum(axis=1).max() + 1e-12)

    dop_dyn_mil = pow_dyn.sum(axis=0) / 1e3  # soma em todas as subportadoras/atrasos (×10^3)
    mask_nz = fd != 0

    fig = plt.figure(figsize=(16.8, 5.6))
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.15, 1.15, 1.05],
        height_ratios=[1.0, 1.0],
        wspace=0.42,
        hspace=0.45,
        left=0.05, right=0.975, top=0.81, bottom=0.14,
    )

    ax_tot = fig.add_subplot(gs[:, 0])
    ax_dyn = fig.add_subplot(gs[:, 1])
    ax_pdp = fig.add_subplot(gs[0, 2])
    ax_dop = fig.add_subplot(gs[1, 2])

    fd_edges = _bordas_grade(fd)
    tau_edges = _bordas_grade(taus_rec)

    # --- Painel 1: Mapa 2D completo Delay x Doppler (dB) ----------------------
    im1 = ax_tot.pcolormesh(
        fd_edges, tau_edges, db_tot,
        cmap="inferno", vmin=-45.0, vmax=0.5, shading="flat",
    )
    ax_tot.axvline(0, color="white", ls="--", lw=0.8, alpha=0.55)
    ax_tot.axhline(0, color="white", ls="--", lw=0.8, alpha=0.55)
    ax_tot.set_title("1. Impulsão completa |h(τ, f_D)|² (dB)", loc="left", pad=8)
    ax_tot.set_xlabel("Desvio Doppler f_D (Hz)")
    ax_tot.set_ylabel("Atraso relativo τ (ns)  [Δτ = 25 ns]")
    ax_tot.set_xticks(fd)
    ax_tot.tick_params(axis="x", labelsize=8.5)
    ax_tot.set_yticks(np.arange(-250, 251, 50))
    cb1 = fig.colorbar(im1, ax=ax_tot, pad=0.02, fraction=0.046)
    cb1.set_label("Potência (dB rel. pico global)", fontsize=8.5)
    pico_tot_db = float(db_tot.max())
    pico_tot_str = "0.0" if abs(pico_tot_db) < 0.05 else f"{pico_tot_db:+.1f}"
    ax_tot.text(
        0.03, 0.96,
        f"Pico em (0 ns, 0 Hz): {pico_tot_str} dB\n"
        f"Energia dinâmica (f_D ≠ 0): {frac_din:.2f}%",
        transform=ax_tot.transAxes, va="top", ha="left", fontsize=8.2,
        color="white",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0b0b0b", ec="none", alpha=0.65),
    )

    # --- Painel 2: Componente Dinâmica (sem clutter estático 0 Hz) ----------
    cmap_dyn = plt.get_cmap("inferno").copy()
    cmap_dyn.set_bad(color="#e9e8e4")
    im2 = ax_dyn.pcolormesh(
        fd_edges, tau_edges, db_dyn_plot,
        cmap=cmap_dyn, vmin=-42.0, vmax=-20.0, shading="flat",
    )
    ax_dyn.axhline(0, color="white", ls="--", lw=0.8, alpha=0.55)
    ax_dyn.text(
        0.0, -175.0, "clutter 0 Hz removido",
        ha="center", va="center", rotation=90, fontsize=7.6, color=TINTA_2,
    )
    ax_dyn.set_title("2. Componente dinâmica |h_din(τ, f_D)|² (sem 0 Hz)", loc="left", pad=8)
    ax_dyn.set_xlabel("Desvio Doppler f_D (Hz)")
    ax_dyn.set_ylabel("Atraso relativo τ (ns)")
    ax_dyn.set_xticks(fd)
    ax_dyn.tick_params(axis="x", labelsize=8.5)
    ax_dyn.set_yticks(np.arange(-250, 251, 50))
    cb2 = fig.colorbar(im2, ax=ax_dyn, pad=0.02, fraction=0.046)
    cb2.set_label("Potência dinâmica (dB rel. pico)", fontsize=8.5)
    pico_dyn_db = float(db_dyn[:, mask_nz].max())
    ax_dyn.text(
        0.03, 0.96,
        f"Pico dinâmico (±10 Hz): {pico_dyn_db:+.1f} dB",
        transform=ax_dyn.transAxes, va="top", ha="left", fontsize=8.2,
        color="white",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0b0b0b", ec="none", alpha=0.65),
    )

    # --- Painel 3a: Perfil de Atraso (Impulsão no Delay) --------------------
    ax_pdp.plot(taus_rec, pdp_tot_db, color=AZUL, lw=1.9, marker="o", ms=3.0,
                label="Total (inclui estático)")
    ax_pdp.plot(taus_rec, pdp_dyn_db, color=LARANJA, lw=1.9, marker="s", ms=3.0,
                label="Dinâmico (f_D ≠ 0 Hz)")
    ax_pdp.axvline(0, color=TINTA_2, ls=":", lw=0.9)
    ax_pdp.set_title("3a. Perfil de atraso (Delay)", loc="left", pad=6)
    ax_pdp.set_xlabel("Atraso relativo τ (ns)", fontsize=9)
    ax_pdp.set_ylabel("Potência (dB rel.)", fontsize=9)
    ax_pdp.set_xlim(-260, 260)
    ax_pdp.set_ylim(-46, 2)
    ax_pdp.set_xticks(np.arange(-200, 201, 100))
    ax_pdp.grid(color=GRADE, lw=0.7)
    ax_pdp.spines["top"].set_visible(False)
    ax_pdp.spines["right"].set_visible(False)
    ax_pdp.legend(frameon=False, fontsize=8, loc="upper right")

    # --- Painel 3b: Espectro Doppler Dinâmico (escala fixa entre classes) ---
    cores_bar = [LARANJA if abs(f) == 10 else ("#f0945d" if abs(f) == 20 else "#f6bf9d")
                 for f in fd[mask_nz]]
    ax_dop.bar(fd[mask_nz], dop_dyn_mil[mask_nz], width=7.2, color=cores_bar,
               edgecolor=TINTA, linewidth=0.4, zorder=2)
    ax_dop.axvline(0, color=TINTA_2, ls=":", lw=0.9, zorder=1)
    ax_dop.set_title("3b. Energia Doppler dinâmica (escala fixa)", loc="left", pad=6)
    ax_dop.set_xlabel("Desvio Doppler f_D (Hz)", fontsize=9)
    ax_dop.set_ylabel("Energia (×10³)", fontsize=9)
    ax_dop.set_xticks(fd)
    ax_dop.tick_params(axis="x", labelsize=8)
    ax_dop.set_ylim(0, max_dyn_perfil * 1.18)
    ax_dop.grid(axis="y", color=GRADE, lw=0.7, zorder=0)
    ax_dop.spines["top"].set_visible(False)
    ax_dop.spines["right"].set_visible(False)

    # Anota valores em ±10 Hz e ±20 Hz
    for f_val in (-20.0, -10.0, 10.0, 20.0):
        idx = int(np.argmin(np.abs(fd - f_val)))
        val = dop_dyn_mil[idx]
        ax_dop.text(f_val, val + max_dyn_perfil * 0.025, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=7.6, color=TINTA)

    # --- Título e rodapé -----------------------------------------------------
    meta = res.get(f"{acao}_meta")
    if meta is not None:
        n_seq, n_jan, n_real = int(meta[0]), int(meta[1]), int(meta[2])
        info_n = f"{n_seq} sujeitos × {n_jan // n_seq} quadros = {n_jan:,} janelas de 100 ms ({n_real:,} realizações c/ 3 antenas RX)".replace(",", ".")
    else:
        info_n = "40 sujeitos × 297 quadros = 11.880 janelas de 100 ms (35.640 realizações c/ 3 antenas RX)"

    fig.suptitle(
        f"Resposta ao Impulso Delay × Doppler (janela de 100 ms) — {acao}: {titulo_acao}",
        x=0.05, y=0.96, ha="left", fontweight="bold", fontsize=13.5,
    )
    fig.text(
        0.05, 0.895,
        f"Média de {info_n} | CSI complexo pós-sanitização de fase (40 MHz @ 5 GHz, fs = 100 Hz)",
        fontsize=9.2, color=TINTA_2, ha="left",
    )
    fig.text(
        0.05, 0.025,
        "Transformada 2D: IFFT nas 114 subportadoras (Δτ = 25 ns) × FFT nas 10 amostras temporais de 100 ms (Δf_D = 10 Hz). "
        "Mesma escala de cores e eixo Y nas 4 classes para comparação direta.",
        fontsize=8.0, color=TINTA_2, ha="left",
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"--> {destino}")


def plotar_diferencial(
    acao_a: str,
    nome_a: str,
    acao_b: str,
    nome_b: str,
    destino: Path,
    res: Dict[str, np.ndarray],
    lim_dop_diff: float,
) -> None:
    """Gera o espectro diferencial Delay × Doppler entre duas classes (A − B)."""
    taus = res["taus_ns"]
    fd = res["fd_hz"]
    mask_tau = (taus >= -250.0) & (taus <= 250.0)
    taus_rec = taus[mask_tau]
    mask_nz = fd != 0

    pa = res[f"{acao_a}_pow"][mask_tau]
    pb = res[f"{acao_b}_pow"][mask_tau]
    da = res[f"{acao_a}_dyn_pow"][mask_tau]
    db = res[f"{acao_b}_dyn_pow"][mask_tau]

    # 1) Razão espectral em dB: 10*log10(P_A / P_B)
    ratio_db = 10.0 * np.log10((pa + 1e-12) / (pb + 1e-12))
    # 2) Diferença absoluta de potência dinâmica (×10^3)
    diff_dyn_mil = (da - db) / 1e3
    diff_dyn_plot = np.ma.masked_where(np.broadcast_to(fd == 0, diff_dyn_mil.shape), diff_dyn_mil)

    # 3) Marginais diferenciais
    pdp_tot_diff_db = 10.0 * np.log10((pa.sum(axis=1) + 1e-12) / (pb.sum(axis=1) + 1e-12))
    pdp_dyn_diff_db = 10.0 * np.log10((da.sum(axis=1) + 1e-12) / (db.sum(axis=1) + 1e-12))
    dop_diff_mil = (res[f"{acao_a}_dyn_pow"].sum(axis=0) - res[f"{acao_b}_dyn_pow"].sum(axis=0)) / 1e3

    diff_din_global_pct = 100.0 * float(
        (res[f"{acao_a}_dyn_pow"].sum() - res[f"{acao_b}_dyn_pow"].sum())
        / res[f"{acao_b}_dyn_pow"].sum()
    )
    diff_din_global_db = 10.0 * float(
        np.log10(res[f"{acao_a}_dyn_pow"].sum() / res[f"{acao_b}_dyn_pow"].sum())
    )

    fig = plt.figure(figsize=(16.8, 5.6))
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.15, 1.15, 1.05],
        height_ratios=[1.0, 1.0],
        wspace=0.42,
        hspace=0.45,
        left=0.05, right=0.975, top=0.81, bottom=0.14,
    )

    ax_rat = fig.add_subplot(gs[:, 0])
    ax_abs = fig.add_subplot(gs[:, 1])
    ax_pdp = fig.add_subplot(gs[0, 2])
    ax_dop = fig.add_subplot(gs[1, 2])

    fd_edges = _bordas_grade(fd)
    tau_edges = _bordas_grade(taus_rec)

    # --- Painel 1: Razão espectral 10*log10(P_A / P_B) -----------------------
    im1 = ax_rat.pcolormesh(
        fd_edges, tau_edges, ratio_db,
        cmap="RdBu_r", vmin=-2.0, vmax=2.0, shading="flat",
    )
    ax_rat.axvline(0, color=TINTA, ls="--", lw=0.8, alpha=0.45)
    ax_rat.axhline(0, color=TINTA, ls="--", lw=0.8, alpha=0.45)
    ax_rat.set_title("1. Razão espectral Δ = 10·log₁₀(P_A / P_B) [dB]", loc="left", pad=8)
    ax_rat.set_xlabel("Desvio Doppler f_D (Hz)")
    ax_rat.set_ylabel("Atraso relativo τ (ns)  [Δτ = 25 ns]")
    ax_rat.set_xticks(fd)
    ax_rat.tick_params(axis="x", labelsize=8.5)
    ax_rat.set_yticks(np.arange(-250, 251, 50))
    cb1 = fig.colorbar(im1, ax=ax_rat, pad=0.02, fraction=0.046)
    cb1.set_label(f"dB  (Azul: {acao_b} > {acao_a} | Vermelho: {acao_a} > {acao_b})", fontsize=8.0)
    ax_rat.text(
        0.03, 0.96,
        f"Δ energia dinâmica global:\n{diff_din_global_pct:+.1f}% ({diff_din_global_db:+.2f} dB)",
        transform=ax_rat.transAxes, va="top", ha="left", fontsize=8.2,
        color=TINTA,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRADE, alpha=0.9),
    )

    # --- Painel 2: Diferença absoluta de energia dinâmica (A - B, x10^3) ---
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad(color="#e9e8e4")
    im2 = ax_abs.pcolormesh(
        fd_edges, tau_edges, diff_dyn_plot,
        cmap=cmap_div, vmin=-14.0, vmax=14.0, shading="flat",
    )
    ax_abs.axhline(0, color=TINTA, ls="--", lw=0.8, alpha=0.45)
    ax_abs.text(
        0.0, -175.0, "clutter 0 Hz removido",
        ha="center", va="center", rotation=90, fontsize=7.6, color=TINTA_2,
    )
    ax_abs.set_title("2. Diferença absoluta dinâmica (P_A − P_B) [×10³]", loc="left", pad=8)
    ax_abs.set_xlabel("Desvio Doppler f_D (Hz)")
    ax_abs.set_ylabel("Atraso relativo τ (ns)")
    ax_abs.set_xticks(fd)
    ax_abs.tick_params(axis="x", labelsize=8.5)
    ax_abs.set_yticks(np.arange(-250, 251, 50))
    cb2 = fig.colorbar(im2, ax=ax_abs, pad=0.02, fraction=0.046)
    cb2.set_label(f"Δ Energia (×10³)  ({acao_a} − {acao_b})", fontsize=8.2)
    fatia_nz = diff_dyn_mil[:, mask_nz]
    pico_abs = float(fatia_nz.ravel()[np.argmax(np.abs(fatia_nz))])
    ax_abs.text(
        0.03, 0.96,
        f"Pico |Δ| dinâmico: {pico_abs:+.2f} ×10³",
        transform=ax_abs.transAxes, va="top", ha="left", fontsize=8.2,
        color=TINTA,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRADE, alpha=0.9),
    )

    # --- Painel 3a: Diferença marginal no Delay (dB) ----------------------
    ax_pdp.axhline(0, color=TINTA_2, ls="-", lw=0.9)
    ax_pdp.axvline(0, color=TINTA_2, ls=":", lw=0.9)
    ax_pdp.plot(taus_rec, pdp_tot_diff_db, color=AZUL, lw=1.8, marker="o", ms=3.0,
                label="Total (inclui 0 Hz)")
    ax_pdp.plot(taus_rec, pdp_dyn_diff_db, color=LARANJA, lw=1.8, marker="s", ms=3.0,
                label="Dinâmico (f_D ≠ 0 Hz)")
    ax_pdp.set_title(f"3a. Diferença no Delay ({acao_a} / {acao_b})", loc="left", pad=6)
    ax_pdp.set_xlabel("Atraso relativo τ (ns)", fontsize=9)
    ax_pdp.set_ylabel("Razão (dB)", fontsize=9)
    ax_pdp.set_xlim(-260, 260)
    ax_pdp.set_ylim(-1.6, 1.6)
    ax_pdp.set_xticks(np.arange(-200, 201, 100))
    ax_pdp.grid(color=GRADE, lw=0.7)
    ax_pdp.spines["top"].set_visible(False)
    ax_pdp.spines["right"].set_visible(False)
    ax_pdp.legend(frameon=False, fontsize=7.8, loc="lower right")

    # --- Painel 3b: Diferença marginal no Doppler dinâmico (escala fixa) ----
    vals_dop = dop_diff_mil[mask_nz]
    cores_bar = [LARANJA if v >= 0 else AZUL for v in vals_dop]
    ax_dop.axhline(0, color=TINTA_2, ls="-", lw=0.9, zorder=1)
    ax_dop.axvline(0, color=TINTA_2, ls=":", lw=0.9, zorder=1)
    ax_dop.bar(fd[mask_nz], vals_dop, width=7.2, color=cores_bar,
               edgecolor=TINTA, linewidth=0.4, zorder=2)
    ax_dop.set_title("3b. Δ Energia Doppler dinâmica (escala fixa)", loc="left", pad=6)
    ax_dop.set_xlabel("Desvio Doppler f_D (Hz)", fontsize=9)
    ax_dop.set_ylabel(f"Δ Energia ({acao_a}−{acao_b}) ×10³", fontsize=8.5)
    ax_dop.set_xticks(fd)
    ax_dop.tick_params(axis="x", labelsize=8)
    ax_dop.set_ylim(-lim_dop_diff * 0.25, lim_dop_diff * 1.18)
    ax_dop.grid(axis="y", color=GRADE, lw=0.7, zorder=0)
    ax_dop.spines["top"].set_visible(False)
    ax_dop.spines["right"].set_visible(False)

    for f_val in (-20.0, -10.0, 10.0, 20.0):
        idx = int(np.argmin(np.abs(fd - f_val)))
        val = dop_diff_mil[idx]
        desloc = lim_dop_diff * 0.03 if val >= 0 else -lim_dop_diff * 0.05
        ax_dop.text(f_val, val + desloc, f"{val:+.1f}",
                    ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=7.5, color=TINTA)

    fig.suptitle(
        f"Espectro Diferencial Delay × Doppler (100 ms) — {acao_a} ({nome_a}) vs {acao_b} ({nome_b})",
        x=0.05, y=0.96, ha="left", fontweight="bold", fontsize=13.2,
    )
    fig.text(
        0.05, 0.895,
        f"Comparação direta sobre a média de 11.880 janelas de 100 ms por classe | "
        f"Valores positivos (vermelho/laranja): {acao_a} > {acao_b} | Negativos (azul): {acao_b} > {acao_a}",
        fontsize=9.2, color=TINTA_2, ha="left",
    )
    fig.text(
        0.05, 0.025,
        "Mesma escala divergente e mesmo eixo Y nos dois pares para evidenciar a magnitude relativa das diferenças.",
        fontsize=8.0, color=TINTA_2, ha="left",
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"--> {destino}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raiz", default=None, help="Raiz do dataset MM-Fi (contendo E01..E04)")
    parser.add_argument("--resumo", default=None, help="Arquivo .npz pré-calculado com as médias")
    parser.add_argument("--saida", default=str(RAIZ / "artifacts" / "figuras"),
                        help="Diretório de saída das figuras")
    args = parser.parse_args()

    if args.resumo and Path(args.resumo).is_file():
        print(f"--> Lendo resumo pré-calculado: {args.resumo}")
        with np.load(args.resumo) as npz:
            res = {k: npz[k] for k in npz.files}
    else:
        raiz = localizar_dataset(args.raiz)
        print(f"--> Dataset localizado em: {raiz}")
        res = calcular_resumo_delay_doppler(raiz)

    # Limites globais fixos para garantir comparabilidade visual entre as 4 classes
    ref_global = max(float(res[f"{a}_pow"].max()) for a, _, _ in CLASSES)
    max_dyn_perfil = max(
        float(res[f"{a}_dyn_pow"].sum(axis=0).max() / 1e3) for a, _, _ in CLASSES
    )
    max_pdp_dyn = max(
        float(res[f"{a}_dyn_pow"].sum(axis=1).max()) for a, _, _ in CLASSES
    )
    limites = (ref_global, max_dyn_perfil, max_pdp_dyn)

    pasta_saida = Path(args.saida)
    for acao, titulo, arquivo in CLASSES:
        plotar_classe(acao, titulo, pasta_saida / arquivo, res, limites)

    lim_dop_diff = max(
        float(np.abs(res[f"{a}_dyn_pow"].sum(axis=0) - res[f"{b}_dyn_pow"].sum(axis=0)).max() / 1e3)
        for a, _, b, _, _ in PARES_DIFERENCIAIS
    )
    for a, nome_a, b, nome_b, arquivo in PARES_DIFERENCIAIS:
        plotar_diferencial(a, nome_a, b, nome_b, pasta_saida / arquivo, res, lim_dop_diff)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
