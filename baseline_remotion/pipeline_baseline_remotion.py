"""Pipeline completo de remoção de baseline estática e classificação em 4 classes.

Passos executados (sem modificar nenhum arquivo fora de ``baseline_remotion/``):
1. Seleciona >= 200 quadros (aqui 250) em que o voluntário está em pé e estático
   pelo critério de menor deslocamento máximo 3D das juntas ativas em ``pose``
   (exclusivamente dentre os 32 sujeitos de treino do protocolo S2).
2. Gera o sinal médio de referência (``baseline_estatica.npz``) após tratamento
   de valores não-finitos e sanitização de fase por bloco de 20 MHz, e salva
   um gráfico ilustrativo da baseline (``sinal_medio_baseline_estatica.png``).
3. Remove essa baseline estática de todas as janelas de 100 ms (``3 x 114 x 10``)
   das 4 classes:
   - A14: Levantar mão direita
   - A13: Levantar mão esquerda
   - A12: Agachar
   - A26: Saltar
4. Avalia 4 classificadores em divisão cross-subject (S2, zero vazamento):
   - Treino: 28 sujeitos | Validação: 4 sujeitos (S04, S14, S24, S34)
   - Teste:  8 sujeitos inéditos (S05, S10, S15, S20, S25, S30, S35, S40)
   Modelos: Random Forest, MLP, CNN 2D e RNN (Bi-GRU).
5. Salva métricas (``resultados_classificacao.json``) e gera as 4 matrizes de
   confusão individuais + gráfico comparativo em ``baseline_remotion/``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
SAIDA = Path(__file__).resolve().parent

# Constantes do MM-Fi
N_ANTENAS = 3
N_SUBPORTADORAS = 114
N_TEMPO = 10
N_QUADROS = 297
FRONTEIRA_20MHZ = 57
LARGURA_BANDA_HZ = 40e6
FS_HZ = 100.0

CLASSES = ("A14", "A13", "A12", "A26")
NOMES_CLASSES = {
    "A14": "Mão direita",
    "A13": "Mão esquerda",
    "A12": "Agachar",
    "A26": "Saltar",
}
NOMES_COMPLETOS = {
    "A14": "A14 — Levantar mão direita",
    "A13": "A13 — Levantar mão esquerda",
    "A12": "A12 — Agachar",
    "A26": "A26 — Saltar",
}

AMBIENTES = ("E01", "E02", "E03", "E04")
SUJEITOS = tuple(f"S{i:02d}" for i in range(1, 41))
SUJEITOS_TESTE_S2 = ("S05", "S10", "S15", "S20", "S25", "S30", "S35", "S40")
SUJEITOS_VAL_S2 = ("S04", "S14", "S24", "S34")
SUJEITOS_TREINO_S2 = tuple(
    s for s in SUJEITOS if s not in set(SUJEITOS_TESTE_S2) | set(SUJEITOS_VAL_S2)
)

# Ações em pé usadas para buscar quadros estáticos de referência (sem agachar/saltar)
ACOES_REFERENCIA_ESTATICA = ("A01", "A02", "A03", "A13", "A14", "A17", "A18")
N_FRAMES_ESTATICOS = 250  # >= 200 frames solicitados
SEED = 42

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
    "axes.titlesize": 12,
})


def localizar_dataset() -> Path:
    candidatos = []
    if env := os.environ.get("MMFI_DATASET"):
        candidatos.append(Path(env).expanduser())
    candidatos.extend([
        RAIZ_PROJETO / "dataset" / "MMFi_leve",
        RAIZ_PROJETO / "dataset" / "MMFi_leve" / "MMFi_leve",
        Path.home() / "Downloads" / "datas" / "MMFi_Dataset",
    ])
    for cand in candidatos:
        if (cand / "E01").is_dir():
            return cand
        if (cand / "MMFi_leve" / "E01").is_dir():
            return cand / "MMFi_leve"
    raise FileNotFoundError("Dataset MM-Fi não encontrado.")


def ambiente_do_sujeito(sujeito: str) -> str:
    return AMBIENTES[(int(sujeito[1:]) - 1) // 10]


def tratar_nao_finitos(amp: np.ndarray) -> np.ndarray:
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
    fase = np.asarray(fase, dtype=np.float64)
    saneada = np.empty_like(fase)
    for inicio, fim in ((0, FRONTEIRA_20MHZ), (FRONTEIRA_20MHZ, fase.shape[-2])):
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


def construir_baseline_estatica(raiz: Path) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Seleciona >= 200 quadros em pé estáticos via pose 3D (somente treino/val)
    e retorna ``(H_baseline, amp_dB_baseline, registros)``.
    """
    sujeitos_elegiveis = set(SUJEITOS_TREINO_S2) | set(SUJEITOS_VAL_S2)
    candidatos = []

    for acao in ACOES_REFERENCIA_ESTATICA:
        for suj in sorted(sujeitos_elegiveis):
            arq = raiz / ambiente_do_sujeito(suj) / suj / f"{acao}.npz"
            with np.load(arq) as d:
                pose = d["pose"]  # (297, 17, 3)

            # Altura cabeça (10) -> média dos pés (3, 6); eixo y cresce para baixo
            altura = pose[:, [3, 6], 1].mean(axis=1) - pose[:, 10, 1]
            disp = np.linalg.norm(np.diff(pose, axis=0), axis=-1)  # (296, 17)
            juntas_ativas = disp.max(axis=0) > 1e-6
            if not juntas_ativas.any():
                continue
            disp_max = disp[:, juntas_ativas].max(axis=1)
            disp_mean = disp[:, juntas_ativas].mean(axis=1)

            for q in range(1, N_QUADROS - 1):
                if altura[q] >= 1.10:
                    d_adj = float(max(disp_max[q - 1], disp_max[q]))
                    d_med = float(0.5 * (disp_mean[q - 1] + disp_mean[q]))
                    candidatos.append((d_adj, d_med, suj, acao, q, float(altura[q])))

    candidatos.sort(key=lambda x: x[0])
    selecionados = candidatos[:N_FRAMES_ESTATICOS]
    if len(selecionados) < 200:
        raise RuntimeError(f"Apenas {len(selecionados)} quadros estáticos encontrados.")

    # Agrupa por arquivo para leitura rápida
    por_arquivo: Dict[Tuple[str, str], List[int]] = {}
    for _, _, suj, acao, q, _ in selecionados:
        por_arquivo.setdefault((suj, acao), []).append(q)

    soma_H = np.zeros((N_ANTENAS, N_SUBPORTADORAS, N_TEMPO), dtype=np.complex128)
    soma_amp_db = np.zeros((N_ANTENAS, N_SUBPORTADORAS, N_TEMPO), dtype=np.float64)
    soma_fase = np.zeros((N_ANTENAS, N_SUBPORTADORAS, N_TEMPO), dtype=np.float64)

    for (suj, acao), quadros in por_arquivo.items():
        arq = raiz / ambiente_do_sujeito(suj) / suj / f"{acao}.npz"
        with np.load(arq) as d:
            amp = tratar_nao_finitos(d["csi_amp"][quadros].astype(np.float64))
            fase = sanitizar_fase_lote(d["csi_fase"][quadros])
        H = (10.0 ** (amp / 20.0)) * np.exp(1j * fase)
        soma_H += H.sum(axis=0)
        soma_amp_db += amp.sum(axis=0)
        soma_fase += fase.sum(axis=0)

    n = len(selecionados)
    # Média ao longo dos quadros E dos 10 instantes da janela estática -> (3, 114, 1)
    H_medio_tempo = soma_H / n
    H_baseline = H_medio_tempo.mean(axis=-1, keepdims=True)
    amp_db_medio = (soma_amp_db / n).mean(axis=-1, keepdims=True)
    fase_media = (soma_fase / n).mean(axis=-1, keepdims=True)

    registros = [
        {
            "sujeito": suj,
            "acao": acao,
            "quadro": q,
            "deslocamento_max_mm": round(dmax * 1000.0, 3),
            "deslocamento_medio_mm": round(dmed * 1000.0, 3),
            "altura_m": round(alt, 3),
        }
        for dmax, dmed, suj, acao, q, alt in selecionados
    ]

    np.savez(
        SAIDA / "baseline_estatica.npz",
        H_baseline=H_baseline.astype(np.complex64),
        H_baseline_temporal=H_medio_tempo.astype(np.complex64),
        amp_db_baseline=amp_db_medio.astype(np.float32),
        fase_baseline=fase_media.astype(np.float32),
        n_frames=np.array([n]),
    )
    plotar_baseline_estatica(H_baseline[:, :, 0], amp_db_medio[:, :, 0], registros)
    return H_baseline, amp_db_medio, registros


def plotar_baseline_estatica(
    H_base: np.ndarray, amp_db: np.ndarray, registros: List[dict]
) -> None:
    """Salva gráfico do sinal médio de referência (baseline estática)."""
    subs = np.arange(N_SUBPORTADORAS)
    dmaxs = [r["deslocamento_max_mm"] for r in registros]
    alturas = [r["altura_m"] for r in registros]

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.3))
    cores = (AZUL, LARANJA, AQUA)

    for m in range(N_ANTENAS):
        axs[0].plot(subs, np.abs(H_base[m]), color=cores[m], lw=1.7, label=f"Antena RX {m + 1}")
    axs[0].set_title("1. Amplitude linear média |H_base|")
    axs[0].set_xlabel("Subportadora (0–113)")
    axs[0].set_ylabel("Amplitude linear")
    axs[0].legend(frameon=False, fontsize=8.5)
    axs[0].grid(color=GRADE, lw=0.7)

    for m in range(N_ANTENAS):
        axs[1].plot(subs, np.angle(H_base[m]), color=cores[m], lw=1.7, label=f"Antena RX {m + 1}")
    axs[1].axvline(FRONTEIRA_20MHZ - 0.5, color=TINTA_2, ls=":", lw=1.0)
    axs[1].set_title("2. Fase média da baseline ∠H_base")
    axs[1].set_xlabel("Subportadora (0–113)")
    axs[1].set_ylabel("Fase (rad)")
    axs[1].grid(color=GRADE, lw=0.7)

    axs[2].hist(dmaxs, bins=20, color=AZUL, edgecolor=TINTA, alpha=0.85)
    axs[2].set_title(f"3. Deslocamento 3D dos {len(registros)} quadros")
    axs[2].set_xlabel("Deslocamento máx. das juntas (mm / 100 ms)")
    axs[2].set_ylabel("Nº de quadros")
    axs[2].grid(axis="y", color=GRADE, lw=0.7)
    axs[2].text(
        0.04, 0.94,
        f"Máximo: {max(dmaxs):.2f} mm\n"
        f"Mediana: {np.median(dmaxs):.2f} mm\n"
        f"Altura média: {np.mean(alturas):.2f} m\n"
        f"Sujeitos: {len(set(r['sujeito'] for r in registros))}",
        transform=axs[2].transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc=FUNDO, ec=GRADE),
    )

    for ax in axs:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Sinal médio de referência (baseline estática) — {len(registros)} quadros em pé via pose 3D",
        x=0.04, y=1.02, ha="left", fontweight="bold", fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(SAIDA / "sinal_medio_baseline_estatica.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def extrair_atributos_janela(H_rem: np.ndarray) -> np.ndarray:
    """Extrai vetor de atributos de uma sequência ``(297, 3, 114, 10)`` pós-remoção.

    Combina, por janela de 100 ms:
    - Média e desvio temporal de ``|H_rem|`` por antena × subportadora (684)
    - Perfil de atraso médio (IFFT sobre subportadoras, primeiros 32 bins × 3 antenas = 96)
    - Espectro Doppler na janela de 100 ms (FFT temporal, 10 bins × 3 antenas = 30)
    - Espectro Doppler da multiplicação conjugada entre os 3 pares de antenas (30)
    Total = 840 atributos por janela de 100 ms.
    """
    n_q = H_rem.shape[0]
    mag = np.abs(H_rem)  # (297, 3, 114, 10)

    # 1) Tempo-frequência: média e desvio ao longo dos 10 instantes (684)
    f_media = mag.mean(axis=-1).reshape(n_q, -1)
    f_desvio = mag.std(axis=-1).reshape(n_q, -1)

    # 2) Resposta ao impulso no Delay (IFFT sobre subportadoras, normalizada)
    cir = np.abs(np.fft.ifft(H_rem, axis=-2)) * np.sqrt(N_SUBPORTADORAS)
    # Primeiros 16 bins positivos e últimos 16 (atrasos curtos ao redor de 0 ns)
    cir_bins = np.concatenate([cir[:, :, :16, :], cir[:, :, -16:, :]], axis=2)
    f_delay = np.log1p(cir_bins.mean(axis=-1)).reshape(n_q, -1)  # (297, 96)

    # 3) Espectro Doppler na janela de 100 ms (10 bins por antena = 30)
    dd = np.fft.fft(H_rem, axis=-1) / np.sqrt(N_TEMPO)
    pot_dop = (np.abs(dd) ** 2).mean(axis=2)  # (297, 3, 10)
    pot_dop = pot_dop / (pot_dop.sum(axis=-1, keepdims=True) + 1e-12)
    f_dop = np.log(pot_dop + 1e-6).reshape(n_q, -1)  # (297, 30)

    # 4) Multiplicação conjugada entre pares de antenas (cancela fase comum)
    pares = ((0, 1), (0, 2), (1, 2))
    cm_partes = []
    for p, q in pares:
        z = H_rem[:, p] * np.conj(H_rem[:, q])  # (297, 114, 10)
        p_cm = (np.abs(np.fft.fft(z, axis=-1)) ** 2).mean(axis=1)  # (297, 10)
        p_cm = p_cm / (p_cm.sum(axis=-1, keepdims=True) + 1e-12)
        cm_partes.append(np.log(p_cm + 1e-6))
    f_cm = np.concatenate(cm_partes, axis=1)  # (297, 30)

    return np.concatenate([f_media, f_desvio, f_delay, f_dop, f_cm], axis=1).astype(np.float32)


def carregar_dados_com_remocao(
    raiz: Path, H_baseline: np.ndarray
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    """Carrega todas as 4 classes, remove a baseline e monta splits treino/val/teste."""
    splits_sujeitos = {
        "treino": SUJEITOS_TREINO_S2,
        "val": SUJEITOS_VAL_S2,
        "teste": SUJEITOS_TESTE_S2,
    }
    saida: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    H_base_b = H_baseline[None, ...]  # (1, 3, 114, 1)

    for nome_split, sujeitos in splits_sujeitos.items():
        n_seqs = len(sujeitos) * len(CLASSES)
        n_total = n_seqs * N_QUADROS
        X_tensor = np.empty((n_total, 6, N_SUBPORTADORAS, N_TEMPO), dtype=np.float32)
        X_tab = np.empty((n_total, 840), dtype=np.float32)
        y = np.empty(n_total, dtype=np.int64)

        idx = 0
        for suj in sujeitos:
            amb = ambiente_do_sujeito(suj)
            for rotulo, acao in enumerate(CLASSES):
                arq = raiz / amb / suj / f"{acao}.npz"
                with np.load(arq) as d:
                    amp = tratar_nao_finitos(d["csi_amp"].astype(np.float64))
                    fase = sanitizar_fase_lote(d["csi_fase"])
                H = (10.0 ** (amp / 20.0)) * np.exp(1j * fase)

                # Remoção da baseline estática de referência em todas as 4 classes
                H_rem = H - H_base_b

                fim = idx + N_QUADROS
                X_tensor[idx:fim, 0:3] = H_rem.real.astype(np.float32)
                X_tensor[idx:fim, 3:6] = H_rem.imag.astype(np.float32)
                X_tab[idx:fim] = extrair_atributos_janela(H_rem)
                y[idx:fim] = rotulo
                idx = fim

        saida[nome_split] = (X_tensor, X_tab, y)
        print(f"  Split {nome_split}: {len(sujeitos)} sujeitos, {n_total} janelas de 100 ms")

    return saida, 840


# ---------------------------------------------------------------------------
# Modelos PyTorch (MLP, CNN 2D, RNN Bi-GRU)
# ---------------------------------------------------------------------------

class ModeloMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.50),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.45),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModeloCNN(nn.Module):
    """CNN 2D sobre o tensor de 100 ms (6 canais Re/Im × 114 subportadoras × 10 tempos)."""
    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=(7, 3), stride=(3, 1), padding=(3, 1)),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(24, 48, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1)),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(48, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.45),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class ModeloRNN(nn.Module):
    """Codificador espectral por instante + Bi-GRU ao longo dos 10 passos de 100 ms."""
    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        # Para cada passo t (0..9), processa (6 canais, 114 subportadoras)
        self.stem = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gru = nn.GRU(
            input_size=48,
            hidden_size=48,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(96, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 6, 114, 10) -> (B, 10, 6, 114)
        b, c, s, t = x.shape
        xt = x.permute(0, 3, 1, 2).reshape(b * t, c, s)
        emb = self.stem(xt).squeeze(-1).reshape(b, t, 48)  # (B, 10, 48)
        out, _ = self.gru(emb)  # (B, 10, 96)
        pooled = out.mean(dim=1)
        return self.head(pooled)


def treinar_pytorch(
    modelo: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    epocas: int = 10,
    batch_size: int = 512,
    lr: float = 3e-4,
    weight_decay: float = 5e-3,
    nome: str = "Modelo",
) -> Tuple[np.ndarray, dict]:
    torch.manual_seed(SEED)
    dispositivo = torch.device("cpu")
    modelo = modelo.to(dispositivo)

    loader_tr = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size, shuffle=True,
    )
    loader_va = DataLoader(
        TensorDataset(torch.from_numpy(X_va)),
        batch_size=512, shuffle=False,
    )
    loader_te = DataLoader(
        TensorDataset(torch.from_numpy(X_te)),
        batch_size=512, shuffle=False,
    )

    otim = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=epocas)
    criterio = nn.CrossEntropyLoss()

    melhor_acc_val = -1.0
    melhor_estado = None
    melhor_epoca = 0

    t0 = time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        for xb, yb in loader_tr:
            otim.zero_grad()
            loss = criterio(modelo(xb), yb)
            loss.backward()
            otim.step()
        sched.step()

        modelo.eval()
        preds_va = []
        with torch.no_grad():
            for (xb,) in loader_va:
                preds_va.append(modelo(xb).argmax(dim=1).numpy())
        acc_va = float(accuracy_score(y_va, np.concatenate(preds_va)))
        if acc_va > melhor_acc_val:
            melhor_acc_val = acc_va
            melhor_epoca = ep
            melhor_estado = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}
        print(f"    [{nome}] época {ep:02d}/{epocas} — val acc: {100 * acc_va:.2f}%", flush=True)

    modelo.load_state_dict(melhor_estado)
    modelo.eval()
    preds_te = []
    with torch.no_grad():
        for (xb,) in loader_te:
            preds_te.append(modelo(xb).argmax(dim=1).numpy())
    y_pred = np.concatenate(preds_te)
    return y_pred, {
        "melhor_epoca": melhor_epoca,
        "val_acuracia": melhor_acc_val,
        "tempo_s": round(time.time() - t0, 1),
    }


def salvar_matriz_confusao(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    titulo_modelo: str,
    acc: float,
    destino: Path,
) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    rotulos = [f"{c}\n{NOMES_CLASSES[c]}" for c in CLASSES]

    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Proporção por classe real", fontsize=9)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            pct = 100.0 * cm_norm[i, j]
            cnt = cm[i, j]
            cor_txt = "white" if cm_norm[i, j] > 0.52 else TINTA
            ax.text(
                j, i, f"{pct:.1f}%\n({cnt})",
                ha="center", va="center", color=cor_txt, fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    ax.set_xticks(range(len(CLASSES)), rotulos, fontsize=9.5)
    ax.set_yticks(range(len(CLASSES)), rotulos, fontsize=9.5)
    ax.set_xlabel("Classe predita pelo modelo", fontsize=10)
    ax.set_ylabel("Classe verdadeira", fontsize=10)
    ax.set_title(
        f"Matriz de Confusão — {titulo_modelo}\n"
        f"Acurácia no teste S2 (8 sujeitos inéditos, 100 ms): {100 * acc:.2f}% (acaso: 25,0%)",
        loc="left", pad=10, fontsize=11,
    )
    fig.text(
        0.02, -0.02,
        f"Após remoção da baseline estática ({N_FRAMES_ESTATICOS} quadros em pé via pose 3D). "
        f"Teste: 2.376 janelas/classe (9.504 total).",
        fontsize=8.0, color=TINTA_2, ha="left",
    )
    fig.tight_layout()
    fig.savefig(destino, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"--> {destino}")
    return cm


def salvar_comparacao(resultados: List[dict], destino: Path) -> None:
    nomes = [r["modelo"] for r in resultados]
    accs = [r["teste_acuracia"] for r in resultados]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(nomes))
    cores = (AZUL, LARANJA, AQUA, "#7e57c2")
    barras = ax.bar(x, [100 * a for a in accs], width=0.52, color=cores, edgecolor=TINTA, lw=0.6, zorder=2)
    ax.axhline(25.0, color=TINTA_2, ls="--", lw=1.2, zorder=1, label="Acaso (4 classes = 25,0%)")

    for b, a in zip(barras, accs):
        ax.text(
            b.get_x() + b.get_width() / 2.0, 100 * a + 1.0,
            f"{100 * a:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_xticks(x, nomes, fontsize=10)
    ax.set_ylim(0, max(100 * max(accs) + 12.0, 45.0))
    ax.set_ylabel("Acurácia no teste S2 (%)")
    ax.set_title("Comparação dos 4 algoritmos após remoção da baseline estática (100 ms)", loc="left")
    ax.grid(axis="y", color=GRADE, lw=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"--> {destino}")


def main() -> int:
    SAIDA.mkdir(parents=True, exist_ok=True)
    raiz = localizar_dataset()
    print(f"--> Dataset em: {raiz}", flush=True)

    base_npz = SAIDA / "baseline_estatica.npz"
    reg_json = SAIDA / "frames_estaticos_selecionados.json"
    if base_npz.is_file() and reg_json.is_file():
        print("\n=== Etapa 1: Reaproveitando baseline_estatica.npz existente ===", flush=True)
        with np.load(base_npz) as d:
            H_base = d["H_baseline"].astype(np.complex128)
        registros = json.loads(reg_json.read_text(encoding="utf-8"))
    else:
        print(f"\n=== Etapa 1: Selecionando {N_FRAMES_ESTATICOS} quadros estáticos via pose 3D ===", flush=True)
        H_base, _, registros = construir_baseline_estatica(raiz)
        reg_json.write_text(json.dumps(registros, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    Deslocamento máx. nos {len(registros)} quadros: "
          f"{registros[0]['deslocamento_max_mm']:.2f} a {registros[-1]['deslocamento_max_mm']:.2f} mm", flush=True)

    print("\n=== Etapa 2: Removendo baseline estática das 4 classes (janelas de 100 ms) ===")
    splits, d_tab = carregar_dados_com_remocao(raiz, H_base)
    X_tr_ten, X_tr_tab, y_tr = splits["treino"]
    X_va_ten, X_va_tab, y_va = splits["val"]
    X_te_ten, X_te_tab, y_te = splits["teste"]

    # Padronização sem vazamento (fit apenas no treino)
    scaler_tab = StandardScaler()
    X_tr_tab_s = scaler_tab.fit_transform(X_tr_tab).astype(np.float32)
    X_va_tab_s = scaler_tab.transform(X_va_tab).astype(np.float32)
    X_te_tab_s = scaler_tab.transform(X_te_tab).astype(np.float32)

    media_ten = X_tr_ten.mean(axis=(0, 2, 3), keepdims=True)
    std_ten = X_tr_ten.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    X_tr_ten_s = ((X_tr_ten - media_ten) / std_ten).astype(np.float32)
    X_va_ten_s = ((X_va_ten - media_ten) / std_ten).astype(np.float32)
    X_te_ten_s = ((X_te_ten - media_ten) / std_ten).astype(np.float32)

    resultados = []

    # 1) Random Forest
    print("\n=== Etapa 3a: Random Forest ===", flush=True)
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=250, max_depth=24, min_samples_leaf=2, n_jobs=-1, random_state=SEED
    )
    rf.fit(X_tr_tab, y_tr)
    acc_va_rf = float(accuracy_score(y_va, rf.predict(X_va_tab)))
    y_pred_rf = rf.predict(X_te_tab)
    acc_te_rf = float(accuracy_score(y_te, y_pred_rf))
    print(f"    [Random Forest] val acc: {100 * acc_va_rf:.2f}% | teste S2 acc: {100 * acc_te_rf:.2f}% ({time.time() - t0:.1f}s)", flush=True)
    cm_rf = salvar_matriz_confusao(y_te, y_pred_rf, "Random Forest", acc_te_rf, SAIDA / "matriz_confusao_rf.png")
    res_rf = {
        "modelo": "Random Forest",
        "entrada": "840 atributos (tempo-freq + Delay + Doppler/CM da janela 100 ms)",
        "val_acuracia": acc_va_rf,
        "teste_acuracia": acc_te_rf,
        "confusao": cm_rf.tolist(),
        "relatorio": classification_report(y_te, y_pred_rf, target_names=CLASSES, output_dict=True),
    }
    (SAIDA / "resultado_rf.json").write_text(json.dumps(res_rf, ensure_ascii=False, indent=2), encoding="utf-8")
    resultados.append(res_rf)

    # 2) MLP
    print("\n=== Etapa 3b: MLP (PyTorch) ===", flush=True)
    y_pred_mlp, info_mlp = treinar_pytorch(
        ModeloMLP(d_tab, len(CLASSES)),
        X_tr_tab_s, y_tr, X_va_tab_s, y_va, X_te_tab_s,
        epocas=10, batch_size=512, lr=3e-4, weight_decay=5e-3, nome="MLP",
    )
    acc_te_mlp = float(accuracy_score(y_te, y_pred_mlp))
    print(f"    [MLP] melhor época {info_mlp['melhor_epoca']} (val {100 * info_mlp['val_acuracia']:.2f}%) | teste S2 acc: {100 * acc_te_mlp:.2f}%", flush=True)
    cm_mlp = salvar_matriz_confusao(y_te, y_pred_mlp, "MLP", acc_te_mlp, SAIDA / "matriz_confusao_mlp.png")
    res_mlp = {
        "modelo": "MLP",
        "entrada": "840 atributos padronizados (tempo-freq + Delay + Doppler/CM)",
        "teste_acuracia": acc_te_mlp,
        **info_mlp,
        "confusao": cm_mlp.tolist(),
        "relatorio": classification_report(y_te, y_pred_mlp, target_names=CLASSES, output_dict=True),
    }
    (SAIDA / "resultado_mlp.json").write_text(json.dumps(res_mlp, ensure_ascii=False, indent=2), encoding="utf-8")
    resultados.append(res_mlp)

    # 3) CNN 2D
    print("\n=== Etapa 3c: CNN 2D (PyTorch) ===", flush=True)
    y_pred_cnn, info_cnn = treinar_pytorch(
        ModeloCNN(len(CLASSES)),
        X_tr_ten_s, y_tr, X_va_ten_s, y_va, X_te_ten_s,
        epocas=8, batch_size=512, lr=5e-4, weight_decay=5e-3, nome="CNN",
    )
    acc_te_cnn = float(accuracy_score(y_te, y_pred_cnn))
    print(f"    [CNN] melhor época {info_cnn['melhor_epoca']} (val {100 * info_cnn['val_acuracia']:.2f}%) | teste S2 acc: {100 * acc_te_cnn:.2f}%", flush=True)
    cm_cnn = salvar_matriz_confusao(y_te, y_pred_cnn, "CNN 2D", acc_te_cnn, SAIDA / "matriz_confusao_cnn.png")
    res_cnn = {
        "modelo": "CNN 2D",
        "entrada": "Tensor 100 ms pós-remoção (6 canais Re/Im × 114 subportadoras × 10 tempos)",
        "teste_acuracia": acc_te_cnn,
        **info_cnn,
        "confusao": cm_cnn.tolist(),
        "relatorio": classification_report(y_te, y_pred_cnn, target_names=CLASSES, output_dict=True),
    }
    (SAIDA / "resultado_cnn.json").write_text(json.dumps(res_cnn, ensure_ascii=False, indent=2), encoding="utf-8")
    resultados.append(res_cnn)

    # 4) RNN (Bi-GRU)
    print("\n=== Etapa 3d: RNN Bi-GRU (PyTorch) ===", flush=True)
    y_pred_rnn, info_rnn = treinar_pytorch(
        ModeloRNN(len(CLASSES)),
        X_tr_ten_s, y_tr, X_va_ten_s, y_va, X_te_ten_s,
        epocas=8, batch_size=512, lr=5e-4, weight_decay=5e-3, nome="RNN",
    )
    acc_te_rnn = float(accuracy_score(y_te, y_pred_rnn))
    print(f"    [RNN] melhor época {info_rnn['melhor_epoca']} (val {100 * info_rnn['val_acuracia']:.2f}%) | teste S2 acc: {100 * acc_te_rnn:.2f}%", flush=True)
    cm_rnn = salvar_matriz_confusao(y_te, y_pred_rnn, "RNN (Bi-GRU)", acc_te_rnn, SAIDA / "matriz_confusao_rnn.png")
    res_rnn = {
        "modelo": "RNN (Bi-GRU)",
        "entrada": "Sequência temporal de 10 passos (6 × 114 subportadoras por passo em 100 ms)",
        "teste_acuracia": acc_te_rnn,
        **info_rnn,
        "confusao": cm_rnn.tolist(),
        "relatorio": classification_report(y_te, y_pred_rnn, target_names=CLASSES, output_dict=True),
    }
    (SAIDA / "resultado_rnn.json").write_text(json.dumps(res_rnn, ensure_ascii=False, indent=2), encoding="utf-8")
    resultados.append(res_rnn)

    salvar_comparacao(resultados, SAIDA / "comparacao_4_modelos.png")

    resumo = {
        "protocolo": "S2 cross-subject (28 treino / 4 validação / 8 teste inéditos)",
        "janela": "100 ms (1 quadro = 3 antenas × 114 subportadoras × 10 amostras)",
        "classes": {c: NOMES_COMPLETOS[c] for c in CLASSES},
        "baseline_estatica": {
            "n_frames": len(registros),
            "deslocamento_max_mm": registros[-1]["deslocamento_max_mm"],
            "deslocamento_mediano_mm": float(np.median([r["deslocamento_max_mm"] for r in registros])),
            "acoes_origem": sorted(set(r["acao"] for r in registros)),
            "n_sujeitos_origem": len(set(r["sujeito"] for r in registros)),
            "amostra_frames": registros[:20],
        },
        "splits": {
            "treino_sujeitos": list(SUJEITOS_TREINO_S2),
            "val_sujeitos": list(SUJEITOS_VAL_S2),
            "teste_sujeitos": list(SUJEITOS_TESTE_S2),
            "n_janelas_treino": int(len(y_tr)),
            "n_janelas_val": int(len(y_va)),
            "n_janelas_teste": int(len(y_te)),
        },
        "modelos": resultados,
    }
    (SAIDA / "resultados_classificacao.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (SAIDA / "frames_estaticos_selecionados.json").write_text(
        json.dumps(registros, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nConcluído! Resultados salvos em baseline_remotion/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
