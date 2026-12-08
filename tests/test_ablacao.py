"""
Testes da análise de ablação (Tarefas d e e) em scripts/analise_ablacao_ofdm.py.

Todos rodam sem o dataset (sinal e probabilidades sintéticas).

Uso:
    python -m pytest tests/test_ablacao.py -v
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.atributos import extrair_atributos, janelas_de_sequencia  # noqa: E402
from src.doppler import atributos_dop_amp, atributos_dop_cm  # noqa: E402
from src.mmfi import N_QUADROS, PROTOCOLO_1, PROTOCOLO_2, PROTOCOLO_3, sanitizar_fase_lote  # noqa: E402


def _carregar_script():
    espec = importlib.util.spec_from_file_location(
        "analise_ablacao_ofdm", RAIZ / "scripts" / "analise_ablacao_ofdm.py"
    )
    mod = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(mod)
    return mod


ablacao = _carregar_script()
ACOES = tuple(sorted(PROTOCOLO_3))


def test_indices_subportadoras_tamanhos_e_limites():
    cen = ablacao.indices_subportadoras()
    assert len(cen["todas_114"]) == 114
    assert len(cen["sem_bordas"]) == 94
    assert len(cen["bloco_a_0_56"]) == 57
    assert len(cen["bloco_b_57_113"]) == 57
    assert len(cen["decimado_1_2"]) == 57

    assert not set(cen["bloco_a_0_56"]) & set(cen["bloco_b_57_113"])
    assert set(cen["bloco_a_0_56"]) | set(cen["bloco_b_57_113"]) == set(range(114))
    # Bordas de ambos os blocos de 20 MHz devem estar ausentes em sem_bordas
    for idx_borda in (0, 4, 52, 56, 57, 61, 109, 113):
        assert idx_borda not in set(cen["sem_bordas"])
    assert 5 in set(cen["sem_bordas"]) and 62 in set(cen["sem_bordas"])
    assert np.array_equal(cen["decimado_1_2"], np.arange(0, 114, 2))


def test_extracao_sequencia_bate_com_atributos_e_doppler(monkeypatch):
    rng = np.random.default_rng(42)
    amp = rng.normal(25.0, 2.0, size=(N_QUADROS, 3, 114, 10)).astype(np.float32)
    fase = rng.uniform(-np.pi, np.pi, size=(N_QUADROS, 3, 114, 10)).astype(np.float32)

    monkeypatch.setattr(ablacao, "carregar_csi_sequencia", lambda s, a, r=None: (amp, fase))
    _, am, as_, fcm, fcs, fsm, fss, da_c, dc_c = ablacao._extrair_uma_sequencia(
        (0, "S01", "A01", ".", 30, 30)
    )

    iv = janelas_de_sequencia(N_QUADROS, 30, 30)
    blocos_a = np.stack([amp[i:f] for i, f in iv])
    blocos_fs = np.stack([sanitizar_fase_lote(fase)[i:f] for i, f in iv])
    ref_base = extrair_atributos(blocos_a, blocos_fs)
    obt_base = np.concatenate(
        [am.reshape(9, -1), as_.reshape(9, -1), fsm.reshape(9, -1), fss.reshape(9, -1)],
        axis=1,
    )
    np.testing.assert_allclose(obt_base, ref_base, rtol=1e-5, atol=1e-5)

    # Verifica que fase crua difere da sanitizada
    assert not np.allclose(fcm, fsm)
    assert fcs.shape == (9, 3, 114)

    ref_da = atributos_dop_amp(amp, iv)
    ref_dc = atributos_dop_cm(amp, fase, iv)
    np.testing.assert_allclose(da_c["todas_114"], ref_da, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dc_c["todas_114"], ref_dc, rtol=1e-5, atol=1e-5)


def test_montar_matriz_banco_dimensoes_por_modo_e_cenario():
    seqs = [("S01", "A01"), ("S02", "A02")]
    cen = ablacao.indices_subportadoras()
    banco = {
        "linhas": {s: i for i, s in enumerate(seqs)},
        "n_janelas": 9,
        "amp_mean": np.ones((2, 9, 3, 114), dtype=np.float32),
        "amp_std": np.zeros((2, 9, 3, 114), dtype=np.float32),
        "fc_mean": np.full((2, 9, 3, 114), 2.0, dtype=np.float32),
        "fc_std": np.zeros((2, 9, 3, 114), dtype=np.float32),
        "fs_mean": np.full((2, 9, 3, 114), 3.0, dtype=np.float32),
        "fs_std": np.zeros((2, 9, 3, 114), dtype=np.float32),
        "dop_amp": {k: np.zeros((2, 9, 153), dtype=np.float32) for k in cen},
        "dop_cm": {k: np.zeros((2, 9, 300), dtype=np.float32) for k in cen},
    }

    X_amp, y, g = ablacao.montar_matriz_banco(banco, seqs, ("A01", "A02"), "so_amplitude")
    assert X_amp.shape == (18, 684)
    assert list(y) == [0] * 9 + [1] * 9
    assert list(g) == [0] * 9 + [1] * 9

    X_crua, _, _ = ablacao.montar_matriz_banco(banco, seqs, ("A01", "A02"), "amp_fase_crua")
    assert X_crua.shape == (18, 1368)
    assert np.all(X_crua[:, 684:1026] == 2.0)

    X_san, _, _ = ablacao.montar_matriz_banco(banco, seqs, ("A01", "A02"), "base_sanitizada")
    assert X_san.shape == (18, 1368)
    assert np.all(X_san[:, 684:1026] == 3.0)

    X_dop, _, _ = ablacao.montar_matriz_banco(banco, seqs, ("A01", "A02"), "base_doppler")
    assert X_dop.shape == (18, 1821)

    X_bordas, _, _ = ablacao.montar_matriz_banco(
        banco, seqs, ("A01", "A02"), "base_doppler", cenario_ofdm="sem_bordas"
    )
    assert X_bordas.shape == (18, 4 * 3 * 94 + 153 + 300)

    with pytest.raises(ValueError, match="Modo inválido"):
        ablacao.montar_matriz_banco(banco, seqs, ("A01", "A02"), "invalido")


def test_avaliar_cenario_rf_sintetico():
    rng = np.random.default_rng(0)
    n_classes = 3
    X_tr = rng.normal(size=(90, 8)).astype(np.float32)
    y_tr = np.repeat(np.arange(n_classes), 30)
    X_tr[y_tr == 0, 0] += 5.0
    X_tr[y_tr == 1, 1] += 5.0
    X_tr[y_tr == 2, 2] += 5.0

    X_te = rng.normal(size=(27, 8)).astype(np.float32)
    y_te = np.repeat(np.arange(n_classes), 9)
    g_te = np.repeat(np.arange(9), 3)
    X_te[y_te == 0, 0] += 5.0
    X_te[y_te == 1, 1] += 5.0
    X_te[y_te == 2, 2] += 5.0

    res = ablacao.avaliar_cenario_rf(X_tr, y_tr, X_te, y_te, g_te, n_classes, seeds=(0, 1))
    assert res["n_atributos"] == 8
    assert len(res["execucoes"]) == 2
    assert res["resumo"]["por_sequencia"]["media"] > 0.9


def test_analise_p1_p2_e_contralateral_e_figura(tmp_path):
    # 1 sequência por ação (27 sequências), 2 janelas por sequência = 54 janelas
    sequencias = [("S05", a) for a in ACOES]
    grupos = np.repeat(np.arange(len(ACOES)), 2)
    y = np.repeat(np.arange(len(ACOES)), 2)
    proba = np.full((len(y), len(ACOES)), 0.01, dtype=np.float32)

    idx = {a: i for i, a in enumerate(ACOES)}
    for k, a in enumerate(ACOES):
        sl = slice(2 * k, 2 * k + 2)
        if a in PROTOCOLO_1:
            # P1 acerta tudo, exceto A20 que é trocada por A21
            if a == "A20":
                proba[sl, idx["A21"]] = 0.8
            else:
                proba[sl, idx[a]] = 0.8
        else:
            # P2 erra tudo (chuta A02, que pertence a P1)
            proba[sl, idx["A02"]] = 0.8

    proba /= proba.sum(axis=1, keepdims=True)
    dados_npz = {
        "probabilidades": proba,
        "y": y,
        "grupos": grupos,
        "acoes": np.array(ACOES),
        "sequencias": np.array(sequencias),
    }

    p12 = ablacao.analisar_p1_p2(dados_npz)
    assert p12["P1_diarias"]["n_acoes"] == 14
    assert p12["P2_reabilitacao"]["n_acoes"] == 13
    assert p12["P1_diarias"]["por_sequencia"]["acuracia"] == pytest.approx(13 / 14)
    assert p12["P2_reabilitacao"]["por_sequencia"]["acuracia"] == pytest.approx(0.0)

    contra = ablacao.analisar_confusoes_contralaterais(dados_npz)
    par_20_21 = next(p for p in contra["pares"] if p["par"] == "A20<->A21")
    assert par_20_21["por_janela"]["a_como_b"] == pytest.approx(1.0)
    assert par_20_21["por_janela"]["b_como_a"] == pytest.approx(0.0)
    assert par_20_21["por_janela"]["taxa_troca_contralateral"] == pytest.approx(0.5)

    top = ablacao.principais_confusoes(dados_npz, top_k=5)
    assert len(top) == 5
    assert top[0]["contagem_janelas"] == 2

    # Testa geração da figura com estrutura sintética
    fake_res = {
        "ablacao_preprocessamento": {
            k: {"resumo": {"por_janela": {"media": 0.1 + i * 0.02, "desvio": 0.005},
                           "por_sequencia": {"media": 0.12 + i * 0.03, "desvio": 0.01}}}
            for i, k in enumerate(("so_amplitude", "amp_fase_crua", "base_sanitizada", "base_doppler"))
        },
        "ablacao_subportadoras": {
            k: {"resumo": {"por_janela": {"media": 0.15 + i * 0.01, "desvio": 0.004},
                           "por_sequencia": {"media": 0.18 + i * 0.01, "desvio": 0.008}}}
            for i, k in enumerate(("todas_114", "sem_bordas", "bloco_a_0_56", "bloco_b_57_113", "decimado_1_2"))
        },
        "analise_p1_p2": {
            "rf_doppler": p12,
            "rede_temporal": p12,
        },
    }
    fig_path = ablacao.gerar_figura_ablacao(fake_res, tmp_path / "res5.png")
    assert fig_path.is_file() and fig_path.stat().st_size > 10_000
