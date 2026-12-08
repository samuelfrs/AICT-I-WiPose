# Diretório do Dataset (MM-Fi)

> **Nota histórica — migração do Wi-Pose para o MM-Fi:**
> O projeto iniciou usando o dataset **Wi-Pose** (`dataset/Wi-Pose/Train/` e `Test/` em `.mat` HDF5), cujos achados de formato estão documentados em [`docs/analise-inicial.md`](../docs/analise-inicial.md) e atendidos pelo módulo legado [`src/dados.py`](../src/dados.py). A partir de setembro/2026 o projeto migrou para o **[MM-Fi](https://github.com/ybhbingo/MMFi_dataset)** (NeurIPS 2023), pois o Wi-Pose distribuía apenas amplitude (sem fase) e poses 2D. A justificativa completa está em [`docs/analise-mmfi.md`](../docs/analise-mmfi.md).

---

## Dataset Atual: MM-Fi (Versão Leve `MMFi_leve`)

O código principal ([`src/mmfi.py`](../src/mmfi.py)) suporta dois layouts automaticamente:
1. A árvore original do MM-Fi (`MMFi_Dataset/E01..E04/S01..S40/A01..A27/wifi-csi/frameNNN.mat` + `ground_truth.npy`, ~100 GB).
2. A **versão leve** (`MMFi_leve/E01..E04/S01..S40/A01..A27.npz`, ~6,21 GB extraídos), gerada por [`scripts/empacotar_mmfi.py`](../scripts/empacotar_mmfi.py) mantendo apenas WiFi CSI, mmWave e pose 3D.

### Como configurar com `MMFi_leve.zip`

Se você possui o arquivo `dataset/MMFi_leve.zip` (~6,21 GB), extraia-o dentro de `dataset/` de modo que exista a estrutura:

```text
dataset/MMFi_leve/
├── LEIAME.md
├── E01/S01/A01.npz ... A27.npz
├── ...
└── E04/S40/A01.npz ... A27.npz   (1.080 sequências ao todo)
```

`src/mmfi.caminho_dataset()` detecta `dataset/MMFi_leve/` automaticamente quando presente no repositório (e tanto `MMFi_leve/` quanto `dataset/*.zip` são ignorados pelo `.gitignore`).

Caso prefira armazenar o dataset em outro diretório (recomendado se o repositório estiver em pasta sincronizada em nuvem), aponte a variável de ambiente `MMFI_DATASET`:

```powershell
# PowerShell
$env:MMFI_DATASET = "C:\datasets\MMFi_leve"
```

```cmd
:: Prompt de Comando (cmd)
set MMFI_DATASET=C:\datasets\MMFi_leve
```

### Verificação de integridade e testes

1. Verifique todas as 1.080 sequências `.npz`:

```powershell
python scripts/verificar_pacote_mmfi.py --pacote dataset/MMFi_leve
```

2. Inspecione uma amostra CSI + pose 3D:

```powershell
python scripts/inspecionar_mmfi.py --sujeito S18 --acao A22 --quadro 120
```

3. Execute a suíte de testes (os testes `@precisa_dataset` passam a rodar automaticamente; apenas os 2 testes `@precisa_original` continuam pulados quando se usa a versão leve `.npz`):

```powershell
python -m pytest -v
```

### Características críticas dos dados no MM-Fi

- **CSI (`csi_amp`, `csi_fase`)**: forma `(297, 3, 114, 10)` — 297 quadros, 3 antenas RX, 114 subportadoras (canal de 40 MHz em 5 GHz, dividido em dois blocos de 20 MHz na subportadora 57), 10 amostras temporais por quadro (~100 Hz).
- **`csi_amp` está em dB** (faixa ~7 a ~51) e contém `-inf` (`log10(0)`) em ~3–6% dos quadros, já tratados por `src/mmfi.py`.
- **`csi_fase` é crua**, envolvida em $[-\pi, \pi]$, sanitizada por bloco de 20 MHz em `src/mmfi.sanitizar_fase`.
- **Pose 3D (`pose`)**: `(297, 17, 3)` em **metros**, padrão **Human3.6M** (não COCO), com o eixo **`y` crescendo para baixo** (cabeça tem `y` negativo).

---

## Referência Histórica: Wi-Pose (legado)

Para executar os scripts legados de Wi-Pose ([`src/dados.py`](../src/dados.py), [`scripts/inspecionar.py`](../scripts/inspecionar.py)), extraia o antigo `Wi-Pose.rar` em `dataset/Wi-Pose/Train/` e `dataset/Wi-Pose/Test/` (ou defina `WIPOSE_DATASET`). Cada `.mat` do Wi-Pose é MATLAB v7.3 (HDF5), lido com `h5py`, contendo apenas amplitude `(9, 30, 5)` sem fase e `SkeletonPoints` 2D com `y` antes de `x`.
