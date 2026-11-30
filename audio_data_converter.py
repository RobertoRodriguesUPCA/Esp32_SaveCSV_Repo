"""
Converte o ESC-50 (WAV 44.1 kHz) para o MESMO formato do dataset do ESP32:
mono, 16 kHz, PCM s16, 5 s = 80 000 amostras = 625 blocos de 128 amostras,
um CSV por gravação com as colunas:
    recording_id,class_id,session,sample_rate_hz,start_sample,pcm_s16

Também faz o caminho inverso (CSV do ESP32 -> WAV), útil para ouvir as
gravações ou para usar um pipeline baseado em WAV.

Uso:
    pip install numpy scipy soundfile

    # ESC-50 -> CSV (só as classes mapeadas em MAPA_CLASSES)
    python audio_data_converter.py esc50 --esc50 ESC-50-master --out dataset_esc50

    # incluir as restantes classes do ESC-50 como "background" (classe 0)
    python audio_data_converter.py esc50 --esc50 ESC-50-master --out dataset_esc50 --resto-como-background 4

    # CSV do ESP32 -> WAV
    python audio_data_converter.py csv2wav --csv claps_001.csv --out claps_001.wav
"""
import argparse
import csv
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR_ALVO = 16_000
N_AMOSTRAS = 80_000          # 5 s @ 16 kHz
BLOCO = 128                  # 625 blocos

# As tuas classes: 0 background, 1 claps, 2 whistle, 3 table_taps
NOMES = {0: "background", 1: "claps", 2: "whistle", 3: "table_taps"}

# categoria do ESC-50 -> class_id do teu modelo.
# (O ESC-50 não tem "whistle"; "door_wood_knock" é só uma aproximação de table_taps.)
MAPA_CLASSES = {
    "clapping": 1,
    "door_wood_knock": 3,
}


def carregar_16k_int16(caminho_wav: Path) -> np.ndarray:
    """Lê um WAV qualquer e devolve 80 000 amostras int16 a 16 kHz, mono."""
    x, sr = sf.read(caminho_wav, dtype="float32", always_2d=True)
    x = x.mean(axis=1)                                   # -> mono
    if sr != SR_ALVO:                                    # 44100 -> 16000 (filtro anti-aliasing incluído)
        g = gcd(SR_ALVO, sr)
        x = resample_poly(x, SR_ALVO // g, sr // g)
    x = x[:N_AMOSTRAS]
    if len(x) < N_AMOSTRAS:                              # completa com zeros até 5 s
        x = np.pad(x, (0, N_AMOSTRAS - len(x)))
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def escrever_csv(caminho: Path, rec_id: str, class_id: int, session: str, pcm: np.ndarray):
    assert pcm.dtype == np.int16 and len(pcm) == N_AMOSTRAS
    # escrito à mão para ficar igual ao do ESP32 (pcm_s16 entre aspas)
    with open(caminho, "w", newline="") as f:
        f.write("recording_id,class_id,session,sample_rate_hz,start_sample,pcm_s16\n")
        for start in range(0, N_AMOSTRAS, BLOCO):
            bloco = " ".join(map(str, pcm[start:start + BLOCO].tolist()))
            f.write(f'{rec_id},{class_id},{session},{SR_ALVO},{start},"{bloco}"\n')


def ler_csv(caminho: Path):
    """Lê um CSV do teu formato -> (pcm int16, class_id, recording_id, session)."""
    with open(caminho, newline="") as f:
        linhas = sorted(csv.DictReader(f), key=lambda r: int(r["start_sample"]))
    pcm = np.concatenate([np.array(r["pcm_s16"].split(), dtype=np.int16) for r in linhas])
    r0 = linhas[0]
    return pcm, int(r0["class_id"]), r0["recording_id"], r0["session"]


def cmd_esc50(args):
    raiz, out = Path(args.esc50), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(raiz / "meta" / "esc50.csv", newline="")))

    rng = np.random.default_rng(0)
    resto = {}  # categoria -> lista de linhas (para o modo "resto como background")
    escolhidos = []
    for m in meta:
        if m["category"] in MAPA_CLASSES:
            escolhidos.append((m, MAPA_CLASSES[m["category"]]))
        else:
            resto.setdefault(m["category"], []).append(m)

    if args.resto_como_background > 0:
        for cat, linhas in resto.items():
            idx = rng.choice(len(linhas), size=min(args.resto_como_background, len(linhas)), replace=False)
            escolhidos += [(linhas[i], 0) for i in idx]

    contagem = {}
    for m, class_id in escolhidos:
        pcm = carregar_16k_int16(raiz / "audio" / m["filename"])
        stem = Path(m["filename"]).stem
        # session guarda a origem + fold: permite separar treino/teste sem fugas
        escrever_csv(out / f"esc50_{NOMES[class_id]}_{stem}.csv",
                     rec_id=f"esc50_{stem}", class_id=class_id,
                     session=f"esc50_fold{m['fold']}", pcm=pcm)
        contagem[NOMES[class_id]] = contagem.get(NOMES[class_id], 0) + 1
    print("Escritos:", contagem, "->", out)


def cmd_csv2wav(args):
    pcm, class_id, rec_id, _ = ler_csv(Path(args.csv))
    sf.write(args.out, pcm, SR_ALVO, subtype="PCM_16")
    print(f"{rec_id} (classe {class_id}) -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("esc50"); a.set_defaults(fn=cmd_esc50)
    a.add_argument("--esc50", required=True, help="pasta do repositório ESC-50 (com audio/ e meta/)")
    a.add_argument("--out", required=True)
    a.add_argument("--resto-como-background", type=int, default=0,
                   help="N clips por cada outra categoria do ESC-50 a rotular como background (0 = nenhum)")
    b = sub.add_parser("csv2wav"); b.set_defaults(fn=cmd_csv2wav)
    b.add_argument("--csv", required=True); b.add_argument("--out", required=True)
    args = p.parse_args()
    args.fn(args)
