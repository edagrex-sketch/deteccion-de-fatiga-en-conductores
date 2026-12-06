"""
01_preparar_dataset.py
Descarga (si no esta en cache local) y prepara el conjunto de datos oficial
completo MRL Eye Dataset (Media Research Lab, VSB-TUO: 84,898 imagenes reales
de ojos humanos de 37 sujetos distintos con y sin lentes, distintas condiciones
de iluminacion y reflexion).

Realiza una particion estratificada ESTRICTAMENTE DISJUNTA POR SUJETO
(~70% entrenamiento, ~15% validacion, ~15% pruebas ineditas) y guarda las
imagenes organizadas en:

    ../../dataset_imagenes/
        train/
            ojos_cerrados/
            ojos_abiertos/
        validation/
            ojos_cerrados/
            ojos_abiertos/
        test/
            ojos_cerrados/
            ojos_abiertos/
"""

import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MRL_OFFICIAL_URL = "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
SEED = 42


def obtener_zip_mrl(cache_paths: list[Path]) -> Path:
    """Devuelve la ruta del zip oficial del MRL Eye Dataset, descargandolo si falta."""
    for p in cache_paths:
        if p.exists() and p.stat().st_size > 200 * 1024 * 1024:
            print(f"[OK] Usando MRL Eye Dataset local: {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
            return p

    target = cache_paths[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Descargando MRL Eye Dataset completo (326 MB) desde {MRL_OFFICIAL_URL}...")
    urllib.request.urlretrieve(MRL_OFFICIAL_URL, str(target))
    print(f"[OK] Descarga completada: {target}")
    return target


def parsear_nombre_mrl(filename: str) -> dict | None:
    """
    Esquema oficial MRL Eye Dataset:
      sXXXX_YYYYY_gender_glasses_eyestate_reflections_lighting_sensor.png
      - parts[0]: subject_id (s0001..s0037)
      - parts[2]: gender (0=hombre, 1=mujer)
      - parts[3]: glasses (0=sin lentes, 1=con lentes)
      - parts[4]: eye_state (0=ojos_cerrados, 1=ojos_abiertos)
      - parts[5]: reflections (0=ninguna, 1=baja, 2=alta)
      - parts[6]: lighting (0=mala, 1=buena)
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 7 or not parts[0].startswith("s"):
        return None
    eye_code = parts[4]
    if eye_code not in ("0", "1"):
        return None
    return {
        "subject_id": parts[0],
        "gender": int(parts[2]),
        "glasses": int(parts[3]),
        "clase": "ojos_cerrados" if eye_code == "0" else "ojos_abiertos",
        "reflections": int(parts[5]),
        "lighting": int(parts[6]),
    }


def particionar_por_sujeto(registros: list[dict], seed: int = SEED) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """
    Asigna los 37 sujetos de forma estrictamente disjunta en:
      ~70% entrenamiento, ~15% validacion y ~15% pruebas ineditas,
    optimizando el balance entre ojos_cerrados y ojos_abiertos en cada split.
    """
    por_sujeto: dict[str, list[dict]] = defaultdict(list)
    for reg in registros:
        por_sujeto[reg["subject_id"]].append(reg)

    sujetos = sorted(por_sujeto.keys())
    stats_sujeto = {}
    for s in sujetos:
        c = Counter(it["clase"] for it in por_sujeto[s])
        stats_sujeto[s] = (c["ojos_cerrados"], c["ojos_abiertos"])

    rng = np.random.default_rng(seed)
    total = len(registros)
    objetivos_tot = {"train": total * 0.70, "validation": total * 0.15, "test": total * 0.15}
    nombres_split = ("train", "validation", "test")

    mejor_costo = float("inf")
    mejor_asig = None

    for _ in range(60000):
        asig = rng.choice(nombres_split, size=len(sujetos), p=[0.66, 0.17, 0.17])
        tot = {"train": 0, "validation": 0, "test": 0}
        cerr = {"train": 0, "validation": 0, "test": 0}
        nsub = {"train": 0, "validation": 0, "test": 0}

        for s, sp in zip(sujetos, asig):
            nc, na = stats_sujeto[s]
            tot[sp] += nc + na
            cerr[sp] += nc
            nsub[sp] += 1

        if nsub["train"] < 20 or nsub["validation"] < 5 or nsub["test"] < 5:
            continue
        if tot["validation"] < 10000 or tot["test"] < 10000:
            continue

        costo = 0.0
        for sp in nombres_split:
            costo += abs(tot[sp] - objetivos_tot[sp]) / objetivos_tot[sp] * 3.0
            ratio_c = cerr[sp] / max(tot[sp], 1)
            costo += abs(ratio_c - 0.494) * 8.0

        if costo < mejor_costo:
            mejor_costo = costo
            mejor_asig = dict(zip(sujetos, asig))

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    sujetos_por_split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for s, sp in mejor_asig.items():
        splits[sp].extend(por_sujeto[s])
        sujetos_por_split[sp].append(s)

    return splits, sujetos_por_split


def extraer_y_guardar_dataset(zip_path: Path, output_dir: Path, results_dir: Path) -> dict:
    """Lee el zip oficial MRL Eye y extrae las 84,898 imagenes en train/validation/test."""
    print(f"[INFO] Analizando contenido de {zip_path.name}...")
    registros = []
    stats_meta = {
        "con_lentes": 0,
        "sin_lentes": 0,
        "iluminacion_buena": 0,
        "iluminacion_baja": 0,
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if not member.lower().endswith(".png"):
                continue
            fname = os.path.basename(member)
            meta = parsear_nombre_mrl(fname)
            if meta is None:
                continue
            meta["member"] = member
            meta["filename"] = fname
            registros.append(meta)
            if meta["glasses"] == 1:
                stats_meta["con_lentes"] += 1
            else:
                stats_meta["sin_lentes"] += 1
            if meta["lighting"] == 1:
                stats_meta["iluminacion_buena"] += 1
            else:
                stats_meta["iluminacion_baja"] += 1

        print(f"[INFO] Total de imagenes reales encontradas en MRL Eye Dataset: {len(registros):,}")
        splits, sujetos_por_split = particionar_por_sujeto(registros, seed=SEED)

        # Verificar disyuncion estricta de sujetos
        s_tr = set(sujetos_por_split["train"])
        s_va = set(sujetos_por_split["validation"])
        s_te = set(sujetos_por_split["test"])
        assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), "Fuga de sujetos detectada!"

        # Limpiar carpetas anteriores
        if output_dir.exists():
            print(f"[INFO] Limpiando carpeta previa {output_dir}...")
            shutil.rmtree(output_dir)

        for split_name in ("train", "validation", "test"):
            for cls_name in ("ojos_cerrados", "ojos_abiertos"):
                (output_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

        resumen = {
            "dataset_source": "MRL Eye Dataset Completo Oficial (Media Research Lab, VSB-TUO — mrlEyes_2018_01)",
            "url_fuente": MRL_OFFICIAL_URL,
            "total_imagenes": len(registros),
            "total_sujetos": len(s_tr) + len(s_va) + len(s_te),
            "clases": ["ojos_cerrados", "ojos_abiertos"],
            "atributos_reales": stats_meta,
            "sujetos_disjuntos_verificado": True,
            "splits": {},
        }

        print("[INFO] Extrayendo imagenes PNG a disco (sin recodificacion)...")
        for split_name, items in splits.items():
            counts = Counter()
            for it in items:
                dest = output_dir / split_name / it["clase"] / it["filename"]
                with zf.open(it["member"], "r") as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                counts[it["clase"]] += 1

            resumen["splits"][split_name] = {
                "total": len(items),
                "porcentaje": round(len(items) / len(registros) * 100.0, 2),
                "ojos_cerrados": counts["ojos_cerrados"],
                "ojos_abiertos": counts["ojos_abiertos"],
                "num_sujetos": len(sujetos_por_split[split_name]),
                "sujetos": sorted(sujetos_por_split[split_name]),
            }
            print(
                f"  Split {split_name:10s}: {len(items):6,d} imgs ({len(items)/len(registros)*100:5.2f}%) "
                f"| cerrados={counts['ojos_cerrados']:6,d} | abiertos={counts['ojos_abiertos']:6,d} "
                f"| sujetos={len(sujetos_por_split[split_name])}"
            )

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    with open(results_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"[OK] Dataset completo guardado en: {output_dir.resolve()}")
    return resumen


def main():
    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir.parent.parent / "dataset_imagenes"
    results_dir = base_dir / "resultados"
    cache_candidates = [
        Path(r"C:\Users\eduar\.gemini\antigravity\brain\6ae0adc9-fde2-4e8e-8d99-2d0e3ce71252\scratch\mrlEyes_2018_01.zip"),
        base_dir.parent.parent / "mrlEyes_2018_01.zip",
    ]
    zip_path = obtener_zip_mrl(cache_candidates)
    extraer_y_guardar_dataset(zip_path, dataset_dir, results_dir)


if __name__ == "__main__":
    main()
