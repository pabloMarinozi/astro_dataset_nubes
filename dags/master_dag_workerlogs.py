"""
DAG maestro (serie + adaptación de rutas)
- Lanza el worker `crear_nube_por_video` de a uno (espera a que termine).
- Usa /mnt/shared_vol dentro de Astro y traduce a /shared para los contenedores del orquestador.
- Filtra videos *ya procesados* leyendo los **logs del worker** en `/mnt/shared_vol/experiment_logs`.
"""

from airflow import DAG
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.decorators import task
from airflow.operators.python import get_current_context

from datetime import datetime
import pandas as pd
import os, re, json

# ========= RUTAS y adaptación Astro ↔ orquestador =========
ASTRO_SHARED = os.environ.get("ASTRO_SHARED", "/mnt/shared_vol")
ORQ_SHARED   = os.environ.get("ORQ_SHARED", "/shared")

def to_orq(path: str) -> str:
    if path and path.startswith(ASTRO_SHARED):
        return path.replace(ASTRO_SHARED, ORQ_SHARED, 1)
    return path

def to_astro(path: str) -> str:
    if path and path.startswith(ORQ_SHARED):
        return path.replace(ORQ_SHARED, ASTRO_SHARED, 1)
    return path

SHARED_ROOT = ASTRO_SHARED  # el maestro siempre trabaja bajo /mnt dentro de Astro
INDEX_CSV   = os.environ.get("INDEX_CSV", "/mnt/datasetUvas3D/index_videos.csv")
WORKER_LOGS_DIR = os.path.join(SHARED_ROOT, "experiment_logs")  # logs .json que escribe el worker

WORKER_DAG_ID = "crear_nube_por_video"

default_args = {
    "owner": "airflow",
    "start_date": datetime(2025, 10, 1),
    "retries": 0,
}

# ========= Utilidades =========

def _split_video_name(fullname: str):
    """'001_VID_20230322_173221.mp4' -> (racimo:int, video_id:str)"""
    stem, _ = os.path.splitext(fullname)
    racimo_str, video_id = stem.split("_", 1)
    return int(racimo_str), video_id

def _get_forma_from_index(video_id: str, racimo: int):
    """Lee 'forma' desde INDEX_CSV (match por video+racimo)."""
    df = pd.read_csv(INDEX_CSV)
    row = df[(df["video"] == video_id) & (df["racimo"].astype(int) == int(racimo))].iloc[0]
    return str(row["forma"])

def _candidate_dirs(experiment_tag: str, video_fullname: str):
    """
    Devuelve posibles carpetas del video en ASTRO (/mnt/...):
      1) /mnt/shared_vol/{exp}/{001_VID_...}
      2) /mnt/shared_vol/{exp}/{forma}/{racimo}/{VID_...}
    """
    racimo, video_id = _split_video_name(video_fullname)
    forma = None
    try:
        forma = _get_forma_from_index(video_id, racimo)
    except Exception:
        pass

    astro_simple = os.path.join(SHARED_ROOT, experiment_tag, os.path.splitext(video_fullname)[0])
    astro_public = os.path.join(SHARED_ROOT, experiment_tag, str(forma) if forma else "", f"{racimo:03d}", video_id)

    out = []
    for p in (astro_simple, astro_public):
        if p not in out:
            out.append(p)
    return out


def _has_any_ply(base_dir: str) -> bool:
    for root, dirs, files in os.walk(base_dir):
        if any(f.lower().endswith(".ply") for f in files):
            return True
    return False

# ========= Tareas base =========

def leer_index(**context):
    df = pd.read_csv(INDEX_CSV)
    videos = df.apply(lambda r: f"{int(r['racimo']):03d}_{r['video']}", axis=1).tolist()
    print(f"Videos en índice: {len(videos)}")
    return videos


def filtrar_videos(**context):
    ti = context["ti"]
    videos = ti.xcom_pull(task_ids="leer_index")

    p = context["params"]
    subset = p.get("videos_subset", [])
    experiment_tag = p.get("experiment_tag", "exp_default")
    max_videos = p.get("max_videos_por_corrida", None)

    if subset:
        videos = [v for v in videos if v in subset]
        print(f"Subset manual: {len(videos)} videos.")

    # === NUEVO: excluir por logs del worker ===
    procesados = set()
    logs_dir = WORKER_LOGS_DIR
    if os.path.isdir(logs_dir):
        for name in os.listdir(logs_dir):
            if not name.endswith(".json"):
                continue
            full = os.path.join(logs_dir, name)
            try:
                with open(full, "r") as f:
                    d = json.load(f)
                d_tag = d.get("experiment_tag")
                d_vid = d.get("video_name")
                if (d_tag == experiment_tag) or name.startswith(f"{experiment_tag}_"):
                    if d_vid:
                        procesados.add(d_vid)
                    else:
                        # fallback: inferir del nombre del archivo {tag}_{video}.json
                        base = os.path.splitext(name)[0]
                        if base.startswith(experiment_tag + "_"):
                            maybe = base[len(experiment_tag) + 1:]
                            procesados.add(maybe)
            except Exception as e:
                print(f"[WARN] No pude leer {full}: {e}")
    print(f"Marcados por logs del worker: {len(procesados)}")

    if procesados:
        videos = [v for v in videos if v not in procesados]
        print(f"Excluidos por worker logs: {len(procesados)}.")

    if max_videos and len(videos) > max_videos:
        videos = videos[:max_videos]
        print(f"Límite aplicado: {max_videos}")

    print(f"Pendientes esta corrida: {len(videos)}")
    return videos

@task
def build_payloads(videos: list) -> list[dict]:
    """Arma la lista de conf para el worker (uno por video)."""
    ctx = get_current_context()
    p = ctx["params"]
    return [
        {
            "video_name": v,
            "experiment_tag": p["experiment_tag"],
            "baya_threshold": p["baya_threshold"],
            "qr_threshold": p["qr_threshold"],
            "umbral_triangulacion": p["umbral_triangulacion"],
            "cantidad_nubes": p["cantidad_nubes"],
        }
        for v in videos
    ]

# ========= Definición del DAG =========

with DAG(
    dag_id="maestro_experimento_nubes",
    default_args=default_args,
    schedule=None,
    catchup=False,
    params={
        "experiment_tag": "thresh105_qr120_umbral008",
        "baya_threshold": 105.0,
        "qr_threshold": 120.0,
        "umbral_triangulacion": 0.08,
        "cantidad_nubes": 20,
        "videos_subset": [],
        "max_videos_por_corrida": 20
    },
    description="Maestro en serie con adaptación Astro↔orquestador.",
) as dag:

    leer_index_task = PythonOperator(
        task_id="leer_index",
        python_callable=leer_index,
    )

    filtrar_videos_task = PythonOperator(
        task_id="filtrar_videos",
        python_callable=filtrar_videos,
    )

    # Construimos listas para el mapeo dinámico
    payloads = build_payloads(filtrar_videos_task.output)

    # 1) TRIGGER mapeado: espera a que termine el DAG hijo (serie)
    run_worker = TriggerDagRunOperator.partial(
        task_id="run_worker",
        trigger_dag_id=WORKER_DAG_ID,
        wait_for_completion=True,   # clave: el trigger no termina hasta que finaliza el hijo
        poke_interval=60,
        reset_dag_run=False,
        max_active_tis_per_dag=1,  # fuerza ejecución en serie
    ).expand(conf=payloads)

    leer_index_task >> filtrar_videos_task >> run_worker
