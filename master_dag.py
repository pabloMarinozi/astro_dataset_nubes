"""
DAG maestro (serie + cleanup por video + adaptación de rutas)
- Lanza el worker `crear_nube_por_video` de a uno (espera a que termine).
- Limpia la carpeta del video: mantiene *.ply, *.csv y SOLO la reconstrucción con menor media_error_ratio.
- Usa /mnt/shared_vol dentro de Astro y traduce a /shared para los contenedores del orquestador.
"""

from airflow import DAG
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.decorators import task
from airflow.operators.python import get_current_context

from datetime import datetime
import pandas as pd
import os, re, json, shutil, stat, time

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
LOG_PATH    = os.path.join(SHARED_ROOT, "experiment_logs", "maestro")  # donde escribe el maestro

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

def _pick_best_reconstruction(base_dir: str):
    """
    Lee logs.csv y devuelve (best_folder_name, motivo) usando mínima media_error_ratio.
    Tolera alias de columnas y nombres de carpeta.
    """
    logs_path = os.path.join(base_dir, "logs.csv")
    if not os.path.exists(logs_path):
        return None, "logs.csv no existe"

    try:
        df = pd.read_csv(logs_path)
        norm = {c.lower().strip(): c for c in df.columns}

        metric_key = None
        for cand in ["media_error_ratio", "mean_error_ratio", "avg_error_ratio", "error_ratio"]:
            if cand in norm:
                metric_key = norm[cand]
                break
        if metric_key is None:
            return None, f"sin columna de métrica en {list(df.columns)}"

        row = df.loc[df[metric_key].astype(float).idxmin()]

        for k in ["reconstruction", "reconstruction_name", "name", "folder"]:
            if k in norm:
                best = str(row[norm[k]])
                return best, f"min {metric_key}={row[metric_key]}"

        combos = [("d_min","d_mid","d_max"), ("dmin","d_med","dmax"),
                  ("dist_min","dist_med","dist_max"), ("d0","d1","d2")]
        for a,b,c in combos:
            if a in norm and b in norm and c in norm:
                best = f"{int(row[norm[a]])}_{int(row[norm[b]])}_{int(row[norm[c]])}"
                return best, f"min {metric_key}={row[metric_key]}"

        return None, "no pude inferir el nombre de carpeta"
    except Exception as e:
        return None, f"error leyendo logs.csv: {e}"

DEBUG_DIRS = {
    "frames", "qr_frames", "images_tmp", "debug", "tmp",
    "detections", "qr_plots", "plots", "videos_tmp"
}

def _force_rmtree(path: str, tries: int = 3) -> bool:
    """Borra un directorio aunque tenga permisos raros o esté lleno."""
    def _onerror(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            if os.path.isdir(p):
                os.rmdir(p)
            else:
                os.remove(p)
        except Exception as e:
            print(f"[LIMPIEZA] onerror {p}: {e}")

    for i in range(tries):
        try:
            shutil.rmtree(path, onerror=_onerror)
            return True
        except Exception as e:
            print(f"[LIMPIEZA] intento {i+1} rmtree({path}) falló: {e}")
            time.sleep(0.5)
    return False

def _cleanup_base_dir(base_dir: str):
    """
    Mantiene *.ply y *.csv; mantiene sólo la carpeta de reconstrucción 'best_folder'.
    Borra carpetas de debug y reconstrucciones no usadas (aunque no estén vacías).
    Luego hace una pasada final para eliminar carpetas vacías remanentes.
    """
    if not os.path.isdir(base_dir):
        return 0, 0, None, "base_dir no existe"

    best_folder, reason = _pick_best_reconstruction(base_dir)
    keep_exts = {".ply", ".csv"}
    removed_files = 0
    removed_dirs  = 0

    # 1) borrar archivos no permitidos del nivel actual
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)

        if os.path.isfile(path):
            ext = os.path.splitext(name)[1].lower()
            if ext not in keep_exts:
                try:
                    os.remove(path)
                    removed_files += 1
                except Exception as e:
                    print(f"[LIMPIEZA] error borrando archivo {name}: {e}")

    # 2) borrar carpetas de debug y reconstrucciones no usadas
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if not os.path.isdir(path):
            continue

        # carpetas de debug conocidas
        if name in DEBUG_DIRS:
            if _force_rmtree(path):
                removed_dirs += 1
            continue

        # carpetas con patrón de reconstrucción d_d_d
        if re.fullmatch(r"\d+_\d+_\d+", name):
            if best_folder and name != best_folder:
                if _force_rmtree(path):
                    removed_dirs += 1
            # si no pudimos determinar best_folder, por seguridad no borramos
            continue

    # 3) pasada final: eliminar directorios vacíos que hayan quedado
    for root, dirs, files in os.walk(base_dir, topdown=False):
        if not dirs and not files:
            try:
                os.rmdir(root)
                removed_dirs += 1
            except OSError:
                pass

    return removed_files, removed_dirs, best_folder, reason


def registrar_resultado(video_name, estado, experiment_tag):
    os.makedirs(LOG_PATH, exist_ok=True)
    log_file = os.path.join(LOG_PATH, f"{experiment_tag}_maestro_log.json")
    data = []
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            data = json.load(f)
    data.append({"video_name": video_name, "estado": estado, "timestamp": datetime.now().isoformat()})
    with open(log_file, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[MAESTRO] {video_name} → {estado}")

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

    os.makedirs(LOG_PATH, exist_ok=True)
    log_file = os.path.join(LOG_PATH, f"{experiment_tag}_maestro_log.json")
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            progreso = json.load(f)
        procesados = {e["video_name"] for e in progreso}
        videos = [v for v in videos if v not in procesados]
        print(f"Excluidos por log maestro: {len(procesados)}.")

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

@task
def build_cleanup_kwargs(videos: list) -> list[dict]:
    """Arma kwargs para cleanup mapeado (uno por video)."""
    ctx = get_current_context()
    exp = ctx["params"]["experiment_tag"]
    return [{"video_name": v, "experiment_tag": exp} for v in videos]

def cleanup_master_video(video_name: str, experiment_tag: str, **context):
    """
    Limpieza post-worker para 'video_name' (en ASTRO).
    Busca carpeta del video según dos layouts y ejecuta limpieza.
    Registra estado heurístico (success si queda al menos un .ply).
    """
    # localizar carpeta en ASTRO
    candidates = _candidate_dirs(experiment_tag, video_name)
    base_dir = next((p for p in candidates if os.path.isdir(p)), None)
    if not base_dir:
        # probar traducción por si el worker creó bajo /shared
        candidates_orq = [to_astro(to_orq(p)) for p in candidates]
        base_dir = next((p for p in candidates_orq if os.path.isdir(p)), None)

    if not base_dir:
        print(f"[LIMPIEZA] No se encontró carpeta para {video_name}. Probadas: {candidates}")
        registrar_resultado(video_name, "success_sin_carpeta", experiment_tag)
        return

    files_rm, dirs_rm, best, reason = _cleanup_base_dir(base_dir)
    print(f"[LIMPIEZA] {video_name}: -{files_rm} archivos, -{dirs_rm} carpetas. Mejor='{best}' ({reason})")

    estado = "success" if _has_any_ply(base_dir) else "failed"
    registrar_resultado(video_name, estado, experiment_tag)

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
    description="Maestro en serie con cleanup post-worker y adaptación Astro↔orquestador.",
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
    cleanup_kwargs = build_cleanup_kwargs(filtrar_videos_task.output)

    # 1) TRIGGER mapeado: espera a que termine el DAG hijo (serie)
    run_worker = TriggerDagRunOperator.partial(
        task_id="run_worker",
        trigger_dag_id=WORKER_DAG_ID,
        wait_for_completion=True,   # clave: el trigger no termina hasta que finaliza el hijo
        poke_interval=60,
        reset_dag_run=False,
        max_active_tis_per_dag=1,  # fuerza ejecución en serie
    ).expand(conf=payloads)

    # 2) CLEANUP mapeado: uno por video (que siempre corre, fallé o no el worker)
    cleanup = PythonOperator.partial(
        task_id="cleanup",
        python_callable=cleanup_master_video,
        trigger_rule="all_done",
    ).expand(op_kwargs=cleanup_kwargs)

    leer_index_task >> filtrar_videos_task >> run_worker >> cleanup
