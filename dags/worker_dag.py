from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import pandas as pd
import os, shutil, requests, json

# === CONFIGURACIÓN GLOBAL ===
INDEX_CSV = "/mnt/datasetUvas3D/index_videos.csv"
CAPTURES_DIR = "/mnt/datasetUvas3D/repo_dataset/captures"
TRACKS_DIR = "/mnt/datasetUvas3D/repo_dataset/tracks"
QRS_DIR = "/mnt/datasetUvas3D/repo_dataset/qrs"
NUBES_DIR = "/mnt/datasetUvas3D/repo_dataset/qrs"
SHARED_DIR = "/mnt/shared_vol"

CALIB_MAP = {
    "javo": "MotorolaG200_Javo_Vertical.yaml",
    "pablo": "SamsungS20FE_Pablo_Vertical.yaml"
}

QR_SERVICE_URL = "http://host.docker.internal:8002/qr_detector_task"
NUBES_SERVICE_URL = "http://host.docker.internal:8004/nubes_task"


# === FUNCIONES AUXILIARES ===

def prepare_shared(video_name, experiment_tag, **context):
    """Prepara la carpeta /shared/{experimento}/{video_long}/ con los archivos necesarios."""

    df = pd.read_csv(INDEX_CSV)
    racimo_str, video_id = video_name.split("_", 1)
    racimo = int(racimo_str)  # pasa de "001" → 1
    row = df[(df["video"] == video_id) & (df["racimo"] == racimo)].iloc[0]

    forma = str(row["forma"])
    racimo = str(row["racimo"]).zfill(3)  # para mantener formato 001, 002...
    capturador = str(row["capturador"]).lower()
    calib_file = CALIB_MAP.get(capturador, "default.yaml")

    video_base = os.path.splitext(video_name)[0]
    src_video = os.path.join(CAPTURES_DIR, forma, video_name)
    src_tracker = os.path.join(TRACKS_DIR, forma, f"{video_base}detections.csv")

    dest_dir = os.path.join(SHARED_DIR, experiment_tag, video_base)
    os.makedirs(dest_dir, exist_ok=True)

    shutil.copy(src_video, os.path.join(dest_dir, video_name))
    shutil.copy(src_tracker, os.path.join(dest_dir, "tracker_detections.csv"))

    print(f"✅ Preparado: {dest_dir}")
    context["ti"].xcom_push(key="input_folder", value=dest_dir)
    context["ti"].xcom_push(key="video_base", value=video_base)
    context["ti"].xcom_push(key="calib_file", value=calib_file)

def adaptar_path_airflow_a_orquestador(path):
    return path.replace("/mnt/shared_vol", "/shared")

def call_qr(**context):
    """Envía la petición al microservicio de detección de QR."""
    ti = context["ti"]

    # Leemos desde la tarea anterior explícitamente
    input_folder = ti.xcom_pull(task_ids="prepare_shared", key="input_folder")
    video_base = ti.xcom_pull(task_ids="prepare_shared", key="video_base")

    if not input_folder or not video_base:
        raise ValueError("No se pudieron recuperar los XComs de prepare_shared")

    payload = {
        "input_folder": adaptar_path_airflow_a_orquestador(input_folder),
        "output_folder": adaptar_path_airflow_a_orquestador(input_folder),
        "video_name": video_base,
        "num_processes": 4,
        "generar_video": True,
        "factor_lentitud": 0.5
    }

    print("📦 Payload preparado:", payload)
    r = requests.post("http://host.docker.internal:8002/qr_detector_task", json=payload)
    print("🔁 Respuesta:", r.status_code, r.text)
    r.raise_for_status()

    return r.json()



def call_nubes(**context):
    """Pre-chequea qr_detections.csv y sólo llama al microservicio si hay QRs suficientes."""
    import pandas as pd
    ti = context["ti"]

    input_folder = ti.xcom_pull(task_ids="prepare_shared", key="input_folder")
    video_base   = ti.xcom_pull(task_ids="prepare_shared", key="video_base")
    calib_file   = ti.xcom_pull(task_ids="prepare_shared", key="calib_file")

    conf = context["dag_run"].conf
    baya_thresh      = conf.get("baya_threshold", 105.0)
    qr_thresh        = int(conf.get("qr_threshold", 120))
    umbral_triang    = conf.get("umbral_triangulacion", 0.08)
    cantidad_nubes   = int(conf.get("cantidad_nubes", 1))

    # Rutas en ASTRO (lo que dejó prepare_shared). Luego adaptamos a /shared para el servicio.
    qr_csv_path      = os.path.join(input_folder, "qr_detections.csv")
    tracker_csv_path = os.path.join(input_folder, "tracker_detections.csv")

    # --- Robustez: si falta cualquiera de los CSV, saltamos ---
    if not os.path.isfile(qr_csv_path):
        ti.xcom_push(key="skip_nubes", value=True)
        ti.xcom_push(key="precheck_reason", value=f"qr_detections.csv inexistente en {qr_csv_path}")
        return {"skipped": True, "reason": "sin_qr_csv"}

    if not os.path.isfile(tracker_csv_path):
        ti.xcom_push(key="skip_nubes", value=True)
        ti.xcom_push(key="precheck_reason", value=f"tracker_detections.csv inexistente en {tracker_csv_path}")
        return {"skipped": True, "reason": "sin_tracker_csv"}

    # --- Cargamos y calculamos frames totales y frames por QR ---
    try:
        df_qr = pd.read_csv(qr_csv_path)
        # Nos quedamos con pares únicos (QR, frame)
        df_qr_uniq = df_qr.drop_duplicates(subset=["data", "image_name"])
        qr_max_frames = 0 if df_qr_uniq.empty else df_qr_uniq.groupby("data")["image_name"].nunique().max()
    except Exception as e:
        ti.xcom_push(key="skip_nubes", value=True)
        ti.xcom_push(key="precheck_reason", value=f"Error leyendo qr_detections.csv: {e}")
        return {"skipped": True, "reason": "qr_csv_read_error"}

    try:
        df_tr = pd.read_csv(tracker_csv_path)
        total_frames = int(df_tr["image_name"].nunique())
    except Exception as e:
        ti.xcom_push(key="skip_nubes", value=True)
        ti.xcom_push(key="precheck_reason", value=f"Error leyendo tracker_detections.csv: {e}")
        return {"skipped": True, "reason": "tracker_csv_read_error"}

    qr_required = max(total_frames - qr_thresh, 1)

    # Dejamos trazas en XCom para que log_run_config las registre
    ti.xcom_push(key="qr_max_frames",     value=int(qr_max_frames))
    ti.xcom_push(key="total_frames",      value=int(total_frames))
    ti.xcom_push(key="qr_required_frames",value=int(qr_required))

    if qr_max_frames < qr_required:
        # No alcanza: saltamos Nubes
        msg = (f"Insuficiente: mejor QR en {qr_max_frames} frames; "
               f"requiere ≥ {qr_required} (total={total_frames}, umbral={qr_thresh}).")
        print("⏭️  Saltando Nubes →", msg)
        ti.xcom_push(key="skip_nubes", value=True)
        ti.xcom_push(key="precheck_reason", value=msg)
        return {"skipped": True, "reason": "qr_insuficiente", "detail": msg}

    # OK: llamamos al servicio de Nubes (adaptando /mnt → /shared)
    payload = {
        "input_folder":  adaptar_path_airflow_a_orquestador(input_folder),
        "output_folder": adaptar_path_airflow_a_orquestador(input_folder),
        "video_name":    video_base,
        "baya_threshold": baya_thresh,
        "qr_threshold":   qr_thresh,
        "cantidad_nubes": cantidad_nubes,
        "calib_file":     calib_file,
        "qr_dist": 2.1,
        "dists_list": [10, 50, 15],
        "num_points": 500,
        "umbral_triangulacion": umbral_triang,
        "max_workers_triangulacion": 4,
    }

    r = requests.post(NUBES_SERVICE_URL, json=payload)
    r.raise_for_status()
    print("✅ Nubes completado:", r.text)
    ti.xcom_push(key="skip_nubes", value=False)
    return r.json()



def log_run_config(**context):
    """Guarda la configuración + resultado del prechequeo en JSON para el maestro."""
    ti   = context["ti"]
    conf = dict(context["dag_run"].conf)  # copia

    # Identidad básica
    conf["video_name"]    = conf.get("video_name")
    conf["run_id"]        = context["run_id"]
    conf["execution_date"]= str(context["logical_date"])

    # Datos del prechequeo/ejecución
    skip_nubes    = ti.xcom_pull(task_ids="call_nubes", key="skip_nubes")
    precheck_reason = ti.xcom_pull(task_ids="call_nubes", key="precheck_reason")
    qr_max_frames = ti.xcom_pull(task_ids="call_nubes", key="qr_max_frames")
    total_frames  = ti.xcom_pull(task_ids="call_nubes", key="total_frames")
    qr_required   = ti.xcom_pull(task_ids="call_nubes", key="qr_required_frames")

    if skip_nubes is True:
        conf["status"] = "failed_precheck"
    elif skip_nubes is False:
        conf["status"] = "ok"
    else:
        conf["status"] = "unknown"

    if precheck_reason:
        conf["precheck_reason"] = precheck_reason
    if qr_max_frames is not None:
        conf["qr_max_frames"] = int(qr_max_frames)
    if total_frames is not None:
        conf["total_frames"] = int(total_frames)
    if qr_required is not None:
        conf["qr_required_frames"] = int(qr_required)

    path = os.path.join(SHARED_DIR, "experiment_logs")
    os.makedirs(path, exist_ok=True)
    filename = f"{conf.get('experiment_tag','exp')}_{conf.get('video_name','unknown')}.json"
    filepath = os.path.join(path, filename)
    with open(filepath, "w") as f:
        json.dump(conf, f, indent=2)
    print(f"🗒️ Configuración guardada en {filepath} (status={conf['status']})")



# === DEFINICIÓN DEL DAG ===

default_args = {"owner": "pablo", "retries": 0}

with DAG(
    dag_id="crear_nube_por_video",
    start_date=datetime(2025, 10, 1),
    schedule=None,
    catchup=False,
    default_args=default_args,
    params={
        "video_name": "001_VID_20230322_173221.mp4",
        "experiment_tag": "thresh105_qr120_umbral008",
        "baya_threshold": 105.0,
        "qr_threshold": 120.0,
        "umbral_triangulacion": 0.08,
        "cantidad_nubes": 1
    }
) as dag:

    t1 = PythonOperator(
        task_id="prepare_shared",
        python_callable=prepare_shared,
        op_kwargs={
            "video_name": "{{ params.video_name }}",
            "experiment_tag": "{{ params.experiment_tag }}"
        }
    )

    t2 = PythonOperator(
        task_id="call_qr",
        python_callable=call_qr
    )

    t3 = PythonOperator(
        task_id="call_nubes",
        python_callable=call_nubes
    )

    t4 = PythonOperator(
        task_id="log_run_config",
        python_callable=log_run_config
    )

    t1 >> t2 >> t3 >> t4
