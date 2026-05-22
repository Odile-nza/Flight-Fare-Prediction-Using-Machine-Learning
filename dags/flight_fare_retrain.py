# ============================================================
# flight_fare_retrain.py
# Scheduled ML retraining DAG — connects to existing pipeline
# Place in: dags/flight_fare_retrain.py
# ============================================================

import logging
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.external_task import ExternalTaskSensor

log = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner"           : "data-engineering",
    "depends_on_past" : False,
    "email_on_failure": False,
    "retries"         : 1,
    "retry_delay"     : timedelta(minutes=5),
}

def retrain_model(postgres_conn_id: str, schema: str, **context):
    """
    Pull latest data from PostgreSQL and retrain the
    Gradient Boosting model. Saves updated model files.
    """
    import numpy as np
    import pandas as pd
    import joblib
    from airflow.hooks.base import BaseHook
    import psycopg2
    from sklearn.ensemble        import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics         import r2_score, mean_absolute_error

    log.info("Starting model retraining...")

    # ── Pull data from PostgreSQL ─────────────────────────────
    c    = BaseHook.get_connection(postgres_conn_id)
    conn = psycopg2.connect(
        host=c.host, port=c.port or 5432,
        user=c.login, password=c.password,
        dbname=c.schema,
    )
    # query = f"""
    #     SELECT airline, source, destination, flight_class,
    #            stops, duration, base_fare, tax_and_surcharge,
    #            total_fare, season
    #     FROM {schema}.flights
    #     WHERE total_fare IS NOT NULL
    # """
    
    query = """
            SELECT airline, source, destination, flight_class,
                stops, duration, base_fare, tax_and_surcharge,
                total_fare, season
            FROM public.flight_staging
            WHERE total_fare IS NOT NULL
        """


    df = pd.read_sql(query, conn)
    conn.close()
    log.info("Loaded %d rows from PostgreSQL", len(df))

    # ── Feature engineering ───────────────────────────────────
    long_haul = ['JFK','KUL','LHR','YYZ','DXB','SIN','BKK','JED','DOH','IST']
    regional  = ['CCU','DEL']

    df['Dest_Tier'] = df['destination'].apply(
        lambda x: 'LongHaul' if x in long_haul
        else ('Regional' if x in regional else 'Domestic')
    )
    df['Duration_hrs']   = pd.to_numeric(df['duration'], errors='coerce').fillna(3.0)
    df['Duration_Tier']  = pd.cut(df['Duration_hrs'],
                                   bins=[0,1,3,16],
                                   labels=['Short','Medium','Long'])
    df['Is_WideBody']    = 0  # not in staging schema — default 0
    df['Is_Premium']     = df['flight_class'].isin(['Business','First Class']).astype(int)
    df['Is_PeakSeason']  = df['season'].isin(['Eid_ul_Fitr','Eid_ul_Adha']).astype(int)
    df['Premium_LongHaul'] = df['Is_Premium'] * (df['Dest_Tier'] == 'LongHaul').astype(int)
    df['Route']          = df['source'] + '_' + df['destination']
    df['Days_Before']    = 30  # not in staging schema — use median

    TARGET   = 'total_fare'
    cat_cols = ['airline','source','destination','flight_class',
                'stops','season','Route','Dest_Tier','Duration_Tier']

    df_enc   = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    bool_cols= df_enc.select_dtypes(include='bool').columns.tolist()
    df_enc[bool_cols] = df_enc[bool_cols].astype(int)

    # Drop non-feature columns
    drop_cols = ['duration','Duration_hrs']
    df_enc.drop(columns=[c for c in drop_cols if c in df_enc.columns],
                inplace=True)

    feature_cols = [c for c in df_enc.columns if c != TARGET]
    X = df_enc[feature_cols]
    y = df_enc[TARGET]

    # ── Train / test split ────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Train model ───────────────────────────────────────────
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=3, min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────
    preds = model.predict(X_test)
    r2    = r2_score(y_test, preds)
    mae   = mean_absolute_error(y_test, preds)
    log.info("Retrained model — R²=%.4f  MAE=%.2f BDT", r2, mae)

    # ── Save updated model ────────────────────────────────────
    model_path   = Path("/opt/airflow/data/gb_model.pkl")
    feature_path = Path("/opt/airflow/data/feature_cols.pkl")
    joblib.dump(model,        model_path)
    joblib.dump(feature_cols, feature_path)
    log.info("✓ Model saved → %s", model_path)
    log.info("✓ Features saved → %s", feature_path)

    # ── Push metrics to XCom ──────────────────────────────────
    context["ti"].xcom_push(key="r2",  value=round(r2, 4))
    context["ti"].xcom_push(key="mae", value=round(mae, 2))
    return {"r2": round(r2, 4), "mae": round(mae, 2)}


def log_retraining_result(**context):
    """Log retraining metrics to Airflow logs."""
    ti  = context["ti"]
    r2  = ti.xcom_pull(task_ids="retrain_model", key="r2")
    mae = ti.xcom_pull(task_ids="retrain_model", key="mae")
    log.info("=" * 50)
    log.info("  ML RETRAINING COMPLETE")
    log.info("  R²  = %.4f", r2)
    log.info("  MAE = %.2f BDT", mae)
    log.info("=" * 50)


# ── DAG definition ────────────────────────────────────────────
with DAG(
    dag_id="flight_fare_ml_retrain",
    description="Retrain ML model after pipeline completes",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["flight", "ml", "retraining"],
) as dag:

    # Wait for the main pipeline to finish
    t_wait = ExternalTaskSensor(
        task_id        ="wait_for_pipeline",
        external_dag_id="flight_price_analysis_bangladesh",
        external_task_id="pipeline_report",
        timeout        =3600,
        poke_interval  =60,
        mode           ="poke",
    )

    # Retrain the model
    t_retrain = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
        op_kwargs={
            "postgres_conn_id": "postgres_analytics",
            "schema"          : "flight_analytics",
        },
    )

    # Log results
    t_log = PythonOperator(
        task_id="log_results",
        python_callable=log_retraining_result,
    )

    # Dependencies
    t_wait >> t_retrain >> t_log