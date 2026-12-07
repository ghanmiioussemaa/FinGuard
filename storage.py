import os
import json
import psycopg

def save_assessment(assessment):
    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    with psycopg.connect(url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS assessments (id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ DEFAULT now(), payload JSONB NOT NULL)")
            cur.execute("INSERT INTO assessments(payload) VALUES (%s::jsonb)", (json.dumps(assessment),))
    return True
