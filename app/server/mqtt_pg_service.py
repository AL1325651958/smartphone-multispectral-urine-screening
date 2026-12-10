from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence, TextIO
from urllib.parse import unquote, urlparse


CHANNELS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "IR")
DEVICE_PARAMETER_KEYS = (
    "device_name",
    "device_info_service_uuid",
    "device_info_char_uuid",
    "readings_service_uuid",
    "readings_char_uuid",
    "config_service_uuid",
    "config_status_char_uuid",
    "config_write_char_uuid",
    "as7341_service_uuid",
    "as7341_status_char_uuid",
    "as7341_write_char_uuid",
    "wifi_ssid",
    "mqtt_host",
    "mqtt_port",
    "mqtt_topic",
    "atime",
    "astep",
    "gain",
    "sensor_led_current",
    "sensor_led_enable",
    "fill_light_enable",
    "fill_light_brightness",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS spectrum_records (
    id CHAR(36) PRIMARY KEY,
    number VARCHAR(255) NOT NULL,
    temperature DOUBLE NULL,
    remark TEXT NULL,
    saved_at DATETIME NOT NULL,
    f1 DOUBLE NOT NULL,
    f2 DOUBLE NOT NULL,
    f3 DOUBLE NOT NULL,
    f4 DOUBLE NOT NULL,
    f5 DOUBLE NOT NULL,
    f6 DOUBLE NOT NULL,
    f7 DOUBLE NOT NULL,
    f8 DOUBLE NOT NULL,
    ir DOUBLE NOT NULL,
    spectrum JSON NOT NULL,
    raw_data TEXT NOT NULL,
    device_parameters JSON NOT NULL,
    payload JSON NOT NULL,
    received_topic VARCHAR(255) NOT NULL,
    received_at DATETIME NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_spectrum_records_saved_at (saved_at),
    INDEX idx_spectrum_records_number (number)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


@dataclass(frozen=True)
class SpectrumRecord:
    id: str
    number: str
    temperature: float | None
    remark: str | None
    saved_at: datetime
    spectrum: dict[str, float]
    raw_data: str
    device_parameters: dict[str, str]
    payload: dict[str, Any]
    received_topic: str
    received_at: datetime


def normalize_payload(payload: dict[str, Any], topic: str) -> SpectrumRecord:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    required_fields = ("id", "number", "savedAt", "spectrum", "rawData", "deviceParameters")
    missing_fields = [field for field in required_fields if field not in payload]
    if missing_fields:
        raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

    spectrum = payload["spectrum"]
    if not isinstance(spectrum, dict):
        raise ValueError("Field 'spectrum' must be an object")

    missing_channels = [channel for channel in CHANNELS if channel not in spectrum]
    if missing_channels:
        raise ValueError(f"Missing spectrum channels: {', '.join(missing_channels)}")

    device_parameters = payload["deviceParameters"]
    if not isinstance(device_parameters, dict):
        raise ValueError("Field 'deviceParameters' must be an object")

    try:
        record_id = str(uuid.UUID(str(payload["id"])))
    except ValueError as exc:
        raise ValueError("Field 'id' must be a valid UUID") from exc

    number = str(payload["number"]).strip()
    if not number:
        raise ValueError("Field 'number' must not be empty")

    try:
        saved_at = datetime.fromisoformat(str(payload["savedAt"]))
    except ValueError as exc:
        raise ValueError("Field 'savedAt' must be an ISO-8601 timestamp") from exc

    normalized_spectrum = {
        channel: float(spectrum[channel])
        for channel in CHANNELS
    }

    temperature = payload.get("temperature")
    normalized_temperature = None if temperature is None else float(temperature)
    remark = payload.get("remark")
    normalized_remark = None if remark is None else str(remark)
    raw_data = str(payload["rawData"])
    normalized_parameters = {
        str(key): "" if value is None else str(value)
        for key, value in device_parameters.items()
    }

    return SpectrumRecord(
        id=record_id,
        number=number,
        temperature=normalized_temperature,
        remark=normalized_remark,
        saved_at=saved_at,
        spectrum=normalized_spectrum,
        raw_data=raw_data,
        device_parameters=normalized_parameters,
        payload=payload,
        received_topic=topic,
        received_at=datetime.now(timezone.utc),
    )


def ordered_device_parameter_keys(records: Sequence[SpectrumRecord]) -> list[str]:
    extras = sorted(
        {
            key
            for record in records
            for key in record.device_parameters.keys()
            if key not in DEVICE_PARAMETER_KEYS
        }
    )
    return list(DEVICE_PARAMETER_KEYS) + extras


def write_csv(records: Sequence[SpectrumRecord], output: TextIO) -> None:
    device_keys = ordered_device_parameter_keys(records)
    writer = csv.writer(output)
    headers = [
        "id",
        "number",
        "temperature",
        "remark",
        "savedAt",
        *CHANNELS,
        "rawData",
        "receivedTopic",
        "receivedAt",
        *device_keys,
    ]
    writer.writerow(headers)

    for record in records:
        writer.writerow(
            [
                record.id,
                record.number,
                "" if record.temperature is None else format(record.temperature, "g"),
                "" if record.remark is None else record.remark,
                record.saved_at.isoformat(),
                *[format(record.spectrum[channel], "g") for channel in CHANNELS],
                record.raw_data,
                record.received_topic,
                record.received_at.isoformat(),
                *[record.device_parameters.get(key, "") for key in device_keys],
            ]
        )


def read_payload_bytes(payload: bytes) -> dict[str, Any]:
    try:
        return json.loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError("MQTT payload must be UTF-8 JSON") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("MQTT payload must be valid JSON") from exc


def parse_mysql_dsn(dsn: str) -> dict[str, Any]:
    parsed = urlparse(dsn)
    if parsed.scheme != "mysql":
        raise ValueError("MySQL DSN must start with mysql://")
    if not parsed.hostname:
        raise ValueError("MySQL DSN must include a hostname")
    database = parsed.path.lstrip("/")
    if not database:
        raise ValueError("MySQL DSN must include a database name")

    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": database,
        "charset": "utf8mb4",
        "autocommit": True,
    }


def _to_naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def get_connection(dsn: str):
    try:
        import pymysql
    except ImportError as exc:
        raise SystemExit("Missing dependency: PyMySQL. Run `pip install -r server/requirements.txt`.") from exc

    return pymysql.connect(**parse_mysql_dsn(dsn))


def init_db(dsn: str) -> None:
    with get_connection(dsn) as conn:
        with conn.cursor() as cursor:
            for statement in [part.strip() for part in SCHEMA_SQL.split(";") if part.strip()]:
                cursor.execute(statement)


def upsert_record(conn, record: SpectrumRecord) -> None:
    sql = """
    INSERT INTO spectrum_records (
        id, number, temperature, remark, saved_at,
        f1, f2, f3, f4, f5, f6, f7, f8, ir,
        spectrum, raw_data, device_parameters, payload,
        received_topic, received_at
    ) VALUES (
        %(id)s, %(number)s, %(temperature)s, %(remark)s, %(saved_at)s,
        %(f1)s, %(f2)s, %(f3)s, %(f4)s, %(f5)s, %(f6)s, %(f7)s, %(f8)s, %(ir)s,
        %(spectrum)s, %(raw_data)s, %(device_parameters)s, %(payload)s,
        %(received_topic)s, %(received_at)s
    )
    ON DUPLICATE KEY UPDATE
        number = VALUES(number),
        temperature = VALUES(temperature),
        remark = VALUES(remark),
        saved_at = VALUES(saved_at),
        f1 = VALUES(f1),
        f2 = VALUES(f2),
        f3 = VALUES(f3),
        f4 = VALUES(f4),
        f5 = VALUES(f5),
        f6 = VALUES(f6),
        f7 = VALUES(f7),
        f8 = VALUES(f8),
        ir = VALUES(ir),
        spectrum = VALUES(spectrum),
        raw_data = VALUES(raw_data),
        device_parameters = VALUES(device_parameters),
        payload = VALUES(payload),
        received_topic = VALUES(received_topic),
        received_at = VALUES(received_at)
    """
    params = {
        "id": record.id,
        "number": record.number,
        "temperature": record.temperature,
        "remark": record.remark,
        "saved_at": _to_naive_utc(record.saved_at),
        "f1": record.spectrum["F1"],
        "f2": record.spectrum["F2"],
        "f3": record.spectrum["F3"],
        "f4": record.spectrum["F4"],
        "f5": record.spectrum["F5"],
        "f6": record.spectrum["F6"],
        "f7": record.spectrum["F7"],
        "f8": record.spectrum["F8"],
        "ir": record.spectrum["IR"],
        "spectrum": json.dumps(record.spectrum, ensure_ascii=False),
        "raw_data": record.raw_data,
        "device_parameters": json.dumps(record.device_parameters, ensure_ascii=False),
        "payload": json.dumps(record.payload, ensure_ascii=False),
        "received_topic": record.received_topic,
        "received_at": _to_naive_utc(record.received_at),
    }

    with conn.cursor() as cursor:
        cursor.execute(sql, params)


def fetch_records(conn, limit: int | None = None) -> list[SpectrumRecord]:
    sql = """
    SELECT
        id, number, temperature, remark, saved_at,
        spectrum, raw_data, device_parameters, payload,
        received_topic, received_at
    FROM spectrum_records
    ORDER BY saved_at DESC
    """
    params: tuple[Any, ...] = ()
    if limit is not None:
        sql += " LIMIT %s"
        params = (limit,)

    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()

    records: list[SpectrumRecord] = []
    for row in rows:
        saved_at = row[4]
        received_at = row[9]
        if saved_at.tzinfo is None:
            saved_at = saved_at.replace(tzinfo=timezone.utc)
        if received_at.tzinfo is None:
            received_at = received_at.replace(tzinfo=timezone.utc)

        records.append(
            SpectrumRecord(
                id=str(row[0]),
                number=row[1],
                temperature=row[2],
                remark=row[3],
                saved_at=saved_at,
                spectrum={channel: float(value) for channel, value in json.loads(row[5]).items()},
                raw_data=row[6],
                device_parameters={str(key): str(value) for key, value in json.loads(row[7]).items()},
                payload=json.loads(row[8]),
                received_topic=row[9],
                received_at=received_at,
            )
        )

    return records


def export_csv(dsn: str, output_path: str, limit: int | None = None) -> Path:
    with get_connection(dsn) as conn:
        records = fetch_records(conn, limit=limit)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        write_csv(records, handle)
    return output


def run_listener(dsn: str, host: str, port: int, topic: str, client_id: str | None = None) -> None:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise SystemExit("Missing dependency: paho-mqtt. Run `pip install -r server/requirements.txt`.") from exc

    conn = get_connection(dsn)
    mqtt_client = mqtt.Client(client_id=client_id or f"spectrum-server-{uuid.uuid4()}")

    def on_connect(client, userdata, flags, reason_code, properties=None):
        if getattr(reason_code, "value", reason_code) != 0:
            raise RuntimeError(f"MQTT connect failed: {reason_code}")
        client.subscribe(topic, qos=1)
        print(f"Subscribed to {topic} on {host}:{port}", flush=True)

    def on_message(client, userdata, message):
        try:
            payload = read_payload_bytes(message.payload)
            record = normalize_payload(payload, topic=message.topic)
            upsert_record(conn, record)
            print(f"Saved record {record.id} ({record.number})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to process MQTT message: {exc}", file=sys.stderr, flush=True)

    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(host, port, keepalive=60)

    try:
        mqtt_client.loop_forever()
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Receive spectrum MQTT messages and store them in MySQL.")
    parser.add_argument(
        "--dsn",
        default=os.getenv("DATABASE_URL", "mysql://root:password@127.0.0.1:3306/spectrum"),
        help="MySQL DSN. Defaults to DATABASE_URL.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    init_db_parser = subparsers.add_parser("init-db", help="Create the MySQL table and indexes.")
    init_db_parser.set_defaults(handler=handle_init_db)

    listen_parser = subparsers.add_parser("listen", help="Subscribe to MQTT and save records to MySQL.")
    listen_parser.add_argument("--host", default=os.getenv("MQTT_HOST", "124.222.92.233"))
    listen_parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")))
    listen_parser.add_argument("--topic", default=os.getenv("MQTT_TOPIC", "spectrometer/data"))
    listen_parser.add_argument("--client-id", default=os.getenv("MQTT_CLIENT_ID"))
    listen_parser.set_defaults(handler=handle_listen)

    export_parser = subparsers.add_parser("export", help="Export records from MySQL to CSV.")
    export_parser.add_argument("--output", required=True, help="CSV output path.")
    export_parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
    export_parser.set_defaults(handler=handle_export)

    return parser


def handle_init_db(args: argparse.Namespace) -> int:
    init_db(args.dsn)
    print("Database initialized.")
    return 0


def handle_listen(args: argparse.Namespace) -> int:
    run_listener(args.dsn, host=args.host, port=args.port, topic=args.topic, client_id=args.client_id)
    return 0


def handle_export(args: argparse.Namespace) -> int:
    output = export_csv(args.dsn, args.output, limit=args.limit)
    print(f"CSV exported to {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
