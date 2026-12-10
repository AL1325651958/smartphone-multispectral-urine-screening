import csv
import io
import unittest
from datetime import datetime, timezone

from server import mqtt_pg_service


SAMPLE_PAYLOAD = {
    "id": "a06751d4-21af-4bf4-b4a4-772ec9ae50ce",
    "number": "001",
    "temperature": None,
    "remark": None,
    "savedAt": "2026-06-17T15:12:57+08:00",
    "spectrum": {
        "F1": 21,
        "F2": 89,
        "F3": 125,
        "F4": 184,
        "F5": 195,
        "F6": 193,
        "F7": 216,
        "F8": 163,
        "IR": 555,
    },
    "rawData": "F1=21,F2=89,F3=125,F4=184,F5=195,F6=193,F7=216,F8=163,IR=555",
    "deviceParameters": {
        "wifi_ssid": "yiyang",
        "mqtt_host": "unset",
        "mqtt_port": "1883",
        "mqtt_topic": "spectrometer/data",
        "atime": "100",
        "astep": "999",
        "gain": "128",
        "sensor_led_current": "20",
        "sensor_led_enable": "1",
        "fill_light_enable": "0",
        "fill_light_brightness": "5",
    },
}


class NormalizePayloadTests(unittest.TestCase):
    def test_normalize_payload_preserves_expected_fields(self) -> None:
        record = mqtt_pg_service.normalize_payload(SAMPLE_PAYLOAD, topic="spectrometer/data")

        self.assertEqual(record.id, SAMPLE_PAYLOAD["id"])
        self.assertEqual(record.number, "001")
        self.assertIsNone(record.temperature)
        self.assertEqual(record.spectrum["IR"], 555)
        self.assertEqual(record.device_parameters["gain"], "128")
        self.assertEqual(record.received_topic, "spectrometer/data")
        self.assertEqual(
            record.saved_at,
            datetime.fromisoformat("2026-06-17T15:12:57+08:00"),
        )

    def test_normalize_payload_rejects_missing_channel(self) -> None:
        payload = {
            **SAMPLE_PAYLOAD,
            "spectrum": {key: value for key, value in SAMPLE_PAYLOAD["spectrum"].items() if key != "IR"},
        }

        with self.assertRaisesRegex(ValueError, "Missing spectrum channels"):
            mqtt_pg_service.normalize_payload(payload, topic="spectrometer/data")


class CsvExportTests(unittest.TestCase):
    def test_export_csv_writes_headers_and_escaped_values(self) -> None:
        record = mqtt_pg_service.SpectrumRecord(
            id="a06751d4-21af-4bf4-b4a4-772ec9ae50ce",
            number="001",
            temperature=26.5,
            remark='备注,带逗号 "and quote"',
            saved_at=datetime(2026, 6, 17, 7, 12, 57, tzinfo=timezone.utc),
            spectrum=SAMPLE_PAYLOAD["spectrum"],
            raw_data=SAMPLE_PAYLOAD["rawData"],
            device_parameters=SAMPLE_PAYLOAD["deviceParameters"],
            payload=SAMPLE_PAYLOAD,
            received_topic="spectrometer/data",
            received_at=datetime(2026, 6, 17, 7, 12, 59, tzinfo=timezone.utc),
        )

        output = io.StringIO()
        mqtt_pg_service.write_csv([record], output)

        output.seek(0)
        rows = list(csv.DictReader(output))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["number"], "001")
        self.assertEqual(rows[0]["remark"], '备注,带逗号 "and quote"')
        self.assertEqual(rows[0]["F8"], "163")
        self.assertEqual(rows[0]["IR"], "555")
        self.assertEqual(rows[0]["mqtt_topic"], "spectrometer/data")


class MysqlConfigurationTests(unittest.TestCase):
    def test_parse_mysql_dsn_returns_connection_kwargs(self) -> None:
        config = mqtt_pg_service.parse_mysql_dsn(
            "mysql://demo_user:demo_pass@db.example.com:3307/spectrum_data"
        )

        self.assertEqual(config["host"], "db.example.com")
        self.assertEqual(config["port"], 3307)
        self.assertEqual(config["user"], "demo_user")
        self.assertEqual(config["password"], "demo_pass")
        self.assertEqual(config["database"], "spectrum_data")
        self.assertEqual(config["charset"], "utf8mb4")

    def test_build_parser_defaults_to_mysql_dsn(self) -> None:
        parser = mqtt_pg_service.build_parser()

        args = parser.parse_args(["init-db"])

        self.assertTrue(args.dsn.startswith("mysql://"))


if __name__ == "__main__":
    unittest.main()
