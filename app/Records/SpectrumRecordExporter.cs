using APP7341.Ble;
using APP7341.Models;
using System.Globalization;
using System.Text;

namespace APP7341.Records;

public static class SpectrumRecordExporter
{
    private static readonly string[] PreferredDeviceParameterKeys =
    [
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
        "fill_light_brightness"
    ];

    public static string BuildCsv(IReadOnlyList<SpectrumRecord> records)
    {
        ArgumentNullException.ThrowIfNull(records);

        var deviceParameterKeys = GetDeviceParameterKeys(records);
        var builder = new StringBuilder("\uFEFF");
        var headers = new[]
        {
            "id",
            "number",
            "temperature",
            "remark",
            "savedAt",
            "uploadStatus",
            "uploadError"
        }
        .Concat(BleProtocol.SpectrumChannels)
        .Append("rawData")
        .Concat(["predictionModelId", "predictionScore", "predictionThreshold", "predictionAboveThreshold"])
        .Concat(deviceParameterKeys);
        builder.AppendLine(string.Join(',', headers));

        foreach (var record in records)
        {
            var values = new List<string>
            {
                record.Id.ToString(),
                record.Number,
                record.Temperature?.ToString(CultureInfo.InvariantCulture) ?? string.Empty,
                record.Remark ?? string.Empty,
                record.SavedAt.ToString("yyyy-MM-dd'T'HH:mm:sszzz"),
                record.UploadStatus.ToString(),
                record.UploadError ?? string.Empty
            };
            values.AddRange(
                BleProtocol.SpectrumChannels.Select(
                    channel => record.Spectrum
                        .GetValueOrDefault(channel)
                        .ToString(CultureInfo.InvariantCulture)));
            values.Add(record.RawData);
            values.AddRange(record.Prediction is null
                ? [string.Empty, string.Empty, string.Empty, string.Empty]
                : [
                    record.Prediction.ModelId,
                    record.Prediction.Score.ToString("R", CultureInfo.InvariantCulture),
                    record.Prediction.Threshold.ToString("R", CultureInfo.InvariantCulture),
                    record.Prediction.IsAboveThreshold ? "true" : "false"
                ]);
            values.AddRange(
                deviceParameterKeys.Select(
                    key => record.DeviceParameters.TryGetValue(key, out var value) ? value : string.Empty));

            builder.AppendLine(string.Join(',', values.Select(EscapeCsv)));
        }

        return builder.ToString();
    }

    public static async Task<string> WriteCsvFileAsync(
        IReadOnlyList<SpectrumRecord> records,
        string directory,
        DateTimeOffset exportedAt,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(records);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        Directory.CreateDirectory(directory);
        var timestamp = exportedAt.ToString("yyyyMMdd-HHmmss");
        var csvPath = Path.Combine(directory, $"Spectrum-records-{timestamp}.csv");

        await File.WriteAllTextAsync(
            csvPath,
            BuildCsv(records),
            new UTF8Encoding(false),
            cancellationToken);

        return csvPath;
    }

    public static IReadOnlyList<SpectrumRecord> ParseCsv(string csv)
    {
        if (string.IsNullOrWhiteSpace(csv))
        {
            return [];
        }

        var rows = ParseRows(csv);
        if (rows.Count == 0)
        {
            return [];
        }

        var headers = rows[0]
            .Select((header, index) => new
            {
                Key = index == 0 ? header.TrimStart('\uFEFF') : header,
                Index = index
            })
            .ToDictionary(item => item.Key, item => item.Index, StringComparer.OrdinalIgnoreCase);

        ValidateRequiredHeaders(headers);

        var deviceParameterKeys = headers.Keys
            .Where(key =>
                !IsBaseHeader(key) &&
                !BleProtocol.SpectrumChannels.Contains(key, StringComparer.OrdinalIgnoreCase))
            .ToArray();
        var records = new List<SpectrumRecord>();

        foreach (var row in rows.Skip(1))
        {
            if (row.All(string.IsNullOrWhiteSpace))
            {
                continue;
            }

            var id = Guid.Parse(GetField(row, headers, "id"));
            var temperatureText = GetField(row, headers, "temperature");
            var temperature = string.IsNullOrWhiteSpace(temperatureText)
                ? (double?)null
                : double.Parse(temperatureText, CultureInfo.InvariantCulture);
            var spectrum = BleProtocol.SpectrumChannels.ToDictionary(
                channel => channel,
                channel =>
                {
                    var value = GetField(row, headers, channel);
                    return string.IsNullOrWhiteSpace(value)
                        ? 0d
                        : double.Parse(value, CultureInfo.InvariantCulture);
                },
                StringComparer.OrdinalIgnoreCase);
            var deviceParameters = deviceParameterKeys.ToDictionary(
                key => key,
                key => GetField(row, headers, key),
                StringComparer.OrdinalIgnoreCase);

            records.Add(
                new SpectrumRecord(
                    id,
                    GetField(row, headers, "number"),
                    temperature,
                    NullIfEmpty(GetField(row, headers, "remark")),
                    DateTimeOffset.Parse(
                        GetField(row, headers, "savedAt"),
                        CultureInfo.InvariantCulture),
                    spectrum,
                    GetField(row, headers, "rawData"),
                    deviceParameters,
                    Enum.Parse<SpectrumUploadStatus>(
                        GetField(row, headers, "uploadStatus"),
                        ignoreCase: true),
                    NullIfEmpty(GetField(row, headers, "uploadError")),
                    ParsePrediction(row, headers)));
        }

        return records;
    }

    private static string EscapeCsv(string value)
    {
        if (!value.Contains(',') &&
            !value.Contains('"') &&
            !value.Contains('\r') &&
            !value.Contains('\n'))
        {
            return value;
        }

        return $"\"{value.Replace("\"", "\"\"")}\"";
    }

    private static List<List<string>> ParseRows(string csv)
    {
        var rows = new List<List<string>>();
        var row = new List<string>();
        var field = new StringBuilder();
        var inQuotes = false;

        for (var index = 0; index < csv.Length; index++)
        {
            var current = csv[index];
            if (inQuotes)
            {
                if (current == '"' &&
                    index + 1 < csv.Length &&
                    csv[index + 1] == '"')
                {
                    field.Append('"');
                    index++;
                }
                else if (current == '"')
                {
                    inQuotes = false;
                }
                else
                {
                    field.Append(current);
                }

                continue;
            }

            if (current == '"')
            {
                inQuotes = true;
            }
            else if (current == ',')
            {
                row.Add(field.ToString());
                field.Clear();
            }
            else if (current == '\r' || current == '\n')
            {
                if (current == '\r' &&
                    index + 1 < csv.Length &&
                    csv[index + 1] == '\n')
                {
                    index++;
                }

                row.Add(field.ToString());
                field.Clear();
                rows.Add(row);
                row = [];
            }
            else
            {
                field.Append(current);
            }
        }

        if (field.Length > 0 || row.Count > 0)
        {
            row.Add(field.ToString());
            rows.Add(row);
        }

        return rows;
    }

    private static void ValidateRequiredHeaders(
        IReadOnlyDictionary<string, int> headers)
    {
        var requiredHeaders = new[]
        {
            "id",
            "number",
            "temperature",
            "remark",
            "savedAt",
            "uploadStatus",
            "uploadError",
            "rawData"
        }.Concat(BleProtocol.SpectrumChannels);

        var missing = requiredHeaders
            .Where(header => !headers.ContainsKey(header))
            .ToArray();
        if (missing.Length > 0)
        {
            throw new InvalidDataException(
                $"CSV is missing columns: {string.Join(", ", missing)}.");
        }
    }

    private static string GetField(
        IReadOnlyList<string> row,
        IReadOnlyDictionary<string, int> headers,
        string key)
    {
        var index = headers[key];
        return index < row.Count ? row[index] : string.Empty;
    }

    private static bool IsBaseHeader(string key)
    {
        return key.Equals("id", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("number", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("temperature", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("remark", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("savedAt", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("uploadStatus", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("uploadError", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("rawData", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("predictionModelId", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("predictionScore", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("predictionThreshold", StringComparison.OrdinalIgnoreCase) ||
            key.Equals("predictionAboveThreshold", StringComparison.OrdinalIgnoreCase);
    }

    private static SpectrumPrediction? ParsePrediction(
        IReadOnlyList<string> row,
        IReadOnlyDictionary<string, int> headers)
    {
        const string modelHeader = "predictionModelId";
        if (!headers.ContainsKey(modelHeader) || string.IsNullOrWhiteSpace(GetField(row, headers, modelHeader)))
            return null;
        return new SpectrumPrediction(
            GetField(row, headers, modelHeader),
            double.Parse(GetField(row, headers, "predictionScore"), CultureInfo.InvariantCulture),
            double.Parse(GetField(row, headers, "predictionThreshold"), CultureInfo.InvariantCulture),
            bool.Parse(GetField(row, headers, "predictionAboveThreshold")));
    }

    private static string? NullIfEmpty(string value)
    {
        return string.IsNullOrEmpty(value) ? null : value;
    }

    private static string[] GetDeviceParameterKeys(IReadOnlyList<SpectrumRecord> records)
    {
        var allKeys = records
            .SelectMany(record => record.DeviceParameters.Keys)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
        var extras = allKeys
            .Where(key => !PreferredDeviceParameterKeys.Contains(key, StringComparer.OrdinalIgnoreCase))
            .Order(StringComparer.OrdinalIgnoreCase);

        return PreferredDeviceParameterKeys.Concat(extras).ToArray();
    }
}
