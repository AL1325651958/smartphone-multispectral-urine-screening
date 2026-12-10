using System.Globalization;

namespace APP7341.Ble;

public sealed record DeviceConfiguration(
    string WifiSsid,
    string WifiPassword,
    string MqttHost,
    int MqttPort,
    string MqttUser,
    string MqttPassword,
    string MqttTopic);

public sealed record SensorConfiguration(
    int Atime,
    int Astep,
    string Gain,
    int SensorLedCurrent,
    bool SensorLedEnabled,
    bool FillLightEnabled,
    int FillLightBrightness);

public static class BleProtocol
{
    public static readonly string[] SpectrumChannels =
    {
        "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "IR"
    };

    public static readonly string[] SupportedGains =
    {
        "0.5", "1", "2", "4", "8", "16", "32", "64", "128", "256", "512"
    };

    public static Dictionary<string, string> ParseFields(string text)
    {
        var fields = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        foreach (var item in text.Split(
                     new[] { ',', ';', '\r', '\n' },
                     StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var separatorIndex = item.IndexOf('=');
            if (separatorIndex <= 0)
            {
                continue;
            }

            var key = item[..separatorIndex].Trim();
            var value = item[(separatorIndex + 1)..].Trim();
            if (key.Length > 0)
            {
                fields[key] = value;
            }
        }

        return fields;
    }

    public static Dictionary<string, double> ParseSpectrum(string text)
    {
        var fields = ParseFields(text);
        var spectrum = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);

        foreach (var channel in SpectrumChannels)
        {
            spectrum[channel] = fields.TryGetValue(channel, out var value) &&
                                double.TryParse(
                                    value,
                                    NumberStyles.Float,
                                    CultureInfo.InvariantCulture,
                                    out var parsed)
                ? parsed
                : 0d;
        }

        return spectrum;
    }

    public static string BuildDeviceConfiguration(DeviceConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        if (configuration.MqttPort is < 1 or > 65535)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "MQTT port must be 1–65535.");
        }

        var fields = new List<string> { Pair("wifi_ssid", configuration.WifiSsid) };

        if (!string.IsNullOrEmpty(configuration.WifiPassword))
        {
            fields.Add(Pair("wifi_pass", configuration.WifiPassword));
        }

        fields.Add(Pair("mqtt_host", configuration.MqttHost));
        fields.Add(Pair("mqtt_port", configuration.MqttPort.ToString(CultureInfo.InvariantCulture)));

        if (!string.IsNullOrEmpty(configuration.MqttUser))
        {
            fields.Add(Pair("mqtt_user", configuration.MqttUser));
        }

        if (!string.IsNullOrEmpty(configuration.MqttPassword))
        {
            fields.Add(Pair("mqtt_pass", configuration.MqttPassword));
        }

        fields.Add(Pair("mqtt_topic", configuration.MqttTopic));
        return string.Join(';', fields);
    }

    public static string BuildSensorConfiguration(SensorConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        if (configuration.Atime < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(configuration), "ATIME must be non-negative.");
        }

        if (configuration.Astep < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(configuration), "ASTEP must be non-negative.");
        }

        if (configuration.SensorLedCurrent < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "LED current must be non-negative.");
        }

        if (!SupportedGains.Contains(configuration.Gain, StringComparer.Ordinal))
        {
            throw new ArgumentOutOfRangeException(nameof(configuration), "Unsupported gain.");
        }

        if (configuration.FillLightBrightness is < 0 or > 100)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "Brightness must be 0–100.");
        }

        return string.Join(
            ';',
            Pair("atime", configuration.Atime.ToString(CultureInfo.InvariantCulture)),
            Pair("astep", configuration.Astep.ToString(CultureInfo.InvariantCulture)),
            Pair("gain", configuration.Gain),
            Pair(
                "sensor_led_current",
                configuration.SensorLedCurrent.ToString(CultureInfo.InvariantCulture)),
            Pair("sensor_led_enable", configuration.SensorLedEnabled ? "1" : "0"),
            Pair("fill_light_enable", configuration.FillLightEnabled ? "1" : "0"),
            Pair(
                "fill_light_brightness",
                configuration.FillLightBrightness.ToString(CultureInfo.InvariantCulture)));
    }

    private static string Pair(string key, string? value)
    {
        value ??= string.Empty;
        ValidateValue(value);
        return $"{key}={value}";
    }

    private static void ValidateValue(string value)
    {
        if (value.IndexOfAny(new[] { ';', '=', '\r', '\n' }) >= 0)
        {
            throw new ArgumentException("Values cannot contain semicolons, equals signs or line breaks.");
        }
    }
}
