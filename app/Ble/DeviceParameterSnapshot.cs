namespace APP7341.Ble;

public static class DeviceParameterSnapshot
{
    private static readonly string[] SensorParameterKeys =
    [
        "atime",
        "astep",
        "gain",
        "sensor_led_current",
        "sensor_led_enable",
        "fill_light_enable",
        "fill_light_brightness"
    ];

    public static Dictionary<string, string> Build(
        IReadOnlyDictionary<string, string> deviceParameters,
        IReadOnlyDictionary<string, string> deviceFields,
        IReadOnlyDictionary<string, string> sensorFields)
    {
        ArgumentNullException.ThrowIfNull(deviceParameters);
        ArgumentNullException.ThrowIfNull(deviceFields);
        ArgumentNullException.ThrowIfNull(sensorFields);

        var snapshot = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (key, value) in deviceParameters)
        {
            AddIfPresent(snapshot, key, value);
        }

        CopyMapped(snapshot, deviceFields, "wifi", "wifi_ssid");
        CopyMapped(snapshot, deviceFields, "mqtt", "mqtt_host");
        CopyMapped(snapshot, deviceFields, "port", "mqtt_port");
        CopyMapped(snapshot, deviceFields, "topic", "mqtt_topic");

        foreach (var key in SensorParameterKeys)
        {
            CopyMapped(snapshot, sensorFields, key, key);
        }

        return snapshot;
    }

    private static void CopyMapped(
        IDictionary<string, string> target,
        IReadOnlyDictionary<string, string> source,
        string sourceKey,
        string targetKey)
    {
        if (target.ContainsKey(targetKey) ||
            !source.TryGetValue(sourceKey, out var value))
        {
            return;
        }

        AddIfPresent(target, targetKey, value);
    }

    private static void AddIfPresent(
        IDictionary<string, string> target,
        string key,
        string value)
    {
        if (string.IsNullOrWhiteSpace(key) || string.IsNullOrWhiteSpace(value))
        {
            return;
        }

        target[key] = value;
    }
}
