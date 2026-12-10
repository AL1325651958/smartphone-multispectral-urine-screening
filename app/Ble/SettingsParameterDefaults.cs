namespace APP7341.Ble;

public static class SettingsParameterDefaults
{
    public static string GetValue(
        IReadOnlyDictionary<string, string> preferredFields,
        IReadOnlyDictionary<string, string> fallbackFields,
        string preferredKey,
        string fallbackKey,
        string fallbackValue = "")
    {
        if (preferredFields.TryGetValue(preferredKey, out var preferredValue) &&
            !string.IsNullOrWhiteSpace(preferredValue))
        {
            return preferredValue;
        }

        if (fallbackFields.TryGetValue(fallbackKey, out var fallbackFieldValue) &&
            !string.IsNullOrWhiteSpace(fallbackFieldValue))
        {
            return fallbackFieldValue;
        }

        return fallbackValue;
    }

    public static bool IsEnabled(string value)
    {
        return value == "1" ||
            bool.TryParse(value, out var enabled) && enabled;
    }
}
