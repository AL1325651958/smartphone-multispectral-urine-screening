using APP7341.Ble;
using System.Globalization;

namespace APP7341.Records;

public static class SpectrumRecordFactory
{
    public static SpectrumRecord Create(
        string? number,
        string? temperatureText,
        string? remark,
        IReadOnlyDictionary<string, double> spectrum,
        string? rawData,
        IReadOnlyDictionary<string, string> deviceParameters,
        DateTimeOffset savedAt)
    {
        var normalizedNumber = number?.Trim();
        if (string.IsNullOrWhiteSpace(normalizedNumber))
        {
            throw new ArgumentException("Sample ID is required.", nameof(number));
        }

        double? temperature = null;
        if (!string.IsNullOrWhiteSpace(temperatureText))
        {
            if (!double.TryParse(
                    temperatureText.Trim(),
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out var parsedTemperature) ||
                !double.IsFinite(parsedTemperature))
            {
                throw new ArgumentException("Enter a valid temperature.", nameof(temperatureText));
            }

            temperature = parsedTemperature;
        }

        var snapshot = BleProtocol.SpectrumChannels.ToDictionary(
            channel => channel,
            channel => spectrum.TryGetValue(channel, out var value) ? value : 0d,
            StringComparer.OrdinalIgnoreCase);

        if (snapshot.Values.All(value => value == 0d))
        {
            throw new InvalidOperationException("No valid spectrum to save.");
        }

        var normalizedRemark = string.IsNullOrWhiteSpace(remark) ? null : remark.Trim();
        var parameterSnapshot = new Dictionary<string, string>(
            deviceParameters,
            StringComparer.OrdinalIgnoreCase);

        return new SpectrumRecord(
            Guid.NewGuid(),
            normalizedNumber,
            temperature,
            normalizedRemark,
            savedAt,
            snapshot,
            rawData?.Trim() ?? string.Empty,
            parameterSnapshot,
            SpectrumUploadStatus.Pending,
            null);
    }
}
