using System.Collections.ObjectModel;
using System.Globalization;

namespace APP7341.Ble;

/// <summary>A complete, validated BLE frame, kept separate from zero-filled chart data.</summary>
public sealed record SpectrumSample(
    IReadOnlyDictionary<string, double> Spectrum,
    string RawData,
    DateTimeOffset ReceivedAt)
{
    public static SpectrumSample Parse(string rawData, DateTimeOffset receivedAt)
    {
        var fields = BleProtocol.ParseFields(rawData);
        var spectrum = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        foreach (var channel in BleProtocol.SpectrumChannels)
        {
            if (!fields.TryGetValue(channel, out var text) ||
                !double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) ||
                !double.IsFinite(value) || value < 0)
                throw new ArgumentException($"Channel {channel} is missing or invalid. Wait for a complete spectrum.");
            spectrum[channel] = value;
        }
        if (spectrum.Values.All(value => value == 0))
            throw new ArgumentException("All channels are zero. Check the sensor.");
        return new SpectrumSample(new ReadOnlyDictionary<string, double>(spectrum), rawData, receivedAt);
    }
}
