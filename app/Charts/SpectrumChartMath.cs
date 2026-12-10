using APP7341.Ble;

namespace APP7341.Charts;

public static class SpectrumChartMath
{
    public static double[] OrderedValues(IReadOnlyDictionary<string, double> values)
    {
        return BleProtocol.SpectrumChannels
            .Select(channel => values.TryGetValue(channel, out var value) ? value : 0d)
            .ToArray();
    }

    public static double[] Normalize(IReadOnlyList<double> values)
    {
        var clamped = values.Select(value => Math.Max(0d, value)).ToArray();
        var maximum = clamped.Length == 0 ? 0d : clamped.Max();

        if (maximum <= 0d)
        {
            return new double[clamped.Length];
        }

        return clamped.Select(value => value / maximum).ToArray();
    }
}
