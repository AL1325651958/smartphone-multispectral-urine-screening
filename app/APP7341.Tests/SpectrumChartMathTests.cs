using APP7341.Charts;

namespace APP7341.Tests;

public sealed class SpectrumChartMathTests
{
    [Fact]
    public void Normalize_ReturnsZeroesForEmptyValues()
    {
        var normalized = SpectrumChartMath.Normalize(new double[9]);

        Assert.All(normalized, value => Assert.Equal(0d, value));
    }

    [Fact]
    public void Normalize_ScalesAgainstLargestValue()
    {
        var normalized = SpectrumChartMath.Normalize(new double[] { 5, 10 });

        Assert.Equal(0.5d, normalized[0]);
        Assert.Equal(1d, normalized[1]);
    }

    [Fact]
    public void Normalize_ClampsNegativeValues()
    {
        var normalized = SpectrumChartMath.Normalize(new double[] { -2, 4 });

        Assert.Equal(0d, normalized[0]);
        Assert.Equal(1d, normalized[1]);
    }

    [Fact]
    public void OrderedValues_UsesF1ThroughIrOrder()
    {
        var fields = new Dictionary<string, double>
        {
            ["IR"] = 9,
            ["F2"] = 2,
            ["F1"] = 1
        };

        var values = SpectrumChartMath.OrderedValues(fields);

        Assert.Equal(9, values.Length);
        Assert.Equal(1d, values[0]);
        Assert.Equal(2d, values[1]);
        Assert.Equal(9d, values[8]);
    }
}
