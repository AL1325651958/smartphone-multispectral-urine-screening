using APP7341.Records;

namespace APP7341.Tests;

public sealed class SpectrumRecordFactoryTests
{
    private static readonly IReadOnlyDictionary<string, double> ValidSpectrum =
        new Dictionary<string, double>
        {
            ["F1"] = 1,
            ["F2"] = 2,
            ["F3"] = 3,
            ["F4"] = 4,
            ["F5"] = 5,
            ["F6"] = 6,
            ["F7"] = 7,
            ["F8"] = 8,
            ["IR"] = 9
        };

    [Fact]
    public void Create_TrimsNumberAndAllowsOptionalFields()
    {
        var savedAt = new DateTimeOffset(2026, 6, 13, 10, 30, 0, TimeSpan.FromHours(8));

        var record = SpectrumRecordFactory.Create(
            "  A-001  ",
            "",
            "  ",
            ValidSpectrum,
            "F1=1",
            new Dictionary<string, string> { ["gain"] = "64" },
            savedAt);

        Assert.Equal("A-001", record.Number);
        Assert.Null(record.Temperature);
        Assert.Null(record.Remark);
        Assert.Equal(savedAt, record.SavedAt);
        Assert.Equal(9, record.Spectrum.Count);
        Assert.Equal("64", record.DeviceParameters["gain"]);
        Assert.Equal(SpectrumUploadStatus.Pending, record.UploadStatus);
    }

    [Fact]
    public void Create_ParsesTemperatureUsingInvariantCulture()
    {
        var record = SpectrumRecordFactory.Create(
            "A-002",
            "23.5",
            "室温样本",
            ValidSpectrum,
            "raw",
            new Dictionary<string, string> { ["device_name"] = "Spectrometer" },
            DateTimeOffset.UtcNow);

        Assert.Equal(23.5, record.Temperature);
        Assert.Equal("室温样本", record.Remark);
    }

    [Fact]
    public void Create_RejectsEmptyNumber()
    {
        var exception = Assert.Throws<ArgumentException>(
            () => SpectrumRecordFactory.Create(
                " ",
                null,
                null,
                ValidSpectrum,
                "raw",
                new Dictionary<string, string>(),
                DateTimeOffset.UtcNow));

        Assert.Contains("Sample ID", exception.Message);
    }

    [Fact]
    public void Create_RejectsInvalidTemperature()
    {
        var exception = Assert.Throws<ArgumentException>(
            () => SpectrumRecordFactory.Create(
                "A-003",
                "温暖",
                null,
                ValidSpectrum,
                "raw",
                new Dictionary<string, string>(),
                DateTimeOffset.UtcNow));

        Assert.Contains("temperature", exception.Message);
    }

    [Fact]
    public void Create_RejectsSpectrumWithoutMeasurements()
    {
        var zeroSpectrum = ValidSpectrum.ToDictionary(item => item.Key, _ => 0d);

        var exception = Assert.Throws<InvalidOperationException>(
            () => SpectrumRecordFactory.Create(
                "A-004",
                null,
                null,
                zeroSpectrum,
                "尚未接收到数据",
                new Dictionary<string, string>(),
                DateTimeOffset.UtcNow));

        Assert.Contains("spectrum", exception.Message);
    }
}
