using APP7341.Records;
using System.Text.Json;

namespace APP7341.Tests;

public sealed class SpectrumRecordJsonTests
{
    [Fact]
    public void SerializeForMqtt_ContainsMeasurementFieldsButNotLocalUploadState()
    {
        var record = new SpectrumRecord(
            Guid.Parse("11111111-1111-1111-1111-111111111111"),
            "N-001",
            18.25,
            "冷藏样本",
            new DateTimeOffset(2026, 6, 13, 10, 30, 0, TimeSpan.FromHours(8)),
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
            },
            "F1=1",
            new Dictionary<string, string>
            {
                ["device_name"] = "Spectrometer",
                ["gain"] = "64",
                ["fill_light_brightness"] = "10"
            },
            SpectrumUploadStatus.Failed,
            "网络错误",
            new APP7341.Models.SpectrumPrediction(
                "RetrievalAttention_log_k8_d3", .8123, .43, true));

        using var document = JsonDocument.Parse(SpectrumRecordJson.SerializeForMqtt(record));
        var root = document.RootElement;

        Assert.Equal("N-001", root.GetProperty("number").GetString());
        Assert.Equal(18.25, root.GetProperty("temperature").GetDouble());
        Assert.Equal("2026-06-13T10:30:00+08:00", root.GetProperty("savedAt").GetString());
        Assert.Equal(9d, root.GetProperty("spectrum").GetProperty("IR").GetDouble());
        Assert.Equal(
            "Spectrometer",
            root.GetProperty("deviceParameters").GetProperty("device_name").GetString());
        Assert.Equal("64", root.GetProperty("deviceParameters").GetProperty("gain").GetString());
        Assert.Equal(
            "RetrievalAttention_log_k8_d3",
            root.GetProperty("prediction").GetProperty("modelId").GetString());
        Assert.Equal(.8123, root.GetProperty("prediction").GetProperty("score").GetDouble());
        Assert.False(root.TryGetProperty("uploadStatus", out _));
        Assert.False(root.TryGetProperty("uploadError", out _));
    }
}
