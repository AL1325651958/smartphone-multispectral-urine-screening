using APP7341.Records;

namespace APP7341.Tests;

public sealed class SpectrumRecordExporterTests
{
    [Fact]
    public void BuildCsv_IncludesAllChannelsAndEscapesSpecialCharacters()
    {
        var record = CreateRecord() with
        {
            Number = "A,01",
            Remark = "第一行\"备注\"\n第二行"
        };

        var csv = SpectrumRecordExporter.BuildCsv([record]);

        Assert.StartsWith("\uFEFFid,number,temperature,remark,savedAt", csv);
        Assert.Contains(
            ",F1,F2,F3,F4,F5,F6,F7,F8,IR,rawData,predictionModelId",
            csv);
        Assert.Contains(",gain,", csv);
        Assert.Contains(",fill_light_brightness", csv);
        Assert.Contains("\"A,01\"", csv);
        Assert.Contains("\"第一行\"\"备注\"\"\n第二行\"", csv);
        Assert.Contains(",1,2,3,4,5,6,7,8,9,", csv);
    }

    [Fact]
    public void BuildCsv_IncludesDeviceParameterHeadersWhenValuesAreEmpty()
    {
        var record = CreateRecord() with
        {
            DeviceParameters = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        };

        var csv = SpectrumRecordExporter.BuildCsv([record]);

        Assert.Contains(",rawData,predictionModelId,predictionScore,predictionThreshold,predictionAboveThreshold,device_name", csv);
        Assert.Contains(",fill_light_brightness", csv);
    }

    [Fact]
    public async Task WriteCsvFileAsync_CreatesOnlyCsvFile()
    {
        var record = CreateRecord();
        var directory = Path.Combine(
            Path.GetTempPath(),
            $"APP7341-export-{Guid.NewGuid():N}");

        try
        {
            var path = await SpectrumRecordExporter.WriteCsvFileAsync(
                [record],
                directory,
                new DateTimeOffset(2026, 6, 13, 10, 30, 0, TimeSpan.Zero));

            Assert.EndsWith("Spectrum-records-20260613-103000.csv", path);
            Assert.True(File.Exists(path));
            Assert.Single(Directory.GetFiles(directory));
        }
        finally
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, true);
            }
        }
    }

    [Fact]
    public void ParseCsv_RestoresExportedRecordWithDeviceParameters()
    {
        var record = CreateRecord() with
        {
            Number = "样本,01",
            Remark = "第一行\"备注\"\n第二行",
            UploadStatus = SpectrumUploadStatus.Failed,
            UploadError = "网络,失败",
            Prediction = new APP7341.Models.SpectrumPrediction(
                "RetrievalAttention_log_k8_d3", 0.8123, 0.43, true)
        };
        var csv = SpectrumRecordExporter.BuildCsv([record]);

        var imported = SpectrumRecordExporter.ParseCsv(csv);

        var result = Assert.Single(imported);
        Assert.Equal(record.Id, result.Id);
        Assert.Equal("样本,01", result.Number);
        Assert.Equal("第一行\"备注\"\n第二行", result.Remark);
        Assert.Equal(record.SavedAt, result.SavedAt);
        Assert.Equal(SpectrumUploadStatus.Failed, result.UploadStatus);
        Assert.Equal("网络,失败", result.UploadError);
        Assert.Equal(9d, result.Spectrum["IR"]);
        Assert.Equal("Spectrometer", result.DeviceParameters["device_name"]);
        Assert.Equal("64", result.DeviceParameters["gain"]);
        Assert.Equal("10", result.DeviceParameters["fill_light_brightness"]);
        Assert.Equal(record.Prediction, result.Prediction);
    }

    [Fact]
    public void ParseCsv_RejectsMissingRequiredColumns()
    {
        var exception = Assert.Throws<InvalidDataException>(
            () => SpectrumRecordExporter.ParseCsv("id,number\n1,A"));

        Assert.Contains("CSV", exception.Message);
    }

    private static SpectrumRecord CreateRecord()
    {
        return new SpectrumRecord(
            Guid.Parse("11111111-1111-1111-1111-111111111111"),
            "A-01",
            23.5,
            "备注",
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
            "F1=1,F2=2",
            new Dictionary<string, string>
            {
                ["device_name"] = "Spectrometer",
                ["gain"] = "64",
                ["fill_light_brightness"] = "10"
            },
            SpectrumUploadStatus.Uploaded,
            null);
    }
}
