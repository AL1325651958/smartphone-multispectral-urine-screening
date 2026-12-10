using APP7341.Ble;
using APP7341.Models;
using System.Text.Json;

namespace APP7341.Tests;

public sealed class ClassificationEnsembleModelTests
{
    [Fact]
    public void Predict_MatchesPythonCheckpointParityCases()
    {
        using var modelStream = File.OpenRead(Path.Combine(
            AppContext.BaseDirectory, "ModelData", ClassificationEnsembleModel.AssetName));
        var model = ClassificationEnsembleModel.Load(modelStream);
        using var cases = JsonDocument.Parse(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "ModelData", "ensemble_parity_cases.json")));

        var maximumError = 0d;
        var count = 0;
        foreach (var testCase in cases.RootElement.EnumerateArray())
        {
            var spectrum = testCase.GetProperty("spectrum").EnumerateObject()
                .ToDictionary(item => item.Name, item => item.Value.GetDouble());
            var expected = testCase.GetProperty("score").GetDouble();
            var prediction = model.Predict(spectrum);
            maximumError = Math.Max(maximumError, Math.Abs(prediction.Score - expected));
            count++;

            Assert.Equal("UrinaryClassificationEnsemble", prediction.ModelId);
            Assert.InRange(Math.Abs(prediction.Score - expected), 0, 1e-9);
            Assert.Equal(testCase.GetProperty("positive").GetBoolean(), prediction.IsAboveThreshold);
        }
        Assert.Equal(863, count);
        File.WriteAllText(Path.Combine(AppContext.BaseDirectory, "ensemble_parity_results.json"),
            JsonSerializer.Serialize(new { modelId = ClassificationEnsembleModel.Id, cases = count,
                maximumAbsoluteError = maximumError, labelsIdentical = true, model.Threshold }));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(-1d)]
    public void Predict_RejectsInvalidChannelValues(double invalid)
    {
        using var stream = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "ModelData", ClassificationEnsembleModel.AssetName));
        var model = ClassificationEnsembleModel.Load(stream);
        var spectrum = BleProtocol.SpectrumChannels.ToDictionary(channel => channel, _ => 1d);
        spectrum["F6"] = invalid;
        Assert.Throws<ArgumentException>(() => model.Predict(spectrum));
    }

    [Fact]
    public void Predict_RejectsIncompleteAndEmptySpectra()
    {
        using var modelStream = File.OpenRead(Path.Combine(
            AppContext.BaseDirectory, "ModelData", ClassificationEnsembleModel.AssetName));
        var model = ClassificationEnsembleModel.Load(modelStream);
        var incomplete = new Dictionary<string, double> { ["F1"] = 1 };
        var empty = BleProtocol.SpectrumChannels.ToDictionary(channel => channel, _ => 0d);

        Assert.Throws<ArgumentException>(() => model.Predict(incomplete));
        Assert.Throws<InvalidOperationException>(() => model.Predict(empty));
    }

    [Fact]
    public void SpectrumSample_RequiresAllValidChannels()
    {
        Assert.Throws<ArgumentException>(() => SpectrumSample.Parse("F1=1,F2=2", DateTimeOffset.Now));
        var valid = string.Join(',', BleProtocol.SpectrumChannels.Select((channel, index) => $"{channel}={index + 1}"));

        Assert.Equal(9, SpectrumSample.Parse(valid, DateTimeOffset.Now).Spectrum.Count);
    }
}
