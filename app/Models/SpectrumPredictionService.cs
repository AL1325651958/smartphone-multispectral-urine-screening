using Microsoft.Maui.Storage;

namespace APP7341.Models;

public sealed class SpectrumPredictionService
{
    private readonly SemaphoreSlim _loadLock = new(1, 1);
    private ClassificationEnsembleModel? _model;

    public async Task<SpectrumPrediction> PredictAsync(IReadOnlyDictionary<string, double> spectrum)
    {
        var snapshot = new Dictionary<string, double>(spectrum, StringComparer.OrdinalIgnoreCase);
        await _loadLock.WaitAsync();
        try
        {
            if (_model is null)
            {
                await using var stream = await FileSystem.OpenAppPackageFileAsync(ClassificationEnsembleModel.AssetName);
                _model = await Task.Run(() => ClassificationEnsembleModel.Load(stream));
            }
        }
        finally
        {
            _loadLock.Release();
        }
        return await Task.Run(() => _model!.Predict(snapshot));
    }
}
