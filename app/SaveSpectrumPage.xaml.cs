using APP7341.Ble;
using APP7341.Records;
using APP7341.Models;

namespace APP7341;

public partial class SaveSpectrumPage : ContentPage
{
    private readonly BleService _bleService;
    private readonly SpectrumRecordService _recordService;
    private readonly Action<SpectrumRecord> _onSaved;
    private readonly SpectrumPredictionService _predictionService;
    private bool _isSaving;

    public SaveSpectrumPage(
        BleService bleService,
        SpectrumRecordService recordService,
        Action<SpectrumRecord> onSaved,
        SpectrumPredictionService predictionService)
    {
        InitializeComponent();
        _bleService = bleService;
        _recordService = recordService;
        _onSaved = onSaved;
        _predictionService = predictionService;
    }

    private async void OnSaveClicked(object? sender, EventArgs e)
    {
        if (_isSaving)
        {
            return;
        }

        SpectrumRecord record;
        try
        {
            var sample = _bleService.LatestSpectrumSample;
            if (!_bleService.IsConnected || sample is null)
                throw new InvalidOperationException(_bleService.SpectrumError);
            record = SpectrumRecordFactory.Create(
                NumberEntry.Text,
                TemperatureEntry.Text,
                RemarkEditor.Text,
                sample.Spectrum,
                sample.RawData,
                _bleService.CurrentDeviceParameters,
                DateTimeOffset.Now);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            ShowError(ex.Message);
            return;
        }

        _isSaving = true;
        SaveButton.IsEnabled = false;
        SaveButton.Text = "Saving...";
        ErrorLabel.IsVisible = false;

        try
        {
            record = record with { Prediction = await _predictionService.PredictAsync(record.Spectrum) };
            var savedRecord = await _recordService.SaveAsync(record);
            _onSaved(savedRecord);
            await Navigation.PopModalAsync();
        }
        catch (Exception ex)
        {
            ShowError($"Save failed: {ex.Message}");
        }
        finally
        {
            _isSaving = false;
            SaveButton.IsEnabled = true;
            SaveButton.Text = "Save & upload";
        }
    }

    private async void OnCancelClicked(object? sender, EventArgs e)
    {
        if (!_isSaving)
        {
            await Navigation.PopModalAsync();
        }
    }

    private void ShowError(string message)
    {
        ErrorLabel.Text = message;
        ErrorLabel.IsVisible = true;
    }
}
