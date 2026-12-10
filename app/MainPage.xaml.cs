using APP7341.Ble;
using APP7341.Charts;
using APP7341.Records;
using APP7341.Models;
using Microsoft.Maui.ApplicationModel;

namespace APP7341;

public partial class MainPage : ContentPage
{
    private readonly BleService _bleService;
    private readonly SpectrumRecordService _recordService;
    private readonly ISpectrumRecordStore _recordStore;
    private readonly SpectrumPredictionService _predictionService;
    private readonly SpectrumChartDrawable _chartDrawable = new();
    private bool _isConnecting;
    private bool _isAnalyzing;
    private DateTimeOffset? _analyzedSampleAt;

    public MainPage(
        BleService bleService,
        SpectrumRecordService recordService,
        ISpectrumRecordStore recordStore,
        SpectrumPredictionService predictionService)
    {
        InitializeComponent();
        _bleService = bleService;
        _recordService = recordService;
        _recordStore = recordStore;
        _predictionService = predictionService;
        SpectrumChart.Drawable = _chartDrawable;
        RefreshView();
    }

    protected override void OnAppearing()
    {
        base.OnAppearing();
        _bleService.Changed += OnBleServiceChanged;
        RefreshView();
    }

    protected override void OnDisappearing()
    {
        _bleService.Changed -= OnBleServiceChanged;
        base.OnDisappearing();
    }

    private async void OnConnectClicked(object? sender, EventArgs e)
    {
        if (_isConnecting || _bleService.IsConnected)
        {
            return;
        }

        _isConnecting = true;
        ConnectButton.IsEnabled = false;
        try
        {
            await _bleService.ConnectAsync();
        }
        finally
        {
            ConnectButton.IsEnabled = true;
            _isConnecting = false;
            RefreshView();
        }
    }

    private async void OnSettingsClicked(object? sender, EventArgs e)
    {
        try
        {
            await Navigation.PushAsync(new SettingsPage(_bleService));
        }
        catch (Exception ex)
        {
            StatusLabel.Text = $"Cannot open settings: {ex.Message}";
        }
    }

    private async void OnSaveSpectrumClicked(object? sender, EventArgs e)
    {
        try
        {
            var page = new SaveSpectrumPage(
                _bleService,
                _recordService,
                OnSpectrumSaved,
                _predictionService);
            await Navigation.PushModalAsync(new NavigationPage(page));
        }
        catch (Exception ex)
        {
            SaveResultLabel.IsVisible = true;
            SaveResultLabel.Text = $"Cannot open save form: {ex.Message}";
            SaveResultLabel.TextColor = Color.FromArgb("#B91C1C");
        }
    }

    private async void OnAnalyzeClicked(object? sender, EventArgs e)
    {
        if (_isAnalyzing) return;
        var sample = _bleService.LatestSpectrumSample;
        if (!_bleService.IsConnected || sample is null)
        {
            PredictionLabel.Text = _bleService.SpectrumError;
            return;
        }
        _isAnalyzing = true;
        AnalyzeButton.IsEnabled = false;
        PredictionLabel.Text = "Analyzing...";
        PredictionLabel.TextColor = Color.FromArgb("#475569");
        try
        {
            var prediction = await _predictionService.PredictAsync(sample.Spectrum);
            if (_bleService.LatestSpectrumSample?.ReceivedAt != sample.ReceivedAt)
            {
                PredictionLabel.Text = "New spectrum received. Analyze again.";
                PredictionLabel.TextColor = Color.FromArgb("#475569");
                return;
            }
            _analyzedSampleAt = sample.ReceivedAt;
            PredictionLabel.Text = $"{prediction.Label} · Score {prediction.Score:0.000}\nCutoff {prediction.Threshold:0.00} · {sample.ReceivedAt:HH:mm:ss}";
            PredictionLabel.TextColor = prediction.IsAboveThreshold
                ? Color.FromArgb("#B91C1C")
                : Color.FromArgb("#047857");
        }
        catch (Exception ex)
        {
            PredictionLabel.Text = $"Analysis failed: {ex.Message}";
            PredictionLabel.TextColor = Color.FromArgb("#B91C1C");
        }
        finally
        {
            _isAnalyzing = false;
            RefreshView();
        }
    }

    private async void OnHistoryClicked(object? sender, EventArgs e)
    {
        try
        {
            await Navigation.PushAsync(new HistoryPage(_recordStore));
        }
        catch (Exception ex)
        {
            SaveResultLabel.IsVisible = true;
            SaveResultLabel.Text = $"Cannot open history: {ex.Message}";
            SaveResultLabel.TextColor = Color.FromArgb("#B91C1C");
        }
    }

    private void OnSpectrumSaved(SpectrumRecord record)
    {
        SaveResultLabel.IsVisible = true;
        if (record.UploadStatus == SpectrumUploadStatus.Uploaded)
        {
            SaveResultLabel.Text = $"{record.Number} saved and uploaded.";
            SaveResultLabel.TextColor = Color.FromArgb("#047857");
            return;
        }

        SaveResultLabel.Text =
            $"{record.Number} saved locally. Upload failed: {record.UploadError}";
        SaveResultLabel.TextColor = Color.FromArgb("#B45309");
    }

    private void OnBleServiceChanged(object? sender, EventArgs e)
    {
        MainThread.BeginInvokeOnMainThread(RefreshView);
    }

    private void RefreshView()
    {
        if (_analyzedSampleAt != _bleService.LatestSpectrumSample?.ReceivedAt)
        {
            _analyzedSampleAt = null;
            PredictionLabel.Text = _bleService.LatestSpectrumSample is null
                ? _bleService.SpectrumError
                : "Spectrum ready. Tap Analyze.";
            PredictionLabel.TextColor = Color.FromArgb("#475569");
        }
        StatusLabel.Text = _bleService.Status;
        ConnectButton.Text = _bleService.IsConnected ? "Connected" : "Connect";
        ConnectButton.IsEnabled = !_bleService.IsConnected && !_isConnecting;
        AnalyzeButton.IsEnabled = !_isAnalyzing && _bleService.IsConnected && _bleService.LatestSpectrumSample is not null;

        SaveSpectrumButton.IsEnabled = !_isAnalyzing && _bleService.IsConnected && _bleService.LatestSpectrumSample is not null;

        _chartDrawable.SetValues(_bleService.Spectrum);
        SpectrumChart.Invalidate();
    }
}
