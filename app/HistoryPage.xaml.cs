using APP7341.Ble;
using APP7341.Charts;
using APP7341.Records;
using System.Globalization;
using Microsoft.Maui.ApplicationModel.DataTransfer;
using Microsoft.Maui.Storage;

namespace APP7341;

public partial class HistoryPage : ContentPage
{
    private readonly ISpectrumRecordStore _recordStore;
    private bool _isDeleting;
    private IReadOnlyList<SpectrumRecord> _records = Array.Empty<SpectrumRecord>();
    private int _recordIndex;
    private readonly SpectrumChartDrawable _chartDrawable = new();

    public HistoryPage(ISpectrumRecordStore recordStore)
    {
        InitializeComponent();
        _recordStore = recordStore;
        RecordChart.Drawable = _chartDrawable;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await LoadRecordsAsync();
    }

    private async Task LoadRecordsAsync()
    {
        try
        {
            _records = await _recordStore.GetAllAsync();
            EmptyStateDetail.IsVisible = false;
            ShowCurrentRecord();
        }
        catch (Exception ex)
        {
            _records = Array.Empty<SpectrumRecord>();
            ShowCurrentRecord();
            EmptyStateDetail.IsVisible = true;
            EmptyState.IsVisible = true;
            EmptyStateDetail.Text = $"Cannot load records: {ex.Message}";
        }
    }

    private void ShowCurrentRecord()
    {
        _recordIndex = Math.Clamp(_recordIndex, 0, Math.Max(0, _records.Count - 1));
        var hasRecords = _records.Count > 0;
        RecordCard.IsVisible = hasRecords;
        EmptyState.IsVisible = !hasRecords;
        PreviousButton.IsEnabled = hasRecords && _recordIndex > 0;
        NextButton.IsEnabled = hasRecords && _recordIndex < _records.Count - 1;
        PageLabel.Text = hasRecords ? $"{_recordIndex + 1} / {_records.Count}" : "0 / 0";
        if (!hasRecords) return;
        var record = _records[_recordIndex];
        RecordCard.BindingContext = HistoryRecordItem.FromRecord(record);
        _chartDrawable.SetValues(record.Spectrum);
        RecordChart.Invalidate();
    }

    private void OnPreviousClicked(object? sender, EventArgs e)
    {
        _recordIndex--;
        ShowCurrentRecord();
    }

    private void OnNextClicked(object? sender, EventArgs e)
    {
        _recordIndex++;
        ShowCurrentRecord();
    }

    private async void OnDeleteClicked(object? sender, EventArgs e)
    {
        if (RecordCard.BindingContext is HistoryRecordItem item)
            await ConfirmDeleteAsync(item);
    }

    private async Task ConfirmDeleteAsync(HistoryRecordItem item)
    {
        if (_isDeleting)
        {
            return;
        }

        _isDeleting = true;
        try
        {
            var confirmed = await DisplayAlertAsync(
                "Delete record",
                $"Delete record {item.Number}?",
                "Delete",
                "Cancel");
            if (!confirmed)
            {
                return;
            }

            await _recordStore.DeleteAsync(item.Id);
            await LoadRecordsAsync();
        }
        catch (Exception ex)
        {
            await DisplayAlertAsync("Delete failed", ex.Message, "OK");
        }
        finally
        {
            _isDeleting = false;
        }
    }

    private async void OnExportClicked(object? sender, EventArgs e)
    {
        try
        {
            var records = await _recordStore.GetAllAsync();
            if (records.Count == 0)
            {
                await DisplayAlertAsync("Cannot export", "No records to export.", "OK");
                return;
            }

            var csvPath = await SpectrumRecordExporter.WriteCsvFileAsync(
                records,
                FileSystem.CacheDirectory,
                DateTimeOffset.Now);
            await Share.Default.RequestAsync(
                new ShareFileRequest
                {
                    Title = "Share spectrum records",
                    File = new ShareFile(csvPath)
                });
        }
        catch (Exception ex)
        {
            await DisplayAlertAsync("Export failed", ex.Message, "OK");
        }
    }

    private async void OnImportClicked(object? sender, EventArgs e)
    {
        try
        {
            var file = await FilePicker.Default.PickAsync(
                new PickOptions
                {
                    PickerTitle = "Select a spectrum CSV file"
                });
            if (file is null)
            {
                return;
            }

            if (!string.Equals(
                    Path.GetExtension(file.FileName),
                    ".csv",
                    StringComparison.OrdinalIgnoreCase))
            {
                await DisplayAlertAsync("Cannot import", "Select a CSV file.", "OK");
                return;
            }

            await using var stream = await file.OpenReadAsync();
            using var reader = new StreamReader(stream);
            var csv = await reader.ReadToEndAsync();
            var records = SpectrumRecordExporter.ParseCsv(csv);
            if (records.Count == 0)
            {
                await DisplayAlertAsync("Cannot import", "No records found in this CSV.", "OK");
                return;
            }

            foreach (var record in records)
            {
                await _recordStore.UpsertAsync(record);
            }

            await LoadRecordsAsync();
            await DisplayAlertAsync("Import complete", $"Imported {records.Count} records.", "OK");
        }
        catch (Exception ex)
        {
            await DisplayAlertAsync("Import failed", ex.Message, "OK");
        }
    }

    private sealed record HistoryRecordItem(
        Guid Id,
        string Number,
        string SavedAtText,
        string TemperatureText,
        string RemarkText,
        string UploadStatusText,
        Color UploadStatusColor,
        string PredictionText)
    {
        public static HistoryRecordItem FromRecord(SpectrumRecord record)
        {
            var statusText = record.UploadStatus switch
            {
                SpectrumUploadStatus.Uploaded => "Uploaded",
                SpectrumUploadStatus.Failed => "Upload failed",
                _ => "Pending"
            };
            var statusColor = record.UploadStatus == SpectrumUploadStatus.Uploaded
                ? Color.FromArgb("#047857")
                : Color.FromArgb("#B45309");

            return new HistoryRecordItem(
                record.Id,
                record.Number,
                record.SavedAt.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss"),
                record.Temperature is { } temperature ? $"{temperature.ToString("0.##", CultureInfo.InvariantCulture)} °C" : "—",
                record.Remark ?? "—",
                statusText,
                statusColor,
                record.Prediction is null
                    ? "Not analyzed"
                    : $"{record.Prediction.Label} · Score {record.Prediction.Score:0.000}");
        }
    }
}
