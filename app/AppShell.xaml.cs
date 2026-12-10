using APP7341.Ble;
using APP7341.Records;
using APP7341.Models;

namespace APP7341;

public partial class AppShell : Shell
{
    public AppShell(
        BleService bleService,
        SpectrumRecordService recordService,
        ISpectrumRecordStore recordStore,
        SpectrumPredictionService predictionService)
    {
        InitializeComponent();
        MainContent.Content = new MainPage(bleService, recordService, recordStore, predictionService);
    }
}
