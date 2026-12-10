using APP7341.Ble;
using APP7341.Models;
using APP7341.Records;
using CommunityToolkit.Maui;
using Microsoft.Extensions.Logging;
using Microsoft.Maui.Storage;

namespace APP7341;

public static class MauiProgram
{
    public static MauiApp CreateMauiApp()
    {
        var builder = MauiApp.CreateBuilder();
        builder
            .UseMauiApp<App>()
            .UseMauiCommunityToolkit()
            .ConfigureFonts(fonts =>
            {
                fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
                fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
            });

        builder.Services.AddSingleton<BleService>();
        builder.Services.AddSingleton<SpectrumPredictionService>();
        builder.Services.AddSingleton<ISpectrumRecordStore>(
            _ => new SpectrumRecordStore(
                Path.Combine(FileSystem.AppDataDirectory, "spectrum-records.json")));
        builder.Services.AddSingleton<ISpectrumPublisher, MqttSpectrumPublisher>();
        builder.Services.AddSingleton<SpectrumRecordService>();
        builder.Services.AddSingleton<AppShell>();
        builder.Services.AddTransient<SettingsPage>();

#if DEBUG
        builder.Logging.AddDebug();
#endif

        return builder.Build();
    }
}
