using APP7341.Ble;
using Microsoft.Maui.ApplicationModel;
using System.Globalization;

namespace APP7341;

public partial class SettingsPage : ContentPage
{
    private readonly BleService _bleService;
    private bool _isApplying;

    public SettingsPage(BleService bleService)
    {
        InitializeComponent();
        _bleService = bleService;
        GainPicker.ItemsSource = BleProtocol.SupportedGains;
        GainPicker.SelectedItem = "8";
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        _bleService.Changed += OnBleServiceChanged;

        if (_bleService.IsConnected)
        {
            try
            {
                await _bleService.RefreshConfigurationAsync();
            }
            catch (Exception ex)
            {
                ResultLabel.Text = $"Cannot refresh settings: {ex.Message}";
            }
        }

        PopulateFields();
        UpdateConnectionState();
    }

    protected override void OnDisappearing()
    {
        _bleService.Changed -= OnBleServiceChanged;
        base.OnDisappearing();
    }

    private async void OnApplyClicked(object? sender, EventArgs e)
    {
        if (_isApplying)
        {
            return;
        }

        if (!_bleService.IsConnected)
        {
            ResultLabel.Text = "Connect a device to apply settings.";
            return;
        }

        if (!TryBuildConfigurations(
                out var deviceConfiguration,
                out var sensorConfiguration,
                out var validationError))
        {
            ResultLabel.Text = validationError;
            return;
        }

        _isApplying = true;
        ApplyButton.IsEnabled = false;
        ResultLabel.Text = "Applying device settings...";
        var stage = "Device";

        try
        {
            await _bleService.ApplyDeviceConfigurationAsync(deviceConfiguration!);
            stage = "Sensor";
            ResultLabel.Text = "Applying sensor settings...";
            await _bleService.ApplySensorConfigurationAsync(sensorConfiguration!);
            await _bleService.RefreshConfigurationAsync();

            WifiPasswordEntry.Text = string.Empty;
            MqttPasswordEntry.Text = string.Empty;
            PopulateFields();
            ResultLabel.Text = "Settings applied.";
            ResultLabel.TextColor = Color.FromArgb("#047857");
        }
        catch (Exception ex)
        {
            ResultLabel.Text = $"{stage} settings failed: {ex.Message}";
            ResultLabel.TextColor = Color.FromArgb("#B91C1C");
        }
        finally
        {
            _isApplying = false;
            UpdateConnectionState();
        }
    }

    private bool TryBuildConfigurations(
        out DeviceConfiguration? deviceConfiguration,
        out SensorConfiguration? sensorConfiguration,
        out string error)
    {
        deviceConfiguration = null;
        sensorConfiguration = null;

        if (!int.TryParse(
                MqttPortEntry.Text,
                NumberStyles.Integer,
                CultureInfo.InvariantCulture,
                out var mqttPort) ||
            mqttPort is < 1 or > 65535)
        {
            error = "MQTT port must be 1–65535.";
            return false;
        }

        if (!TryParseNonNegative(AtimeEntry.Text, "ATIME", out var atime, out error) ||
            !TryParseNonNegative(AstepEntry.Text, "ASTEP", out var astep, out error) ||
            !TryParseNonNegative(
                LedCurrentEntry.Text,
                "LED current",
                out var ledCurrent,
                out error))
        {
            return false;
        }

        if (!TryParseRange(
                FillLightBrightnessEntry.Text,
                "Brightness",
                0,
                100,
                out var fillLightBrightness,
                out error))
        {
            return false;
        }

        if (GainPicker.SelectedItem is not string gain)
        {
            error = "Select a gain.";
            return false;
        }

        deviceConfiguration = new DeviceConfiguration(
            WifiSsidEntry.Text?.Trim() ?? string.Empty,
            WifiPasswordEntry.Text ?? string.Empty,
            MqttHostEntry.Text?.Trim() ?? string.Empty,
            mqttPort,
            MqttUserEntry.Text?.Trim() ?? string.Empty,
            MqttPasswordEntry.Text ?? string.Empty,
            MqttTopicEntry.Text?.Trim() ?? string.Empty);

        sensorConfiguration = new SensorConfiguration(
            atime,
            astep,
            gain,
            ledCurrent,
            LedEnabledSwitch.IsToggled,
            FillLightEnabledSwitch.IsToggled,
            fillLightBrightness);

        error = string.Empty;
        return true;
    }

    private static bool TryParseNonNegative(
        string? text,
        string fieldName,
        out int value,
        out string error)
    {
        if (!int.TryParse(
                text,
                NumberStyles.Integer,
                CultureInfo.InvariantCulture,
                out value) ||
            value < 0)
        {
            error = $"{fieldName} must be a non-negative integer.";
            return false;
        }

        error = string.Empty;
        return true;
    }

    private static bool TryParseRange(
        string? text,
        string fieldName,
        int minimum,
        int maximum,
        out int value,
        out string error)
    {
        if (!int.TryParse(
                text,
                NumberStyles.Integer,
                CultureInfo.InvariantCulture,
                out value) ||
            value < minimum ||
            value > maximum)
        {
            error = $"{fieldName} must be {minimum}–{maximum}.";
            return false;
        }

        error = string.Empty;
        return true;
    }

    private void PopulateFields()
    {
        var device = _bleService.DeviceFields;
        var sensor = _bleService.SensorFields;
        var parameters = _bleService.DeviceParameters;

        WifiSsidEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            device,
            "wifi_ssid",
            "wifi");
        MqttHostEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            device,
            "mqtt_host",
            "mqtt");
        MqttPortEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            device,
            "mqtt_port",
            "port",
            "1883");
        MqttTopicEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            device,
            "mqtt_topic",
            "topic");

        AtimeEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "atime",
            "atime",
            "100");
        AstepEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "astep",
            "astep",
            "999");
        LedCurrentEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "sensor_led_current",
            "sensor_led_current",
            "20");
        FillLightBrightnessEntry.Text = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "fill_light_brightness",
            "fill_light_brightness",
            "10");

        var gain = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "gain",
            "gain");
        if (!string.IsNullOrWhiteSpace(gain) &&
            BleProtocol.SupportedGains.Contains(gain))
        {
            GainPicker.SelectedItem = gain;
        }

        var ledEnabled = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "sensor_led_enable",
            "sensor_led_enable");
        if (!string.IsNullOrWhiteSpace(ledEnabled))
        {
            LedEnabledSwitch.IsToggled = SettingsParameterDefaults.IsEnabled(ledEnabled);
        }

        var fillLightEnabled = SettingsParameterDefaults.GetValue(
            parameters,
            sensor,
            "fill_light_enable",
            "fill_light_enable");
        if (!string.IsNullOrWhiteSpace(fillLightEnabled))
        {
            FillLightEnabledSwitch.IsToggled = SettingsParameterDefaults.IsEnabled(fillLightEnabled);
        }
    }

    private void OnBleServiceChanged(object? sender, EventArgs e)
    {
        MainThread.BeginInvokeOnMainThread(UpdateConnectionState);
    }

    private void OnSectionClicked(object? sender, EventArgs e)
    {
        if (sender is not Button { CommandParameter: string section }) return;
        SensorPanel.IsVisible = section == "Sensor";
        WifiPanel.IsVisible = section == "Wifi";
        MqttPanel.IsVisible = section == "Mqtt";
        foreach (var tab in new[] { SensorTab, WifiTab, MqttTab })
        {
            var selected = Equals(tab.CommandParameter, section);
            tab.BackgroundColor = Color.FromArgb(selected ? "#2563EB" : "#E2E8F0");
            tab.TextColor = Color.FromArgb(selected ? "#FFFFFF" : "#334155");
        }
    }

    private void UpdateConnectionState()
    {
        ApplyButton.IsEnabled = _bleService.IsConnected && !_isApplying;

        if (!_bleService.IsConnected)
        {
            ResultLabel.Text = "Connect a device to apply settings.";
            ResultLabel.TextColor = Color.FromArgb("#64748B");
        }
    }
}
